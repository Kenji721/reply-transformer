#!/usr/bin/env python3
"""Validate persona-synth-v2 specs, Terra reviews, and NO-RAG exports + mixed_v2_train_1024.jsonl."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
from statistics import mean
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_step9_pilot import BUCKETS, TOKENIZER, TOKENIZER_SHA, encode, prompt as wa_prompt, sha  # noqa: E402
from reply_transformer.tokenization import ByteBPE  # noqa: E402

OUT = ROOT / "private/luna/persona-synth-v2"
WA_V3 = ROOT / "private/reply-pilot/step9-v3"
STATUS = "synthetic_persona_v2_norag"
SCORES = ("grounding", "naturalness", "context_fit", "intent_fit", "bubble_quality")
BAD = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]|\[REDACTED_[^\]]*\]|<(?:CONTACT|WRITER|FACTS|INTENT|REPLY|CONTEXT)>", re.I)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    path.chmod(0o600)


def load_specs() -> tuple[list[dict], dict[str, str], dict]:
    profile = json.loads((OUT / "persona_profile_v2.json").read_text(encoding="utf-8"))
    facts = {f["id"]: f["casual_es"] for f in profile["facts"]}
    manifest = read_jsonl(OUT / "manifest.jsonl")
    require(len(manifest) == 500 and len({s["scenario_id"] for s in manifest}) == 500, "expected 500 unique scenarios")
    require(len({s["situation_seed"] for s in manifest}) == 500, "duplicate situation_seed")
    require(Counter(s["split"] for s in manifest) == {"train": 420, "development": 40, "test": 40}, "bad splits")
    require(all(s["include_facts"] is False for s in manifest), "include_facts must be False (NO-RAG)")
    for s in manifest:
        require(set(s["allowed_fact_ids"]) <= set(facts), f"unknown fact id in {s['scenario_id']}")
    return manifest, facts, profile


def check_text(s: str, facts: dict[str, str]) -> None:
    require(isinstance(s, str) and bool(s.strip()) and s == s.strip(), "empty or unstripped text")
    require(not BAD.search(s), f"disallowed token/script in text: {s[:80]}")
    require(not any(unicodedata.category(c) == "Cf" or c in "\n\r" for c in s), "invisible or newline in bubble")


def bubbles(items: list[str] | None, maximum: int, facts: dict[str, str]) -> None:
    require(isinstance(items, list) and 1 <= len(items) <= maximum, "bubble count out of range")
    for t in items:
        check_text(t, facts)


def variant(tok: ByteBPE, turns: list[tuple[str, str]], intent: str, reply_ids: list[int], limit: int):
    for start in range(len(turns)):
        text = wa_prompt(turns[start:], intent)
        n = len(encode(tok, text))
        if n + len(reply_ids) + 1 <= limit:
            return text, n, start
    return None, None, None


def export_and_mix(manifest: list[dict], facts: dict[str, str]) -> None:
    assert sha(TOKENIZER) == TOKENIZER_SHA
    tok = ByteBPE.load(TOKENIZER)

    raw_map = {}
    rev_map = {}
    for b in range(1, 11):
        batch = f"batch_{b:02d}"
        for r in read_jsonl(OUT / "raw" / f"{batch}.jsonl"):
            raw_map[r["scenario_id"]] = r
        for v in read_jsonl(OUT / "reviewed" / f"{batch}.jsonl"):
            rev_map[v["scenario_id"]] = v

    require(set(raw_map) == {s["scenario_id"] for s in manifest}, "missing raw rows")
    require(set(rev_map) == {s["scenario_id"] for s in manifest}, "missing reviewed rows")

    datasets: dict[str, list[dict]] = {n: [] for n in ("train_1024", "dev_common_256_1024", "dev_1024_only", "test_1024")}
    verdicts = Counter()
    scores = {k: [] for k in SCORES}
    seen: dict[tuple[str, str], str] = {}

    for s in manifest:
        sid = s["scenario_id"]
        r = raw_map[sid]
        v = rev_map[sid]
        verdict = v["verdict"]
        require(verdict in ("approve", "revise", "reject"), f"bad verdict {sid}")
        verdicts[verdict] += 1
        for k in SCORES:
            scores[k].append(v["scores"][k])
        if verdict == "reject":
            continue

        allowed = set(s["allowed_fact_ids"])
        require(set(r["cited_fact_ids"]) <= allowed and set(v["cited_fact_ids"]) <= allowed, f"bad cited_fact_ids {sid}")
        turns = r["turns"]
        require(len(turns) == s["target_turns_before_reply"] and turns[-1]["role"] == "CONTACT", f"bad turns {sid}")
        pairs: list[tuple[str, str]] = []
        for t in turns:
            role = t["role"]
            require(role in ("CONTACT", "WRITER") and (not pairs or pairs[-1][0] != role), f"bad role alternation {sid}")
            bubbles(t["bubbles"], 4 if role == "CONTACT" else 5, facts)
            pairs.append((role, "\n".join(t["bubbles"])))
        require(len(turns[-1]["bubbles"]) == s["incoming_bubbles_target"], f"incoming mismatch {sid}")

        reply_bubbles = r["reply_bubbles"] if verdict == "approve" else v["revised_reply_bubbles"]
        bubbles(reply_bubbles, 4, facts)
        require(len(reply_bubbles) == s["outgoing_bubbles_target"], f"outgoing mismatch {sid}")

        intent = r["writer_intent"]
        require(isinstance(intent, str) and bool(intent.strip()) == s["include_intent"], f"intent mismatch {sid}")
        if intent:
            check_text(intent, facts)

        reply = "\n".join(reply_bubbles)
        assert "<FACTS>" not in wa_prompt(pairs, intent)
        ids = encode(tok, reply)
        words = len(reply.split())
        split = s["split"]

        def unique(kind: str, val: str) -> None:
            key = (kind, unicodedata.normalize("NFC", val).strip())
            require(seen.setdefault(key, split) == split, f"cross-split duplicate {kind} in {sid}")

        unique("reply", reply)
        unique("prompt", wa_prompt(pairs, intent))

        row = dict(
            group_id=sid,
            example_id=sid,
            source_split=split,
            status=STATUS,
            category=s["category"],
            relationship=s["relationship"],
            reply=reply,
            reply_tokens=len(ids),
            intent=intent,
            utf8_reply_bytes=len(reply.encode()),
            reply_word_count=words,
            length_bucket=BUCKETS[0 if words <= 3 else 1 if words <= 15 else 2],
        )
        for limit in (256, 1024):
            p, n, start = variant(tok, pairs, intent, ids, limit)
            row[f"prompt_{limit}"] = p
            row[f"prompt_tokens_{limit}"] = n
            if limit == 1024:
                require(p is not None, f"row exceeds 1024: {sid}")
                row["context_turns_1024"] = [dict(role=a, text=b) for a, b in pairs[start:]]
        name = "train_1024" if split == "train" else "test_1024" if split == "test" else "dev_common_256_1024" if row["prompt_256"] else "dev_1024_only"
        datasets[name].append(row)

    exports = OUT / "exports"
    exports.mkdir(mode=0o700, parents=True, exist_ok=True)
    report: dict = dict(
        status=STATUS,
        tokenizer_sha256=TOKENIZER_SHA,
        manifest_sha256=sha(OUT / "manifest.jsonl"),
        holdout_groups_seen=0,
        holdout_example_id_overlap=0,
        terra_verdict_counts=dict(verdicts),
        mean_terra_scores={k: round(mean(v), 4) for k, v in scores.items()},
        output_sha256={},
    )
    for name, data in datasets.items():
        path = exports / f"{name}.jsonl"
        write_jsonl(path, data)
        report["output_sha256"][path.name] = sha(path)
        report[name] = dict(
            examples=len(data),
            reply_tokens=sum(r["reply_tokens"] for r in data),
            utf8_reply_bytes=sum(r["utf8_reply_bytes"] for r in data),
        )

    # Mix clean WhatsApp v3 train with upsampled persona-synth-v2 train to reach ~40-50% synthetic reply-token share
    wa_rep = json.loads((WA_V3 / "preprocess_report.json").read_text(encoding="utf-8"))
    require(wa_rep["holdout_groups_seen"] == 0, "WA v3 holdout check")
    wa_train_path = WA_V3 / "train_1024.jsonl"
    require(sha(wa_train_path) == wa_rep["output_sha256"]["train_1024.jsonl"], "WA v3 hash check")
    wa_rows = read_jsonl(wa_train_path)
    sy_rows = datasets["train_1024"]
    require(all(r["source_split"] == "train" for r in wa_rows + sy_rows), "non-train row in mix")

    wa_tok = sum(r["reply_tokens"] for r in wa_rows)
    sy_tok = sum(r["reply_tokens"] for r in sy_rows)
    # Pick integer multiplier >= 1 closest to 45% synthetic token share
    best_mult = min(
        range(1, 15),
        key=lambda m: abs((m * sy_tok) / (wa_tok + m * sy_tok) - 0.45),
    )
    mixed_rows = wa_rows + sy_rows * best_mult
    random.Random(42).shuffle(mixed_rows)
    mixed_path = exports / "mixed_v2_train_1024.jsonl"
    write_jsonl(mixed_path, mixed_rows)
    report["output_sha256"][mixed_path.name] = sha(mixed_path)
    report["mixed_v2_train_1024"] = dict(
        examples=len(mixed_rows),
        whatsapp_v3_examples=len(wa_rows),
        whatsapp_v3_reply_tokens=wa_tok,
        synth_v2_unique_examples=len(sy_rows),
        synth_v2_multiplier=best_mult,
        synth_v2_reply_tokens=best_mult * sy_tok,
        synth_v2_reply_token_share=round((best_mult * sy_tok) / (wa_tok + best_mult * sy_tok), 4),
    )
    rep_path = exports / "preprocess_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rep_path.chmod(0o600)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--check-specs-only", action="store_true")
    args = p.parse_args()
    manifest, facts, _ = load_specs()
    if args.check_specs_only:
        print(json.dumps({"ok": True, "scenarios": len(manifest), "facts": len(facts)}))
        return
    export_and_mix(manifest, facts)


if __name__ == "__main__":
    main()
