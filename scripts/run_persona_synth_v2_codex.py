#!/usr/bin/env python3
"""Multi-model Codex orchestration for persona-synth-v2:
- Sol (gpt-6.2-sol): identity_and_life_qa & opinions_values_mindset
- Luna (gpt-6-luna): everyday_mexican_chat, cold_start_short & uncertainty_honesty
- Terra (gpt-6.1-terra): 100% independent quality & voice review
- Astra (gpt-6.2-astra): 25-row final train spot-audit
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from preprocess_step9_pilot import TOKENIZER, encode, sha  # noqa: E402
from reply_transformer.tokenization import ByteBPE  # noqa: E402
from validate_persona_synth_v2 import (  # noqa: E402
    OUT,
    SCORES,
    bubbles,
    check_text,
    export_and_mix,
    load_specs,
    read_jsonl,
    require,
    write_jsonl,
)

GEN_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scenario_id": {"type": "string"},
                    "turns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {"type": "string", "enum": ["CONTACT", "WRITER"]},
                                "bubbles": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["role", "bubbles"],
                            "additionalProperties": False,
                        },
                    },
                    "writer_intent": {"type": "string"},
                    "reply_bubbles": {"type": "array", "items": {"type": "string"}},
                    "cited_fact_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["scenario_id", "turns", "writer_intent", "reply_bubbles", "cited_fact_ids"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scenario_id": {"type": "string"},
                    "scores": {
                        "type": "object",
                        "properties": {k: {"type": "integer", "enum": [0, 1, 2]} for k in SCORES},
                        "required": list(SCORES),
                        "additionalProperties": False,
                    },
                    "verdict": {"type": "string", "enum": ["approve", "revise", "reject"]},
                    "cited_fact_ids": {"type": "array", "items": {"type": "string"}},
                    "revised_reply_bubbles": {"type": ["array", "null"], "items": {"type": "string"}},
                    "review_note": {"type": "string"},
                },
                "required": ["scenario_id", "scores", "verdict", "cited_fact_ids", "revised_reply_bubbles", "review_note"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_pass": {"type": "boolean"},
        "naturalness_score_avg_0_to_2": {"type": "number"},
        "persona_consistency_score_avg_0_to_2": {"type": "number"},
        "issues_found": {"type": "array", "items": {"type": "string"}},
        "recommendations": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "overall_pass",
        "naturalness_score_avg_0_to_2",
        "persona_consistency_score_avg_0_to_2",
        "issues_found",
        "recommendations",
    ],
    "additionalProperties": False,
}


def expected_roles(n_turns: int) -> list[str]:
    start = "CONTACT" if n_turns % 2 == 1 else "WRITER"
    other = "WRITER" if start == "CONTACT" else "CONTACT"
    return [start if i % 2 == 0 else other for i in range(n_turns)]


def validate_raw_row(spec: dict, row: dict, facts: dict[str, str], tok: ByteBPE) -> None:
    require(row.get("scenario_id") == spec["scenario_id"], "scenario_id mismatch")
    turns = row.get("turns")
    want_roles = expected_roles(spec["target_turns_before_reply"])
    got_roles = [t.get("role") for t in turns] if isinstance(turns, list) else None
    require(isinstance(turns, list) and got_roles == want_roles, f"{spec['scenario_id']}: expected roles {want_roles}, got {got_roles}")
    for idx, t in enumerate(turns):
        role = t.get("role")
        max_b = 4 if role == "CONTACT" else 5
        bubbles(t.get("bubbles"), max_b, facts)
        for b in t["bubbles"]:
            encode(tok, b)
        if idx == len(turns) - 1:
            require(
                len(t["bubbles"]) == spec["incoming_bubbles_target"],
                f"{spec['scenario_id']}: final CONTACT bubbles want {spec['incoming_bubbles_target']}, got {len(t['bubbles'])}",
            )
    intent = row.get("writer_intent")
    require(isinstance(intent, str) and bool(intent.strip()) == spec["include_intent"], f"{spec['scenario_id']}: writer_intent mismatch")
    if intent:
        check_text(intent, facts)
        encode(tok, intent)
    rb = row.get("reply_bubbles")
    bubbles(rb, 4, facts)
    require(len(rb) == spec["outgoing_bubbles_target"], f"{spec['scenario_id']}: outgoing_bubbles_target want {spec['outgoing_bubbles_target']}, got {len(rb)}")
    for b in rb:
        encode(tok, b)
    encode(tok, "\n".join(rb))
    cited = row.get("cited_fact_ids")
    require(isinstance(cited, list) and set(cited) <= set(spec["allowed_fact_ids"]), f"{spec['scenario_id']}: unauthorized cited_fact_ids")


def validate_review_row(spec: dict, row: dict, facts: dict[str, str], tok: ByteBPE) -> None:
    require(row.get("scenario_id") == spec["scenario_id"], "scenario_id mismatch")
    scores = row.get("scores")
    require(isinstance(scores, dict) and set(scores) == set(SCORES) and all(type(scores[k]) is int and 0 <= scores[k] <= 2 for k in SCORES), "invalid scores")
    verdict = row.get("verdict")
    require(verdict in ("approve", "revise", "reject"), "invalid verdict")
    cited = row.get("cited_fact_ids")
    require(isinstance(cited, list) and set(cited) <= set(spec["allowed_fact_ids"]), "unauthorized cited_fact_ids")
    rev = row.get("revised_reply_bubbles")
    if verdict == "revise":
        bubbles(rev, 4, facts)
        require(len(rev) == spec["outgoing_bubbles_target"], "revised_reply_bubbles count mismatch")
        for b in rev:
            encode(tok, b)
        encode(tok, "\n".join(rev))
    else:
        require(rev is None, "revised_reply_bubbles must be null unless revise")


def call_codex(model: str, prompt_text: str, schema: dict, timeout_s: int = 300) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        schema_path = tmp_dir / "schema.json"
        out_path = tmp_dir / "out.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        cmd = [
            "codex",
            "exec",
            "-C",
            str(ROOT),
            "-m",
            model,
            "-s",
            "read-only",
            "--ephemeral",
            "-c",
            "features.responses_websockets=false",
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_path),
            "-",
        ]
        proc = subprocess.run(cmd, input=prompt_text, text=True, capture_output=True, timeout=timeout_s, check=False)
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"codex exec ({model}) failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
        return json.loads(out_path.read_text(encoding="utf-8"))


def build_gen_prompt(specs_chunk: list[dict], profile: dict, retry_notes: dict[str, str] | None = None) -> str:
    fact_lookup = {f["id"]: {"casual_es": f["casual_es"], "qualification": f["qualification"]} for f in profile["facts"]}
    used_ids = sorted({fid for s in specs_chunk for fid in s["allowed_fact_ids"]})
    facts_subset = {fid: fact_lookup[fid] for fid in used_ids}
    enriched = [
        {
            **s,
            "required_turn_roles": expected_roles(s["target_turns_before_reply"]),
            "required_final_contact_bubbles": s["incoming_bubbles_target"],
            "required_reply_bubbles": s["outgoing_bubbles_target"],
        }
        for s in specs_chunk
    ]
    notes = "\nRetry fixes required:\n" + json.dumps(retry_notes, ensure_ascii=False, indent=2) if retry_notes else ""
    return (
        "You are generating fictional everyday Mexican Spanish WhatsApp conversations in Kenji's exact texting voice.\n"
        "Do NOT run shell commands or read files. Return ONLY JSON matching the schema.\n\n"
        "KENJI VOICE RULES (strictly follow!):\n"
        + json.dumps(profile["voice_rules"], ensure_ascii=False, indent=2)
        + "\n\nCRITICAL STYLE REMINDERS:\n"
        "- Use natural casual Mexican Spanish matching the relationship. With close friends/partner use natural markers (we, vava, va, sisi, okok, ahorita, igual, justo, nomas, órale) selectively without stuffing every line.\n"
        "- Laugh with `haha` or `hahaha` (NEVER `jajaja`).\n"
        "- Almost NEVER put opening `¿` or `¡`, and almost NEVER end bubbles with trailing periods `.`.\n"
        "- Rarely use emojis (keep emojis <5% of messages, zero emojis in most turns).\n"
        "- NEVER use Japanese/Kanji characters (write book/project concepts in natural Spanish/Latin script only).\n"
        "- NEVER sound like an AI assistant: no bullet lists, no formal summaries, no cheesy morals, no robotic follow-up questions.\n"
        "- NO-RAG internalization: when `allowed_fact_ids` is non-empty, weave the fact naturally into Kenji's answer (or context) as something he genuinely knows about himself, preserving qualifications (past vs aspiration vs current study). Never cite fact IDs in text.\n"
        "- For `cold_start_short`, `target_turns_before_reply=1` so `turns` has 1 CONTACT turn only.\n"
        "- Exact constraints: `turns` roles MUST equal `required_turn_roles`; final CONTACT turn length MUST equal `required_final_contact_bubbles`; `reply_bubbles` length MUST equal `required_reply_bubbles`; `writer_intent` non-empty iff `include_intent=true`, else `\"\"`.\n\n"
        "ALLOWED FACTS FOR THIS CHUNK:\n"
        + json.dumps(facts_subset, ensure_ascii=False, indent=2)
        + "\n\nSCENARIOS TO GENERATE:\n"
        + json.dumps(enriched, ensure_ascii=False, indent=2)
        + notes
    )


def build_review_prompt(specs_chunk: list[dict], raw_chunk: list[dict], profile: dict, retry_notes: dict[str, str] | None = None) -> str:
    fact_lookup = {f["id"]: {"casual_es": f["casual_es"], "qualification": f["qualification"]} for f in profile["facts"]}
    used_ids = sorted({fid for s in specs_chunk for fid in s["allowed_fact_ids"]})
    facts_subset = {fid: fact_lookup[fid] for fid in used_ids}
    paired = [{"spec": s, "generated": r} for s, r in zip(specs_chunk, raw_chunk, strict=True)]
    notes = "\nRetry fixes required:\n" + json.dumps(retry_notes, ensure_ascii=False, indent=2) if retry_notes else ""
    return (
        "You are Terra (gpt-6.1-terra) performing an independent strict quality, grounding, and Mexican-voice review.\n"
        "Do NOT run shell commands or read files. Return ONLY JSON matching the schema.\n\n"
        "KENJI VOICE RULES & TERRA REVIEW FOCUS:\n"
        + json.dumps(profile["voice_rules"], ensure_ascii=False, indent=2)
        + "\nTerra Focus: "
        + profile["work_division"]["terra_review_focus"]
        + "\n\nFACTS REFERENCED BY THIS CHUNK:\n"
        + json.dumps(facts_subset, ensure_ascii=False, indent=2)
        + "\n\nRUBRIC (0=fail, 1=needs fix, 2=good): grounding, naturalness, context_fit, intent_fit, bubble_quality.\n"
        "Penalize stiff AI phrasing, robotic fact-dumping, `jajaja` instead of `haha/hahaha`, forced `¿`/`¡`, trailing periods, or off-topic replies.\n"
        "VERDICTS:\n"
        "- 'approve': grounding==2, all scores>=1, total>=8.\n"
        "- 'revise': context turns are good, and rewriting `revised_reply_bubbles` (EXACT length `spec.outgoing_bubbles_target`) makes it natural, grounded, and faithful to Kenji's voice.\n"
        "- 'reject': unsupported bio planted in earlier turns, nonsensical thread, or unfixable off-spec.\n"
        "- `revised_reply_bubbles` MUST be null unless verdict=='revise'. No Japanese/Kanji characters.\n\n"
        "CONVERSATIONS TO REVIEW:\n"
        + json.dumps(paired, ensure_ascii=False, indent=2)
        + notes
    )


def run_chunk_generate(task_id: str, model: str, specs_chunk: list[dict], profile: dict, facts: dict[str, str], tok: ByteBPE) -> tuple[str, list[dict]]:
    pending = list(specs_chunk)
    accepted: dict[str, dict] = {}
    retry_notes: dict[str, str] = {}
    for attempt in range(4):
        payload = call_codex(model, build_gen_prompt(pending, profile, retry_notes or None), GEN_SCHEMA)
        by_id = {r["scenario_id"]: r for r in payload.get("items", []) if isinstance(r, dict) and "scenario_id" in r}
        next_pending = []
        next_notes = {}
        for spec in pending:
            sid = spec["scenario_id"]
            row = by_id.get(sid)
            if row is None:
                next_pending.append(spec)
                next_notes[sid] = "Missing from output items"
                continue
            try:
                validate_raw_row(spec, row, facts, tok)
                accepted[sid] = row
            except Exception as exc:
                next_pending.append(spec)
                next_notes[sid] = str(exc)
        if not next_pending:
            break
        pending = next_pending
        retry_notes = next_notes
        print(f"[generate {task_id} ({model})] attempt {attempt + 1} retrying {len(pending)} items", flush=True)
    if len(accepted) != len(specs_chunk):
        raise RuntimeError(f"generate {task_id} failed: {retry_notes}")
    return task_id, [accepted[s["scenario_id"]] for s in specs_chunk]


def run_chunk_review(task_id: str, specs_chunk: list[dict], raw_chunk: list[dict], profile: dict, facts: dict[str, str], tok: ByteBPE) -> tuple[str, list[dict]]:
    raw_map = {r["scenario_id"]: r for r in raw_chunk}
    pending = list(specs_chunk)
    accepted: dict[str, dict] = {}
    retry_notes: dict[str, str] = {}
    for attempt in range(4):
        payload = call_codex(
            "gpt-6.1-terra",
            build_review_prompt(pending, [raw_map[s["scenario_id"]] for s in pending], profile, retry_notes or None),
            REVIEW_SCHEMA,
        )
        by_id = {r["scenario_id"]: r for r in payload.get("items", []) if isinstance(r, dict) and "scenario_id" in r}
        next_pending = []
        next_notes = {}
        for spec in pending:
            sid = spec["scenario_id"]
            row = by_id.get(sid)
            if row is None:
                next_pending.append(spec)
                next_notes[sid] = "Missing from output items"
                continue
            try:
                validate_review_row(spec, row, facts, tok)
                accepted[sid] = row
            except Exception as exc:
                next_pending.append(spec)
                next_notes[sid] = str(exc)
        if not next_pending:
            break
        pending = next_pending
        retry_notes = next_notes
        print(f"[review {task_id}] attempt {attempt + 1} retrying {len(pending)} items", flush=True)
    if len(accepted) != len(specs_chunk):
        raise RuntimeError(f"review {task_id} failed: {retry_notes}")
    return task_id, [accepted[s["scenario_id"]] for s in specs_chunk]


def dedupe_replies(manifest: list[dict], profile: dict, facts: dict[str, str], tok: ByteBPE) -> None:
    """Regenerate and re-review any duplicate replies or prompts across all kept rows."""
    from preprocess_step9_pilot import prompt as wa_prompt

    batches = [f"batch_{i:02d}" for i in range(1, 11)]
    raw_by_batch = {b: {r["scenario_id"]: r for r in read_jsonl(OUT / "raw" / f"{b}.jsonl")} for b in batches}
    rev_by_batch = {b: {v["scenario_id"]: v for v in read_jsonl(OUT / "reviewed" / f"{b}.jsonl")} for b in batches}

    for _ in range(5):
        seen_r: set[str] = set()
        seen_p: set[str] = set()
        dupes: list[dict] = []
        for s in manifest:
            sid = s["scenario_id"]
            b = s["batch"]
            r = raw_by_batch[b][sid]
            v = rev_by_batch[b][sid]
            if v["verdict"] == "reject":
                continue
            rb = r["reply_bubbles"] if v["verdict"] == "approve" else v["revised_reply_bubbles"]
            rkey = unicodedata.normalize("NFC", "\n".join(rb)).strip()
            pairs = [(t["role"], "\n".join(t["bubbles"])) for t in r["turns"]]
            pkey = unicodedata.normalize("NFC", wa_prompt(pairs, r["writer_intent"])).strip()
            if rkey in seen_r or pkey in seen_p:
                dupes.append(s)
            else:
                seen_r.add(rkey)
                seen_p.add(pkey)

        if not dupes:
            break
        print(f"Regenerating {len(dupes)} duplicate prompt/reply scenarios...", flush=True)
        by_model: dict[str, list[dict]] = {}
        for s in dupes:
            by_model.setdefault(s["generator_model"], []).append(s)
        for model, chunk in by_model.items():
            # Include a uniqueness instruction via retry_notes in run_chunk_generate
            pending = list(chunk)
            accepted: dict[str, dict] = {}
            retry_notes = {
                s["scenario_id"]: "Your previous prompt or reply duplicated another scenario. Write an original opening/conversation wording AND a completely distinct reply."
                for s in pending
            }
            for attempt in range(4):
                payload = call_codex(model, build_gen_prompt(pending, profile, retry_notes), GEN_SCHEMA)
                by_id = {x["scenario_id"]: x for x in payload.get("items", []) if isinstance(x, dict) and "scenario_id" in x}
                next_pending, next_notes = [], {}
                for spec in pending:
                    sid = spec["scenario_id"]
                    row = by_id.get(sid)
                    if row is None:
                        next_pending.append(spec)
                        next_notes[sid] = "Missing item"
                        continue
                    try:
                        validate_raw_row(spec, row, facts, tok)
                        accepted[sid] = row
                    except Exception as exc:
                        next_pending.append(spec)
                        next_notes[sid] = str(exc)
                if not next_pending:
                    break
                pending, retry_notes = next_pending, next_notes
            if len(accepted) != len(chunk):
                raise RuntimeError(f"dedupe {model} failed: {retry_notes}")
            new_raw = [accepted[s["scenario_id"]] for s in chunk]
            for s, r in zip(chunk, new_raw, strict=True):
                raw_by_batch[s["batch"]][s["scenario_id"]] = r
            _, new_rev = run_chunk_review(f"dedupe:{model}", chunk, new_raw, profile, facts, tok)
            for v in new_rev:
                sid = v["scenario_id"]
                b = next(s["batch"] for s in chunk if s["scenario_id"] == sid)
                rev_by_batch[b][sid] = v

    for b in batches:
        b_specs = [s for s in manifest if s["batch"] == b]
        write_jsonl(OUT / "raw" / f"{b}.jsonl", [raw_by_batch[b][s["scenario_id"]] for s in b_specs])
        write_jsonl(OUT / "reviewed" / f"{b}.jsonl", [rev_by_batch[b][s["scenario_id"]] for s in b_specs])


def run_astra_audit(profile: dict) -> None:
    train_rows = read_jsonl(OUT / "exports/train_1024.jsonl")
    sample = random.Random(42).sample(train_rows, min(25, len(train_rows)))
    compact = [{"example_id": r["example_id"], "category": r["category"], "relationship": r["relationship"], "prompt": r["prompt_1024"], "reply": r["reply"]} for r in sample]
    prompt = (
        "You are Astra (gpt-6.2-astra) performing final QA spot-audit on 25 random NO-RAG train rows from persona-synth-v2.\n"
        "Do NOT run shell commands or read files. Return ONLY JSON matching the schema.\n"
        "Audit focus: "
        + profile["work_division"]["astra_audit_focus"]
        + "\nCheck natural Mexican Spanish voice (haha/hahaha, omitted ¿/¡, no robotic AI tone), NO-RAG persona consistency, and zero leaks.\n\n"
        + json.dumps({"facts": profile["facts"], "sample_rows": compact}, ensure_ascii=False)
    )
    res = call_codex("gpt-6.2-astra", prompt, AUDIT_SCHEMA, timeout_s=300)
    audit_path = OUT / "astra_spot_audit.json"
    audit_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit_path.chmod(0o600)
    print("ASTRA SPOT AUDIT:", json.dumps(res, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["generate", "review", "export", "audit", "all"], required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--chunk-size", type=int, default=10)
    args = p.parse_args()

    manifest, facts, profile = load_specs()
    tok = ByteBPE.load(TOKENIZER)
    batches = [f"batch_{i:02d}" for i in range(1, 11)]

    if args.stage in ("generate", "all"):
        raw_dir = OUT / "raw"
        raw_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        raw_dir.chmod(0o700)
        pending_batches = [b for b in batches if not (raw_dir / f"{b}.jsonl").is_file()]
        tasks = []
        for batch in pending_batches:
            b_specs = [s for s in manifest if s["batch"] == batch]
            for model in ("gpt-6.2-sol", "gpt-6-luna"):
                m_specs = [s for s in b_specs if s["generator_model"] == model]
                for idx in range(0, len(m_specs), args.chunk_size):
                    ch = m_specs[idx : idx + args.chunk_size]
                    tasks.append((f"{batch}:{model}:{idx}", batch, model, ch))
        if tasks:
            by_batch: dict[str, dict[str, dict]] = {b: {} for b in pending_batches}
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(run_chunk_generate, tid, model, ch, profile, facts, tok): (tid, batch)
                    for tid, batch, model, ch in tasks
                }
                for fut in as_completed(futs):
                    tid, batch = futs[fut]
                    _, items = fut.result()
                    for item in items:
                        by_batch[batch][item["scenario_id"]] = item
                    print(f"generated {tid} ({len(items)} rows)", flush=True)
            for batch in pending_batches:
                b_specs = [s for s in manifest if s["batch"] == batch]
                ordered = [by_batch[batch][s["scenario_id"]] for s in b_specs]
                dest = raw_dir / f"{batch}.jsonl"
                write_jsonl(dest, ordered)
                print(f"wrote {dest.relative_to(ROOT)} sha256={sha(dest)}", flush=True)

    if args.stage in ("review", "all"):
        rev_dir = OUT / "reviewed"
        rev_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        rev_dir.chmod(0o700)
        pending_batches = [b for b in batches if not (rev_dir / f"{b}.jsonl").is_file()]
        tasks = []
        raw_by_batch = {b: {r["scenario_id"]: r for r in read_jsonl(OUT / "raw" / f"{b}.jsonl")} for b in pending_batches}
        for batch in pending_batches:
            b_specs = [s for s in manifest if s["batch"] == batch]
            for idx in range(0, len(b_specs), args.chunk_size):
                ch = b_specs[idx : idx + args.chunk_size]
                tasks.append((f"{batch}:{idx}", batch, ch, [raw_by_batch[batch][s["scenario_id"]] for s in ch]))
        if tasks:
            by_batch = {b: {} for b in pending_batches}
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(run_chunk_review, tid, ch, rch, profile, facts, tok): (tid, batch)
                    for tid, batch, ch, rch in tasks
                }
                for fut in as_completed(futs):
                    tid, batch = futs[fut]
                    _, items = fut.result()
                    for item in items:
                        by_batch[batch][item["scenario_id"]] = item
                    print(f"reviewed {tid} ({len(items)} rows)", flush=True)
            for batch in pending_batches:
                b_specs = [s for s in manifest if s["batch"] == batch]
                ordered = [by_batch[batch][s["scenario_id"]] for s in b_specs]
                dest = rev_dir / f"{batch}.jsonl"
                write_jsonl(dest, ordered)
                print(f"wrote {dest.relative_to(ROOT)} sha256={sha(dest)}", flush=True)

    if args.stage in ("export", "all"):
        dedupe_replies(manifest, profile, facts, tok)
        export_and_mix(manifest, facts)

    if args.stage in ("audit", "all"):
        run_astra_audit(profile)


if __name__ == "__main__":
    main()
