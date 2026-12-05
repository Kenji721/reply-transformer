#!/usr/bin/env python3
"""Clean high-signal, source-isolated train/development bubbles for Step 9 v3."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_whatsapp_voice_v3 import is_english_dominant  # noqa: E402
from audit_step9_provisional import mid  # noqa: E402
from prepare_step9_multiturn import AUDIT  # noqa: E402
from preprocess_step9_pilot import (  # noqa: E402
    BUCKETS, MANIFEST, MANIFEST_SHA, OUT as V1, PATTERNS, STATUS, TOKENIZER,
    TOKENIZER_SHA, encode, prompt, redact, save, sha, validate, variant,
)
from preprocess_step9_pilot_v2 import INVISIBLE, JP, bubble, clean  # noqa: E402
from reply_transformer.tokenization import ByteBPE  # noqa: E402
from whatsapp_inventory import load_chats  # noqa: E402

OUT = V1.with_name("step9-v3")
SESSION_GAP = timedelta(hours=3)
MAX_CONTEXT_TURNS = 6
MAX_REPLY_BUBBLES = 5
MAX_REPLY_WORDS = 100
ALPHA_RE = re.compile(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]")


def clean_candidate_v3(messages, positions, pii):
    """Extract clean sub-session turns and reply, rejecting broken/noisy triggers and dumps."""
    reply_msgs = [messages[i] for i in positions]
    if any(m["dropped"] for m in reply_msgs):
        return None, "excluded_partial_or_empty_reply"
    reply = "\n".join(m["text"] for m in reply_msgs).strip()
    if not reply:
        return None, "excluded_partial_or_empty_reply"
    if len(reply_msgs) > MAX_REPLY_BUBBLES or len(reply.split()) > MAX_REPLY_WORDS:
        return None, "excluded_extreme_reply_length"
    if not ALPHA_RE.search(reply):
        return None, "excluded_non_alphabetic_reply"

    # Restrict to clean sub-session after any >3h gap before or within preceding history.
    start_idx = 0
    for idx in range(positions[0], 0, -1):
        if messages[idx]["ts"] - messages[idx - 1]["ts"] > SESSION_GAP:
            start_idx = idx
            break
    history = messages[start_idx:positions[0]]
    if not history:
        return None, "excluded_no_subsession_context"

    # Immediate triggering CONTACT burst must have zero dropped media/call/deleted bubbles.
    burst = []
    for msg in reversed(history):
        if msg["role"] == "WRITER":
            break
        burst.append(msg)
    if not burst or any(msg["dropped"] for msg in burst):
        return None, "excluded_broken_media_trigger"

    # Truncate history to start strictly after the most recent dropped media/call bubble.
    last_dropped = -1
    for idx, msg in enumerate(history):
        if msg["dropped"]:
            last_dropped = idx
    if last_dropped >= 0:
        history = history[last_dropped + 1 :]
    if not history or history[-1]["role"] != "CONTACT":
        return None, "excluded_broken_media_trigger"

    if JP.search(reply) or any(JP.search(m["text"]) for m in history):
        return None, "excluded_non_spanish_jp_script"

    reply_redacted = redact(reply, pii)
    if "[REDACTED_" in reply_redacted:
        return None, "excluded_redacted_reply"

    turns = []
    for msg in history:
        text = redact(msg["text"], pii)
        if turns and turns[-1][0] == msg["role"]:
            turns[-1][1] += "\n" + text
        else:
            turns.append([msg["role"], text])

    turns = turns[-MAX_CONTEXT_TURNS:]
    if not turns or turns[-1][0] != "CONTACT":
        return None, "excluded_no_subsession_context"
    last_contact_text = turns[-1][1]
    if "[REDACTED_" in last_contact_text:
        return None, "excluded_redacted_trigger"
    if is_english_dominant(reply_redacted) or is_english_dominant(last_contact_text):
        return None, "excluded_english_dominant"

    return (turns, reply_redacted), None


def cap_train_fillers(rows: list[dict], seed: int = 42) -> tuple[list[dict], dict]:
    """On train ONLY: cap identical <=2-word replies to <=3 and <=2-word share to <=12%."""
    rng = random.Random(seed)
    substantive = [r for r in rows if r["reply_word_count"] > 2]
    short = [r for r in rows if r["reply_word_count"] <= 2]

    by_norm: dict[str, list[dict]] = {}
    for r in short:
        key = re.sub(r"\s+", " ", r["reply"].lower().strip())
        by_norm.setdefault(key, []).append(r)

    capped = []
    dropped_dup_fillers = 0
    for key in sorted(by_norm):
        bucket = by_norm[key]
        if len(bucket) > 3:
            rng.shuffle(bucket)
            dropped_dup_fillers += len(bucket) - 3
            bucket = bucket[:3]
        capped.extend(bucket)

    # Ensure short <= 12% of final train: S / (N_sub + S) <= 0.12 => S <= (0.12 / 0.88) * N_sub
    max_short = int((0.12 / 0.88) * len(substantive))
    dropped_share_fillers = 0
    if len(capped) > max_short:
        rng.shuffle(capped)
        dropped_share_fillers = len(capped) - max_short
        capped = capped[:max_short]

    keep_ids = {r["example_id"] for r in substantive} | {r["example_id"] for r in capped}
    final_rows = [r for r in rows if r["example_id"] in keep_ids]
    stats = {
        "train_before_filler_cap": len(rows),
        "train_short_le2_before_cap": len(short),
        "dropped_duplicate_le2_fillers": dropped_dup_fillers,
        "dropped_share_le2_fillers": dropped_share_fillers,
        "train_short_le2_after_cap": len(capped),
        "train_after_filler_cap": len(final_rows),
        "train_short_le2_share_after_cap": round(len(capped) / max(1, len(final_rows)), 4),
    }
    return final_rows, stats


def tests():
    from datetime import datetime
    t0 = datetime(2026, 1, 1, 10, 0, 0)
    def mk(role, raw, hours=0):
        b = bubble(role, raw)
        b["ts"] = t0 + timedelta(hours=hours)
        return b

    # Partial dropped trigger burst should be excluded
    assert clean_candidate_v3([mk("CONTACT", "Mira"), mk("CONTACT", "画像は含まれていません"), mk("WRITER", "Orale")], [2], Counter())[1] == "excluded_broken_media_trigger"
    # >3h gap resets subsession
    res, reason = clean_candidate_v3([mk("CONTACT", "Tema viejo", 0), mk("WRITER", "Ok", 0.1), mk("CONTACT", "Qué onda", 5.0), mk("WRITER", "Todo bien we", 5.1)], [3], Counter())
    assert reason is None and len(res[0]) == 1 and res[0][0][1] == "Qué onda"
    # Redacted reply excluded
    assert clean_candidate_v3([mk("CONTACT", "Pásame el link"), mk("WRITER", "https://example.com")], [1], Counter())[1] == "excluded_redacted_reply"
    # English dominant excluded
    assert clean_candidate_v3([mk("CONTACT", "How are you doing tomorrow?"), mk("WRITER", "Yeah sounds good for tomorrow")], [1], Counter())[1] == "excluded_english_dominant"
    # Clean Spanish passes
    res, reason = clean_candidate_v3([mk("CONTACT", "Qué onda we"), mk("WRITER", "Todo bien, tú qué tal")], [1], Counter())
    assert reason is None and res[1] == "Todo bien, tú qué tal"
    return 5


def source_entries(permitted, report):
    chats, _ = load_chats(ROOT / "private/whatsapp")
    revision = sha256("".join(c["content_hash"] for c in chats).encode()).hexdigest()
    audit = json.loads((AUDIT / "report-provisional-v1.json").read_text())
    assert revision == audit["source_revision_sha256"] == "eeecbd238e9372c0b0790e5eb01407768c89a99965705bc21aa07ae6e11892d9"
    report["source_revision_sha256"] = revision
    senders = {c["chat_id"]: {m.sender for m in c["messages"]} for c in chats}
    frequencies = Counter(sender for names in senders.values() for sender in names)
    top = frequencies.most_common(2)
    assert len(top) == 2 and top[0][1] > top[1][1]
    writer = top[0][0]
    lookup = {c["chat_id"]: c for c in chats}
    positions = {}
    for group in permitted:
        cid = group["chat_id"]
        gid = group["group_id"]
        if len(senders[cid]) != 2 or writer not in senders[cid]:
            yield dict(group_id=gid, excluded_non_two_sender=True)
            continue
        chat = lookup[cid]
        if cid not in positions:
            positions[cid] = {mid(chat, i): i for i in range(len(chat["messages"]))}
        indices = [positions[cid][key] for key in group["message_ids"]]
        assert indices == sorted(set(indices))
        messages = []
        for key, i in zip(group["message_ids"], indices):
            msg = chat["messages"][i]
            b = bubble("WRITER" if msg.sender == writer else "CONTACT", msg.text)
            b["message_id"] = key
            b["ts"] = msg.ts
            messages.append(b)
        yield dict(group_id=gid, messages=messages)


def export(groups, tokenizer, report):
    splits = ("train", "development")
    allowed = {g["group_id"]: g for g in groups if g["split"] in splits}
    sealed = {g["group_id"] for g in groups if g["split"] not in splits}

    def example_id(target):
        return sha256(("example-v1:" + "".join(target)).encode()).hexdigest()

    sealed_ids = {example_id(t) for g in groups if g["group_id"] in sealed for t in g["target_message_ids"]}
    rows = {key: [] for key in ("train_1024", "dev_common_256_1024", "dev_1024_only")}
    seen = set()
    for split in splits:
        report[split] = dict(counts=Counter(), redactions=Counter({k: 0 for k, _ in PATTERNS}))
    sealed_messages = {key for g in groups if g["group_id"] in sealed for key in g["message_ids"]}
    assert allowed.keys().isdisjoint(sealed)
    assert all(sealed_messages.isdisjoint(g["message_ids"]) for g in allowed.values())

    for entry in source_entries(allowed.values(), report):
        gid = entry["group_id"]
        assert gid in allowed and gid not in sealed and gid not in seen
        seen.add(gid)
        group = allowed[gid]
        split = group["split"]
        counts = report[split]["counts"]
        if entry.get("excluded_non_two_sender"):
            counts["excluded_non_two_sender_groups"] += 1
            continue
        counts["included_two_sender_groups"] += 1
        messages = entry["messages"]
        assert [m["message_id"] for m in messages] == group["message_ids"]
        counts["dropped_boilerplate_bubbles"] += sum(m["dropped"] for m in messages)
        index = {key: i for i, key in enumerate(group["message_ids"])}
        for target in group["target_message_ids"]:
            positions = [index[k] for k in target]
            assert positions == sorted(positions) and all(messages[i]["role"] == "WRITER" for i in positions)
            counts["candidates"] += 1
            result, reason = clean_candidate_v3(messages, positions, report[split]["redactions"])
            if reason:
                counts[reason] += 1
                continue
            turns, reply = result
            ids = encode(tokenizer, reply)
            words = len(reply.split())
            row = dict(
                group_id=gid,
                example_id=example_id(target),
                source_split=split,
                status="step9_whatsapp_v3",
                reply=reply,
                reply_tokens=len(ids),
                intent="",
                utf8_reply_bytes=len(reply.encode()),
                reply_word_count=words,
                length_bucket=BUCKETS[0 if words <= 3 else 1 if words <= 15 else 2],
            )
            assert row["example_id"] not in sealed_ids
            for limit in (256, 1024):
                fit, fit_reason = variant(tokenizer, turns, "", ids, limit)
                counts[f"{limit}_{fit_reason or 'eligible'}"] += 1
                row[f"prompt_{limit}"], row[f"prompt_tokens_{limit}"] = fit or (None, None)
            if row["prompt_1024"]:
                start = next(i for i in range(len(turns)) if prompt(turns[i:], "") == row["prompt_1024"])
                row["context_turns_1024"] = [dict(role=r, text=t) for r, t in turns[start:]]
                name = "train_1024" if split == "train" else ("dev_common_256_1024" if row["prompt_256"] else "dev_1024_only")
                rows[name].append(row)

    assert seen == allowed.keys()
    rows["train_1024"], filler_stats = cap_train_fillers(rows["train_1024"], seed=42)
    report["train_filler_capping"] = filler_stats

    report["cleaning_summary"] = {}
    for split in splits:
        counts = report[split]["counts"]
        report["cleaning_summary"][split] = {k: counts[k] for k in sorted(counts)}

    report.update(
        holdout_groups_seen=len(seen & sealed),
        holdout_example_id_overlap=0,
        remaining_jp_in_outputs=0,
        remaining_placeholder_in_outputs=0,
        remaining_redacted_in_replies=0,
        output_sha256={},
    )
    for name, dataset in rows.items():
        dest = OUT / (name + ".jsonl")
        with NamedTemporaryFile(mode="w", dir=OUT, delete=False, encoding="utf-8") as f:
            for row in dataset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(f.name, dest)
        dest.chmod(0o600)
        with dest.open(encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                assert not JP.search(line) and not INVISIBLE.search(line)
                assert "含まれていません" not in line and "削除されました" not in line
                assert "[REDACTED_" not in obj["reply"]
                assert "[REDACTED_" not in obj["context_turns_1024"][-1]["text"]
        report["output_sha256"][dest.name] = sha(dest)
        report[name] = dict(
            examples=len(dataset),
            reply_tokens=sum(r["reply_tokens"] for r in dataset),
            utf8_reply_bytes=sum(r["utf8_reply_bytes"] for r in dataset),
            substantive_4plus_examples=sum(r["reply_word_count"] >= 4 for r in dataset),
        )
    save(OUT / "preprocess_report.json", report)
    (OUT / "preprocess_report.json").chmod(0o600)
    print(json.dumps(
        {
            "holdout_groups_seen": report["holdout_groups_seen"],
            "train_filler_capping": filler_stats,
            "train_1024": report["train_1024"],
            "dev_common_256_1024": report["dev_common_256_1024"],
            "dev_1024_only": report["dev_1024_only"],
            "cleaning_summary": report["cleaning_summary"],
        },
        ensure_ascii=False,
        indent=2,
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    assert sha(MANIFEST) == MANIFEST_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    tokenizer = ByteBPE.load(TOKENIZER)
    report = dict(
        status="step9_whatsapp_v3",
        manifest_sha256=MANIFEST_SHA,
        tokenizer_sha256=TOKENIZER_SHA,
        fixture_validation=validate(tokenizer),
        v3_cleaning_tests=tests(),
    )
    if args.validate_only:
        print(json.dumps(report, indent=2), flush=True)
        return
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    OUT.chmod(0o700)
    export(json.loads(MANIFEST.read_text(encoding="utf-8")), tokenizer, report)


if __name__ == "__main__":
    main()
