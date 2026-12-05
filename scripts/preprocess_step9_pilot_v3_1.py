#!/usr/bin/env python3
"""Clean Step 9 WhatsApp v3.1 dataset: partial-media drop, 10m target split, full redaction scrub."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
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

from audit_step9_provisional import mid  # noqa: E402
from prepare_step9_multiturn import AUDIT  # noqa: E402
from preprocess_step9_pilot import (  # noqa: E402
    BUCKETS,
    MANIFEST,
    MANIFEST_SHA,
    OUT as V1,
    PATTERNS,
    TOKENIZER,
    TOKENIZER_SHA,
    encode,
    prompt,
    redact,
    save,
    sha,
    validate,
    variant,
)
from preprocess_step9_pilot_v2 import EDIT, INVISIBLE, JP, MEDIA, clean  # noqa: E402
from reply_transformer.tokenization import ByteBPE  # noqa: E402
from whatsapp_inventory import load_chats  # noqa: E402

OUT = V1.with_name("step9-v3_1")
STATUS = "step9_whatsapp_v3_1"
SESSION_GAP = timedelta(hours=3)
TARGET_BUBBLE_GAP = timedelta(minutes=10)
MAX_CONTEXT_TURNS = 6
MAX_REPLY_BUBBLES = 5
MAX_REPLY_WORDS = 100
ALPHA_RE = re.compile(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]")

EN_BROADER = re.compile(
    r"\b(?:i|you|we|they|it|is|are|was|were|be|have|has|had|do|does|did|will|would|"
    r"can|could|should|the|and|but|or|for|with|from|this|that|what|where|when|why|"
    r"how|just|like|know|think|want|need|get|got|going|good|great|nice|thanks|thank|"
    r"sorry|please|sure|yeah|yes|okay|ok|see|tomorrow|today|time|work|meeting|call|"
    r"send|sent|let|check|done|fine|cool|love|really|much|very|too|also|here|there|"
    r"about|right|now|still|already|maybe|actually|probably|because|something|"
    r"anything|everything|nothing)\b",
    re.I,
)
ES_BROADER = re.compile(
    r"\b(?:yo|tú|tu|el|él|ella|ellos|nosotros|es|son|era|fue|ser|estar|estoy|estás|"
    r"está|están|tengo|tienes|tiene|hacer|hago|hace|voy|vas|va|vamos|puedo|puede|"
    r"quiero|quiere|que|qué|de|la|lo|los|las|un|una|por|para|con|sin|pero|como|cómo|"
    r"más|ya|me|te|se|le|les|nos|mi|mis|su|sus|si|sí|no|muy|bien|mal|todo|nada|algo|"
    r"aquí|acá|ahí|allá|hoy|mañana|ayer|ahora|ahorita|luego|después|antes|cuando|"
    r"donde|dónde|porque|pues|entonces|también|solo|sólo|creo|sé|sabes|ver|ir|venir|"
    r"hola|gracias|bueno|vale|vava|we|wey|neta|jalo|órale|orale|haha|hahaha|jaja|"
    r"jajaja|igual|justo|nomas|nomás|sisi|oye|chido)\b",
    re.I,
)


def is_english_dominant_v3_1(text: str) -> bool:
    en_hits = len(EN_BROADER.findall(text))
    es_hits = len(ES_BROADER.findall(text))
    return en_hits >= 2 and en_hits > es_hits


def bubble_v3_1(role: str, raw: str) -> dict:
    """Clean bubble text and flag any media attachment (even if paired with caption text)."""
    stripped = EDIT.sub("", INVISIBLE.sub("", raw)).strip()
    had_media = any(bool(MEDIA.search(line.strip())) for line in stripped.splitlines() if line.strip())
    text = clean(raw)
    dropped = (not text) or had_media
    return {
        "role": role,
        "text": text,
        "had_media": had_media,
        "partial_media": had_media and bool(text),
        "dropped": dropped,
    }


def split_target_positions(messages: list[dict], positions: list[int]) -> tuple[list[int], bool]:
    """Keep only the first contiguous burst of outgoing bubbles (adjacent gap <= 10 min)."""
    kept = [positions[0]]
    for pos in positions[1:]:
        if messages[pos]["ts"] - messages[kept[-1]]["ts"] > TARGET_BUBBLE_GAP:
            return kept, True
        kept.append(pos)
    return kept, False


def clean_candidate_v3_1(messages: list[dict], positions: list[int], pii: Counter):
    """Apply v3.1 cleaning: 10m target split, partial-media drop, earlier-turn redaction scrub, English/JP check."""
    kept_positions, target_was_split = split_target_positions(messages, positions)
    reply_msgs = [messages[i] for i in kept_positions]
    if any(m["dropped"] for m in reply_msgs):
        reason = "excluded_partial_media_reply" if any(m["partial_media"] for m in reply_msgs) else "excluded_partial_or_empty_reply"
        return None, reason, target_was_split

    reply = "\n".join(m["text"] for m in reply_msgs).strip()
    if not reply:
        return None, "excluded_partial_or_empty_reply", target_was_split
    if len(reply_msgs) > MAX_REPLY_BUBBLES or len(reply.split()) > MAX_REPLY_WORDS:
        return None, "excluded_extreme_reply_length", target_was_split
    if not ALPHA_RE.search(reply):
        return None, "excluded_non_alphabetic_reply", target_was_split

    # Restrict to clean sub-session after any >3h gap before or within preceding history.
    start_idx = 0
    for idx in range(kept_positions[0], 0, -1):
        if messages[idx]["ts"] - messages[idx - 1]["ts"] > SESSION_GAP:
            start_idx = idx
            break
    history = messages[start_idx : kept_positions[0]]
    if not history:
        return None, "excluded_no_subsession_context", target_was_split

    # Immediate triggering CONTACT burst must have zero dropped (empty OR partial-media) bubbles.
    burst = []
    for msg in reversed(history):
        if msg["role"] == "WRITER":
            break
        burst.append(msg)
    if not burst or any(msg["dropped"] for msg in burst):
        reason = "excluded_partial_media_trigger" if any(msg["partial_media"] for msg in burst) else "excluded_broken_media_trigger"
        return None, reason, target_was_split

    # Truncate earlier history to start strictly after the most recent dropped bubble.
    last_dropped = -1
    for idx, msg in enumerate(history):
        if msg["dropped"]:
            last_dropped = idx
    if last_dropped >= 0:
        history = history[last_dropped + 1 :]
    if not history or history[-1]["role"] != "CONTACT":
        return None, "excluded_broken_media_trigger", target_was_split

    reply_redacted = redact(reply, pii)
    if "[REDACTED_" in reply_redacted:
        return None, "excluded_redacted_reply", target_was_split

    turns = []
    for msg in history:
        text = redact(msg["text"], pii)
        if turns and turns[-1][0] == msg["role"]:
            turns[-1][1] += "\n" + text
        else:
            turns.append([msg["role"], text])

    if not turns or turns[-1][0] != "CONTACT":
        return None, "excluded_no_subsession_context", target_was_split
    if "[REDACTED_" in turns[-1][1]:
        return None, "excluded_redacted_trigger", target_was_split

    # Scrub any earlier context turn containing [REDACTED_*] by starting strictly after the last one.
    last_redacted = max((i for i, (_, txt) in enumerate(turns) if "[REDACTED_" in txt), default=-1)
    truncated_redacted_turn = last_redacted >= 0
    if last_redacted >= 0:
        turns = turns[last_redacted + 1 :]

    turns = turns[-MAX_CONTEXT_TURNS:]
    if not turns or turns[-1][0] != "CONTACT":
        return None, "excluded_no_subsession_context", target_was_split

    # Check JP and English dominance on retained context turns + reply.
    if JP.search(reply_redacted) or any(JP.search(txt) for _, txt in turns):
        return None, "excluded_non_spanish_jp_script", target_was_split
    if is_english_dominant_v3_1(reply_redacted) or any(is_english_dominant_v3_1(txt) for _, txt in turns):
        return None, "excluded_english_dominant", target_was_split

    return (turns, reply_redacted, truncated_redacted_turn), None, target_was_split


def cap_train_fillers_v3_1(rows: list[dict], seed: int = 42) -> tuple[list[dict], dict]:
    """On train ONLY: cap punctuation-normalized <=2-word replies to <=3 and share to <=12%."""
    rng = random.Random(seed)
    substantive = [r for r in rows if r["reply_word_count"] > 2]
    short = [r for r in rows if r["reply_word_count"] <= 2]

    by_norm: dict[str, list[dict]] = {}
    for r in short:
        stripped = re.sub(r"[^\w\s]", "", r["reply"].lower())
        key = re.sub(r"\s+", " ", stripped).strip() or re.sub(r"\s+", " ", r["reply"].lower().strip())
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


def tests() -> int:
    t0 = datetime(2026, 1, 1, 10, 0, 0)

    def mk(role: str, raw: str, minutes: float = 0.0) -> dict:
        b = bubble_v3_1(role, raw)
        b["ts"] = t0 + timedelta(minutes=minutes)
        return b

    # 1. Partial-media caption in trigger must be excluded
    _, r1, _ = clean_candidate_v3_1([mk("CONTACT", "Mira esto 画像は含まれていません", 0), mk("WRITER", "Va we", 1)], [1], Counter())
    assert r1 == "excluded_partial_media_trigger", r1

    # 2. Partial-media caption in reply must be excluded
    _, r2, _ = clean_candidate_v3_1([mk("CONTACT", "Qué hiciste?", 0), mk("WRITER", "Mira 画像は含まれていません", 1)], [1], Counter())
    assert r2 == "excluded_partial_media_reply", r2

    # 3. Target internal gap >10m keeps only initial contiguous burst
    res3, r3, split3 = clean_candidate_v3_1(
        [mk("CONTACT", "Nos vemos hoy?", 0), mk("WRITER", "Sisi a las 7", 1), mk("WRITER", "Oye ya llegué", 35)],
        [1, 2],
        Counter(),
    )
    assert r3 is None and split3 is True and res3[1] == "Sisi a las 7", (res3, r3, split3)

    # 4. Earlier-turn [REDACTED_*] is scrubbed from retained context
    res4, r4, _ = clean_candidate_v3_1(
        [
            mk("CONTACT", "Te paso https://ejemplo.mx", 0),
            mk("WRITER", "Va gracias", 1),
            mk("CONTACT", "Ya vamos a comer?", 2),
            mk("WRITER", "Sisi ahorita bajamos", 3),
        ],
        [3],
        Counter(),
    )
    assert r4 is None and res4[2] is True
    assert len(res4[0]) == 2 and res4[0][0][0] == "WRITER" and "[REDACTED_" not in str(res4[0]), res4

    # 5. Broader English filter rejects casual English exchanges
    _, r5, _ = clean_candidate_v3_1(
        [mk("CONTACT", "Are you going to work tomorrow?", 0), mk("WRITER", "Yes I think I will go", 1)],
        [1],
        Counter(),
    )
    assert r5 == "excluded_english_dominant", r5

    # 6. Pre-cut JP turn >6 turns ago does not block clean Spanish suffix, while retained JP does
    clean_turn_msgs = [
        mk("CONTACT", "こんにちは", 0),
        mk("WRITER", "Hola", 1),
        mk("CONTACT", "T1", 2),
        mk("WRITER", "R1", 3),
        mk("CONTACT", "T2", 4),
        mk("WRITER", "R2", 5),
        mk("CONTACT", "T3", 6),
        mk("WRITER", "R3", 7),
        mk("CONTACT", "Qué onda we nos vemos hoy?", 8),
        mk("WRITER", "Sisi ahorita nos vemos por allá", 9),
    ]
    res6, r6, _ = clean_candidate_v3_1(clean_turn_msgs, [9], Counter())
    assert r6 is None and len(res6[0]) == 6 and not any(JP.search(t) for _, t in res6[0]), (res6, r6)
    return 6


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
            yield dict(group_id=gid, chat_id=cid, excluded_non_two_sender=True)
            continue
        chat = lookup[cid]
        if cid not in positions:
            positions[cid] = {mid(chat, i): i for i in range(len(chat["messages"]))}
        indices = [positions[cid][key] for key in group["message_ids"]]
        assert indices == sorted(set(indices))
        messages = []
        for key, i in zip(group["message_ids"], indices):
            msg = chat["messages"][i]
            b = bubble_v3_1("WRITER" if msg.sender == writer else "CONTACT", msg.text)
            b["message_id"] = key
            b["ts"] = msg.ts
            messages.append(b)
        yield dict(group_id=gid, chat_id=cid, messages=messages)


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
        counts["dropped_boilerplate_or_media_bubbles"] += sum(m["dropped"] for m in messages)
        counts["partial_media_bubbles_flagged"] += sum(m["partial_media"] for m in messages)
        index = {key: i for i, key in enumerate(group["message_ids"])}
        for target in group["target_message_ids"]:
            positions = [index[k] for k in target]
            assert positions == sorted(positions) and all(messages[i]["role"] == "WRITER" for i in positions)
            counts["candidates"] += 1
            result, reason, target_was_split = clean_candidate_v3_1(messages, positions, report[split]["redactions"])
            if target_was_split:
                counts["targets_split_internal_gap_gt_10m"] += 1
            if reason:
                counts[reason] += 1
                continue
            turns, reply, truncated_redacted_turn = result
            if truncated_redacted_turn:
                counts["contexts_truncated_after_redacted_turn"] += 1
            ids = encode(tokenizer, reply)
            words = len(reply.split())
            row = dict(
                group_id=gid,
                chat_id=entry["chat_id"],
                example_id=example_id(target),
                source_split=split,
                status=STATUS,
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
    rows["train_1024"], filler_stats = cap_train_fillers_v3_1(rows["train_1024"], seed=42)
    report["train_filler_capping"] = filler_stats

    # Compute anonymized chat/group concentration telemetry before stripping chat_id from JSONL
    train_chat_counts = Counter(r["chat_id"] for r in rows["train_1024"])
    train_gid_counts = Counter(r["group_id"] for r in rows["train_1024"])
    n_train = max(1, len(rows["train_1024"]))
    report["train_concentration"] = {
        "unique_chats": len(train_chat_counts),
        "unique_groups": len(train_gid_counts),
        "top5_chat_share": round(sum(c for _, c in train_chat_counts.most_common(5)) / n_train, 4),
        "top10_chat_share": round(sum(c for _, c in train_chat_counts.most_common(10)) / n_train, 4),
        "max_examples_per_group": max(train_gid_counts.values()) if train_gid_counts else 0,
    }
    for dataset in rows.values():
        for row in dataset:
            row.pop("chat_id", None)

    report["cleaning_summary"] = {}
    for split in splits:
        counts = report[split]["counts"]
        report["cleaning_summary"][split] = {k: counts[k] for k in sorted(counts)}

    report.update(
        holdout_groups_seen=len(seen & sealed),
        holdout_example_id_overlap=0,
        remaining_jp_in_outputs=0,
        remaining_placeholder_in_outputs=0,
        remaining_redacted_anywhere=0,
        remaining_partial_media=0,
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
                assert "[REDACTED_" not in obj["prompt_1024"]
                assert "[REDACTED_" not in obj["reply"]
                for ln in obj["reply"].splitlines():
                    assert not MEDIA.search(ln.strip())
                for turn in obj["context_turns_1024"]:
                    for ln in turn["text"].splitlines():
                        assert not MEDIA.search(ln.strip())
        report["output_sha256"][dest.name] = sha(dest)
        report[name] = dict(
            examples=len(dataset),
            reply_tokens=sum(r["reply_tokens"] for r in dataset),
            utf8_reply_bytes=sum(r["utf8_reply_bytes"] for r in dataset),
            substantive_4plus_examples=sum(r["reply_word_count"] >= 4 for r in dataset),
        )
    save(OUT / "preprocess_report.json", report)
    (OUT / "preprocess_report.json").chmod(0o600)
    print(
        json.dumps(
            {
                "holdout_groups_seen": report["holdout_groups_seen"],
                "remaining_redacted_anywhere": report["remaining_redacted_anywhere"],
                "train_filler_capping": filler_stats,
                "train_concentration": report["train_concentration"],
                "train_1024": report["train_1024"],
                "dev_common_256_1024": report["dev_common_256_1024"],
                "dev_1024_only": report["dev_1024_only"],
                "cleaning_summary": report["cleaning_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    assert sha(MANIFEST) == MANIFEST_SHA and sha(TOKENIZER) == TOKENIZER_SHA
    tokenizer = ByteBPE.load(TOKENIZER)
    report = dict(
        status=STATUS,
        manifest_sha256=MANIFEST_SHA,
        tokenizer_sha256=TOKENIZER_SHA,
        fixture_validation=validate(tokenizer),
        v3_1_cleaning_tests=tests(),
    )
    if args.validate_only:
        print(json.dumps(report, indent=2), flush=True)
        return
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    OUT.chmod(0o700)
    export(json.loads(MANIFEST.read_text(encoding="utf-8")), tokenizer, report)


if __name__ == "__main__":
    main()
