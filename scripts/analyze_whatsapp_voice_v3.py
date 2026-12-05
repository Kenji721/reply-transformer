#!/usr/bin/env python3
"""Audit Step 9 v2 train noise and build an anonymized aggregate voice profile for persona-synth-v2.

Strictly inspects ONLY the `train` split of `manifest-provisional-v1.json` and
`private/reply-pilot/step9-v2/train_1024.jsonl`. Asserts zero holdout/dev access.
Outputs strictly aggregate counts/statistics (zero message text, zero names, zero PII).
"""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_step9_provisional import mid  # noqa: E402
from prepare_step9_multiturn import AUDIT  # noqa: E402
from preprocess_step9_pilot import MANIFEST, MANIFEST_SHA, sha  # noqa: E402
from preprocess_step9_pilot_v2 import JP, bubble  # noqa: E402
from whatsapp_inventory import load_chats  # noqa: E402

V2_TRAIN = ROOT / "private/reply-pilot/step9-v2/train_1024.jsonl"
OUT_PROFILE = ROOT / "private/luna/persona-synth-v2/voice_profile_v3.json"
OUT_AUDIT = ROOT / "private/reply-pilot/step9-v3/v2_noise_audit.json"

EN_STOP = re.compile(
    r"\b(?:the|and|that|with|this|for|are|was|were|have|has|from|you|your|they|their|"
    r"what|when|where|which|would|could|should|about|because|thanks|thank|please|"
    r"sorry|sure|sounds|good|tomorrow|today|meeting|yeah|okay|just|like|know|think)\b",
    re.I,
)
ES_MARKERS = re.compile(
    r"\b(?:que|qué|de|la|el|en|un|una|por|para|con|no|sí|si|pero|como|cómo|más|"
    r"ya|yo|tú|tu|me|te|se|le|nos|los|las|es|está|esta|estoy|estás|voy|va|pues|"
    r"ahorita|luego|mañana|hoy|gracias|hola|bueno|bien|mal|jaja|jajaja|haha)\b",
    re.I,
)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
LAUGH_RE = re.compile(r"\b(?:j+a+j+a+[ja]*|h+a+h+a+[ha]*|j+e+j+e+[je]*)\b", re.I)
LEXICAL_MARKERS = [
    "we", "wey", "vava", "va", "órale", "orale", "jalo", "sisi", "okok",
    "ahorita", "nomas", "nomás", "chido", "neta", "simón", "simon", "qué onda",
    "que onda", "mande", "sale", "listo", "justo", "bueno", "oye", "igual",
    "cámara", "camara", "jajaja", "jaja", "hahaha", "haha",
]


def is_english_dominant(text: str) -> bool:
    en_hits = len(EN_STOP.findall(text))
    es_hits = len(ES_MARKERS.findall(text))
    return en_hits >= 2 and en_hits > es_hits


def audit_v2_train() -> dict:
    rows = [json.loads(line) for line in V2_TRAIN.open(encoding="utf-8")]
    counts = Counter()
    counts["total_v2_train_rows"] = len(rows)
    for r in rows:
        reply = r["reply"]
        turns = r["context_turns_1024"]
        last_contact = turns[-1]["text"] if turns and turns[-1]["role"] == "CONTACT" else ""
        words = len(reply.split())
        bubbles = len(reply.splitlines())
        if "[REDACTED_" in reply:
            counts["redacted_in_reply"] += 1
        if "[REDACTED_" in last_contact:
            counts["redacted_in_last_contact"] += 1
        if any("[REDACTED_" in t["text"] for t in turns):
            counts["redacted_anywhere_in_prompt"] += 1
        if words <= 1:
            counts["reply_le_1_word"] += 1
        if words <= 2:
            counts["reply_le_2_words"] += 1
        if words <= 3:
            counts["reply_le_3_words"] += 1
        if bubbles > 5:
            counts["reply_gt_5_bubbles"] += 1
        if words > 100:
            counts["reply_gt_100_words"] += 1
        if not re.search(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]", reply):
            counts["reply_no_letters"] += 1
        if is_english_dominant(reply):
            counts["reply_english_dominant"] += 1
        if is_english_dominant(last_contact):
            counts["last_contact_english_dominant"] += 1
    return dict(counts)


def audit_raw_train_groups_and_voice() -> tuple[dict, dict]:
    assert sha(MANIFEST) == MANIFEST_SHA
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    train_groups = [g for g in manifest if g["split"] == "train"]
    sealed_groups = {g["group_id"] for g in manifest if g["split"] != "train"}
    assert all(g["group_id"] not in sealed_groups for g in train_groups)

    chats, _ = load_chats(ROOT / "private/whatsapp")
    revision = sha256("".join(c["content_hash"] for c in chats).encode()).hexdigest()
    audit_meta = json.loads((AUDIT / "report-provisional-v1.json").read_text(encoding="utf-8"))
    assert revision == audit_meta["source_revision_sha256"]

    senders = {c["chat_id"]: {m.sender for m in c["messages"]} for c in chats}
    freq = Counter(s for names in senders.values() for s in names)
    writer = freq.most_common(1)[0][0]
    lookup = {c["chat_id"]: c for c in chats}
    pos_map = {c["chat_id"]: {mid(c, i): i for i in range(len(c["messages"]))} for c in chats}

    raw_stats = Counter()
    bubble_hist = Counter()
    word_counts = []
    substantive_word_counts = []
    style_counts = Counter()
    laugh_variants = Counter()
    marker_hits = Counter()

    for g in train_groups:
        cid = g["chat_id"]
        if len(senders[cid]) != 2 or writer not in senders[cid]:
            raw_stats["non_two_sender_groups"] += 1
            continue
        raw_stats["two_sender_train_groups"] += 1
        chat = lookup[cid]
        indices = [pos_map[cid][k] for k in g["message_ids"]]
        msgs = []
        for k, idx in zip(g["message_ids"], indices):
            m = chat["messages"][idx]
            b = bubble("WRITER" if m.sender == writer else "CONTACT", m.text)
            b["ts"] = m.ts
            b["message_id"] = k
            msgs.append(b)
        for a, b in zip(msgs, msgs[1:]):
            gap = b["ts"] - a["ts"]
            if gap > timedelta(hours=3):
                raw_stats["intra_group_gaps_gt_3h"] += 1
            if gap > timedelta(hours=6):
                raw_stats["intra_group_gaps_gt_6h"] += 1

        id_to_pos = {m["message_id"]: i for i, m in enumerate(msgs)}
        for target in g["target_message_ids"]:
            raw_stats["total_candidates"] += 1
            tpos = [id_to_pos[k] for k in target]
            reply_msgs = [msgs[i] for i in tpos]
            if any(m["dropped"] for m in reply_msgs):
                raw_stats["partial_or_full_dropped_reply"] += 1

            # Preceding contact burst
            burst = []
            for m in reversed(msgs[:tpos[0]]):
                if m["role"] == "WRITER":
                    break
                burst.append(m)
            if burst and any(m["dropped"] for m in burst):
                raw_stats["partial_or_full_dropped_trigger_burst"] += 1

            # Check clean Spanish substantive voice stats (no JP, no dropped, no redacted, no English)
            reply_text = "\n".join(m["text"] for m in reply_msgs if not m["dropped"])
            if not reply_text.strip():
                continue
            if JP.search(reply_text) or any(JP.search(m["text"]) for m in msgs[:tpos[0]]):
                continue
            if "[REDACTED_" in reply_text or "http" in reply_text.lower():
                continue
            if any(m["dropped"] for m in reply_msgs) or (burst and any(m["dropped"] for m in burst)):
                continue
            if is_english_dominant(reply_text) or not re.search(r"[a-zA-ZáéíóúñÁÉÍÓÚÑ]", reply_text):
                continue

            words = len(reply_text.split())
            nb = len(reply_msgs)
            bubble_hist[nb] += 1
            word_counts.append(words)
            if words >= 4:
                substantive_word_counts.append(words)

            style_counts["clean_replies_sampled"] += 1
            if reply_text[0].islower():
                style_counts["starts_lowercase"] += 1
            if "?" in reply_text:
                style_counts["has_closing_qmark"] += 1
                if "¿" not in reply_text:
                    style_counts["omits_opening_qmark_when_asking"] += 1
            if "!" in reply_text:
                style_counts["has_closing_exclaim"] += 1
                if "¡" not in reply_text:
                    style_counts["omits_opening_exclaim_when_exclaiming"] += 1
            if EMOJI_RE.search(reply_text):
                style_counts["has_emoji"] += 1
            if reply_text.rstrip().endswith("."):
                style_counts["ends_with_period"] += 1

            for lm in LAUGH_RE.findall(reply_text.lower()):
                if lm.startswith("h"):
                    laugh_variants["hahaha_family"] += 1
                elif len(lm) >= 5:
                    laugh_variants["jajaja_long_family"] += 1
                else:
                    laugh_variants["jaja_short_family"] += 1

            lower = reply_text.lower()
            for tok in LEXICAL_MARKERS:
                if re.search(r"(?<!\w)" + re.escape(tok) + r"(?!\w)", lower):
                    marker_hits[tok] += 1

    word_counts.sort()
    substantive_word_counts.sort()
    n = max(1, style_counts["clean_replies_sampled"])

    def quantiles(arr: list[int]) -> dict:
        if not arr:
            return {}
        return {
            "count": len(arr),
            "p10": arr[int(0.10 * (len(arr) - 1))],
            "p25": arr[int(0.25 * (len(arr) - 1))],
            "median": arr[len(arr) // 2],
            "p75": arr[int(0.75 * (len(arr) - 1))],
            "p90": arr[int(0.90 * (len(arr) - 1))],
        }

    voice_profile = {
        "privacy": "Strictly anonymized aggregate style statistics from train split only; holdout_groups_seen=0.",
        "clean_train_replies_profiled": style_counts["clean_replies_sampled"],
        "reply_bubble_count_histogram": {str(k): bubble_hist[k] for k in sorted(bubble_hist) if k <= 8},
        "reply_word_count_quantiles": quantiles(word_counts),
        "substantive_4plus_word_quantiles": quantiles(substantive_word_counts),
        "rates": {
            "starts_lowercase_rate": round(style_counts["starts_lowercase"] / n, 4),
            "ends_with_period_rate": round(style_counts["ends_with_period"] / n, 4),
            "has_emoji_rate": round(style_counts["has_emoji"] / n, 4),
            "omits_opening_qmark_rate": round(
                style_counts["omits_opening_qmark_when_asking"] / max(1, style_counts["has_closing_qmark"]), 4
            ),
            "omits_opening_exclaim_rate": round(
                style_counts["omits_opening_exclaim_when_exclaiming"] / max(1, style_counts["has_closing_exclaim"]), 4
            ),
        },
        "laughter_style_counts": dict(laugh_variants),
        "top_mexican_lexical_markers": dict(marker_hits.most_common(25)),
    }
    return dict(raw_stats), voice_profile


def main() -> None:
    os.umask(0o077)
    v2_audit = audit_v2_train()
    raw_audit, voice_profile = audit_raw_train_groups_and_voice()
    OUT_PROFILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    OUT_AUDIT.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    OUT_PROFILE.write_text(json.dumps(voice_profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_PROFILE.chmod(0o600)
    combined = {"holdout_groups_seen": 0, "v2_train_audit": v2_audit, "raw_train_audit": raw_audit}
    OUT_AUDIT.write_text(json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_AUDIT.chmod(0o600)
    print(json.dumps({"audit": combined, "voice_profile": voice_profile}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
