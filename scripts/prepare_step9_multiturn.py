#!/usr/bin/env python3
"""Create quarantined, local-only multi-turn review examples from train groups.

No test/dev text is exported. Outputs are private review material, not a training
corpus. Intent is intentionally unset pending context-only annotation.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
import re
from pathlib import Path

from whatsapp_inventory import load_chats
from audit_step9_provisional import mid
from reply_transformer.tokenization import ByteBPE

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "private/audits/step9"
OUT = ROOT / "private/reply-pilot/review-v1"
TOKENIZER = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
TOKENIZER_SHA = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.chmod(0o600)
    os.replace(temporary, path)


def render(turns, target, intent=""):
    # Count the exact deterministic tagged skeleton and preserve target bubble breaks.
    context = "".join(
        f"<{t['role']}>\n" + "\n".join(t["bubbles"]) + "\n" for t in turns
    )
    return context + "<INTENT>\n" + intent + "\n<REPLY>\n" + "\n".join(target)


def trim(turns, target, tokenizer, limit):
    # Estimate a suffix, then verify the exact combined tokenization.
    kept = []
    estimated = len(tokenizer.encode(render([], target))) + 1
    for turn in reversed(turns):
        cost = len(
            tokenizer.encode(f"<{turn['role']}>\n" + "\n".join(turn["bubbles"]) + "\n")
        )
        if estimated + cost > limit:
            break
        kept.insert(0, turn)
        estimated += cost
    tokens = len(tokenizer.encode(render(kept, target))) + 1
    while kept and tokens > limit:
        kept.pop(0)
        tokens = len(tokenizer.encode(render(kept, target))) + 1
    return {
        "turns": kept,
        "token_count_with_eos_without_intent": tokens,
        "dropped_turns": len(turns) - len(kept),
        "fits": bool(kept) and tokens <= limit,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-file", type=Path)
    args = parser.parse_args()
    query = (
        args.query_file.read_text(encoding="utf8").strip().casefold()
        if args.query_file
        else ""
    )
    if digest(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Tokenizer digest mismatch")
    manifest_path = AUDIT / "manifest-provisional-v1.json"
    if (
        digest(manifest_path)
        != "f04ccf5ee4c061da13e9bb35a3439d5ad8c7894b4bc83bbb0d0a610cd5870bd1"
    ):
        raise ValueError("Untrusted manifest")
    report = json.loads((AUDIT / "report-provisional-v1.json").read_text())
    groups = json.loads(manifest_path.read_text())
    chats, _ = load_chats(ROOT / "private/whatsapp")
    if (
        sha256("".join(c["content_hash"] for c in chats).encode()).hexdigest()
        != report["source_revision_sha256"]
    ):
        raise ValueError("Source revision mismatch")
    sender_counts = Counter(
        sender for c in chats for sender in {m.sender for m in c["messages"]}
    )
    assert sender_counts.most_common(2)[0][1] > sender_counts.most_common(2)[1][1]
    writer = sender_counts.most_common(1)[0][0]
    lookup = {c["chat_id"]: c for c in chats}
    tokenizer = ByteBPE.load(TOKENIZER)
    records, targets_only, summary, query_hits = [], [], Counter(), []
    for group in groups:
        if group["split"] != "train":
            continue
        chat = lookup[group["chat_id"]]
        senders = {m.sender for m in chat["messages"]}
        if len(senders) != 2 or writer not in senders:
            summary["train_groups_excluded_not_two_sender"] += 1
            continue
        summary["train_direct_groups"] += 1
        index = {mid(chat, i): i for i in range(len(chat["messages"]))}
        positions = [index[x] for x in group["message_ids"]]
        assert positions == sorted(positions)
        for target_ids in group["target_message_ids"]:
            if not target_ids or not set(target_ids).issubset(group["message_ids"]):
                raise ValueError("Target not contained within group")
            target_idx = [index[x] for x in target_ids]
            assert target_idx == sorted(target_idx)
            first = target_idx[0]
            context_positions = [i for i in positions if i < first]
            assert all(chat["messages"][i].sender == writer for i in target_idx)
            assert context_positions and any(
                chat["messages"][i].sender != writer
                and not chat["messages"][i].is_placeholder
                for i in context_positions
            )
            context = []
            for i in context_positions:
                message = chat["messages"][i]
                role = "WRITER" if message.sender == writer else "CONTACT"
                if context and context[-1]["role"] == role:
                    context[-1]["bubbles"].append(message.text)
                    context[-1]["message_ids"].append(mid(chat, i))
                else:
                    context.append(
                        {
                            "role": role,
                            "bubbles": [message.text],
                            "message_ids": [mid(chat, i)],
                        }
                    )
            targets = [chat["messages"][i].text for i in target_idx]
            reasons = [
                "consent_unverified",
                "redaction_unverified",
                "intent_not_annotated",
                "episode_boundary_not_reviewed",
            ]
            if any(
                chat["messages"][i].is_placeholder
                for i in context_positions + target_idx
            ):
                reasons.append("placeholder_in_example")
            if (
                chat["messages"][first].ts - chat["messages"][context_positions[-1]].ts
            ).total_seconds() > 12 * 3600:
                reasons.append("long_gap_before_reply_over_12h")
            if any(
                (chat["messages"][b].ts - chat["messages"][a].ts).total_seconds() > 300
                for a, b in zip(target_idx, target_idx[1:])
            ):
                reasons.append("outgoing_bubble_gap_over_5m")
            variants = {
                str(limit): trim(context, targets, tokenizer, limit)
                for limit in (256, 1024)
            }
            for limit, v in variants.items():
                if v["dropped_turns"]:
                    reasons.append(
                        "context_trim_requires_essential_context_review_" + limit
                    )
                if not v["fits"]:
                    reasons.append("does_not_fit_" + limit)
            item_id = sha256(("example-v1:" + "".join(target_ids)).encode()).hexdigest()
            # The context-only annotation view does not depend on gold reply length.
            context_only = trim(context, [], tokenizer, 768)
            retained_context = context_only.pop("turns")
            supervised_1024 = variants["1024"].pop("turns")
            variants["256"].pop("turns")
            record = {
                "example_id": item_id,
                "group_id": group["group_id"],
                "source_split": "train",
                "chat_type": "two_sender",
                "context_turns": retained_context,
                "context_only_budget_768": context_only,
                "intent": None,
                "eligibility": "quarantined",
            }
            records.append(record)
            targets_only.append(
                {
                    "example_id": item_id,
                    "target_message_ids": target_ids,
                    "reply_bubbles": targets,
                    "variants": variants,
                    "quarantine_reasons": sorted(set(reasons)),
                    "eligibility": "quarantined",
                }
            )
            summary.update(set(reasons))
            summary["examples"] += 1
            summary["fit_256_without_intent"] += variants["256"]["fits"]
            summary["fit_1024_without_intent"] += variants["1024"]["fits"]
            summary["trimmed_256"] += bool(variants["256"]["dropped_turns"])
            summary["trimmed_1024"] += bool(variants["1024"]["dropped_turns"])
            # Search train-only, immediate input only; no query text in output.
            if (
                query
                and context
                and context[-1]["role"] == "CONTACT"
                and any(query in bubble.casefold() for bubble in context[-1]["bubbles"])
            ):
                all_prior = "\n".join(
                    bubble.casefold() for t in context for bubble in t["bubbles"]
                )
                kept_prior = "\n".join(
                    bubble.casefold()
                    for t in retained_context
                    for bubble in t["bubbles"]
                )
                supervised_prior = "\n".join(
                    bubble.casefold()
                    for t in supervised_1024
                    for bubble in t["bubbles"]
                )
                query_indices = [
                    i
                    for i in context_positions
                    if chat["messages"][i].sender != writer
                    and query in chat["messages"][i].text.casefold()
                ]
                query_index = query_indices[-1]
                permitted = {
                    message_id: candidate["group_id"]
                    for candidate in groups
                    if candidate["split"] == "train"
                    and candidate["chat_id"] == group["chat_id"]
                    for message_id in candidate["message_ids"]
                }
                earlier = [
                    (i, msg)
                    for i, msg in enumerate(chat["messages"][:query_index])
                    if mid(chat, i) in permitted
                    and msg.ts <= chat["messages"][query_index].ts
                ]
                edc_mentions = [
                    (i, msg)
                    for i, msg in earlier
                    if re.search(r"\bedc\b", msg.text.casefold())
                ]
                nearest = edc_mentions[-1] if edc_mentions else None
                query_hits.append(
                    {
                        "group_id": group["group_id"],
                        "example_id": item_id,
                        "matched_last_contact_turn": True,
                        "earlier_train_source_messages_checked": len(earlier),
                        "earlier_train_edc_mentions": len(edc_mentions),
                        "nearest_edc_seconds_before_query": (
                            int(
                                (
                                    chat["messages"][query_index].ts - nearest[1].ts
                                ).total_seconds()
                            )
                            if nearest
                            else None
                        ),
                        "nearest_edc_across_group_boundary": (
                            permitted[mid(chat, nearest[0])] != group["group_id"]
                            if nearest
                            else None
                        ),
                        "explicit_edc_full_context": bool(
                            re.search(r"\bedc\b", all_prior)
                        ),
                        "explicit_edc_retained_context_only_768": bool(
                            re.search(r"\bedc\b", kept_prior)
                        ),
                        "explicit_edc_retained_supervised_1024": bool(
                            re.search(r"\bedc\b", supervised_prior)
                        ),
                        "explicit_music_cue_full_context": any(
                            x in all_prior
                            for x in (
                                "música",
                                "musica",
                                "canción",
                                "cancion",
                                "festival",
                                "edc",
                            )
                        ),
                        "explicit_music_cue_retained_context_only_768": any(
                            x in kept_prior
                            for x in (
                                "música",
                                "musica",
                                "canción",
                                "cancion",
                                "festival",
                                "edc",
                            )
                        ),
                        "dropped_turns_1024": variants["1024"]["dropped_turns"],
                    }
                )
    OUT.mkdir(parents=True, exist_ok=True)
    OUT.chmod(0o700)
    path = OUT / "quarantined-context-only.jsonl"
    path_tmp = path.with_suffix(".jsonl.tmp")
    with path_tmp.open("w", encoding="utf8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    path_tmp.chmod(0o600)
    os.replace(path_tmp, path)
    target_path = OUT / "quarantined-targets.jsonl"
    target_tmp = target_path.with_suffix(".jsonl.tmp")
    with target_tmp.open("w", encoding="utf8") as handle:
        for target in targets_only:
            handle.write(json.dumps(target, ensure_ascii=False, sort_keys=True) + "\n")
    target_tmp.chmod(0o600)
    os.replace(target_tmp, target_path)
    summary_report = {
        "status": "all_quarantined_not_training_ready",
        "scope": "provisional training split, chats with exactly two observed senders",
        "manifest_sha256": digest(manifest_path),
        "source_revision_sha256": report["source_revision_sha256"],
        "tokenizer_sha256": TOKENIZER_SHA,
        "script_sha256": digest(Path(__file__)),
        "counts": dict(sorted(summary.items())),
        "query_check_train_only": query_hits,
        "query_hit_count": len(query_hits),
        "format": "ordered WRITER/CONTACT turns, individual bubbles retained, original target bubbles joined with newline; intent unset; EOS counted separately",
        "trim_notice": "Context-only annotation retains a 768-token suffix independent of target. Supervised token counts assume empty intent, so fit is an upper bound on future coverage. Any trimming needs essential-context review before use. No context crosses an assigned group.",
        "limitations": [
            "All records are quarantined: consent, redaction, context-only intent and semantic boundary review have not been verified.",
            "Two observed senders do not prove reply attribution; chronological adjacency alone does not establish topic continuity.",
            "Quotes and references are not recovered by the source parser. Placeholder-marked examples remain quarantined.",
            "Examples with long reply gaps or outgoing bubble gaps remain quarantined. No final-test text was inspected.",
        ],
    }
    dump(OUT / "report.json", summary_report)
    print("quarantined-context-only.jsonl", digest(path))
    print("quarantined-targets.jsonl", digest(target_path))
    print("report.json", digest(OUT / "report.json"))
    print(json.dumps(summary_report, indent=2))


if __name__ == "__main__":
    main()
