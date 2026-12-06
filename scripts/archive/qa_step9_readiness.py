#!/usr/bin/env python3
"""Counts-only Step 9 readiness and deterministic pre-holdout boundary sample.

Never writes message text, contact names, or original filenames. This QA does
not infer consent, redact messages, inspect semantic continuity, or unseal test.
"""

from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from whatsapp_inventory import LINE_RE, load_chats
from audit_step9_provisional import mid

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "private/audits/step9"
MANIFEST = DIRECTORY / "manifest-provisional-v1.json"
REPORT = DIRECTORY / "report-provisional-v1.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    path.chmod(0o600)


def source_header_risks(chat_dir):
    """Locate parser ambiguity without retaining source text in outputs.

    Existing parser appends every unrecognized line to the most recent sender,
    including after a system header. Flag only source messages demonstrably
    affected by such an intervening header; other ambiguities remain possible.
    """
    affected = defaultdict(set)
    tally = Counter()
    for path in chat_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".zip":
            continue
        with zipfile.ZipFile(path) as archive:
            if "_chat.txt" not in archive.namelist():
                continue
            raw = archive.read("_chat.txt")
        source = sha256(raw).hexdigest()
        position = -1
        after_system = False
        for line in raw.decode("utf-8", errors="replace").splitlines():
            header = LINE_RE.match(line)
            if header:
                if ": " in header.group(8):
                    position += 1
                    after_system = False
                else:
                    tally["system_headers"] += 1
                    after_system = True
            elif after_system and position >= 0:
                tally["continuation_lines_after_system_headers"] += 1
                affected[source].add(position)
    return affected, tally


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    prior_report = json.loads(REPORT.read_text(encoding="utf-8"))
    chats, _ = load_chats(ROOT / "private/whatsapp")
    assert (
        sha256("".join(c["content_hash"] for c in chats).encode()).hexdigest()
        == prior_report["source_revision_sha256"]
    )
    by_chat = {c["chat_id"]: c for c in chats}
    sender_counts = Counter(
        sender for chat in chats for sender in {m.sender for m in chat["messages"]}
    )
    assert sender_counts.most_common(2)[0][1] > sender_counts.most_common(2)[1][1]
    writer = sender_counts.most_common(1)[0][0]
    affected, header_tally = source_header_risks(ROOT / "private/whatsapp")
    previous_cutoff = datetime.fromisoformat(prior_report["cutoffs"][1])
    id_to_group = {
        message_id: group for group in manifest for message_id in group["message_ids"]
    }
    assert len(id_to_group) == sum(len(g["message_ids"]) for g in manifest)
    risks = defaultdict(set)
    indicator_counts = Counter()
    boundary_candidates = []
    for chat in chats:
        messages = chat["messages"]
        senders = {m.sender for m in messages}
        if writer not in senders:
            continue
        is_group = len(senders) > 2
        for i, message in enumerate(messages):
            message_id = mid(chat, i)
            group = id_to_group.get(message_id)
            if group is None:
                continue
            gid = group["group_id"]
            if is_group:
                risks[gid].add("group_chat_recipient_ambiguous")
            if i in affected[chat["content_hash"]]:
                risks[gid].add("continuation_after_system_header")
            if message.is_placeholder:
                risks[gid].add("contains_placeholder")
                indicator_counts["placeholder_messages_in_manifest"] += 1
                if message.text.startswith("\u200e"):
                    tail = message.text.lstrip("\u200e\u200f\ufeff").strip()
                    if any(ch.isalnum() for ch in tail):
                        indicator_counts[
                            "marked_placeholder_with_alphanumeric_tail"
                        ] += 1
                    else:
                        indicator_counts[
                            "marked_placeholder_without_alphanumeric_tail"
                        ] += 1
            if (
                i
                and messages[i - 1].ts < previous_cutoff
                and message.ts < previous_cutoff
            ):
                prior_group = id_to_group.get(mid(chat, i - 1))
                if prior_group is None:
                    continue
                if group["split"] not in ("train", "development") or prior_group[
                    "split"
                ] not in ("train", "development"):
                    continue
                gap = (message.ts - messages[i - 1].ts).total_seconds()
                if gap < 0:
                    continue
                crosses_group = prior_group["group_id"] != gid
                crosses_day = messages[i - 1].ts.date() != message.ts.date()
                if crosses_group or crosses_day:
                    key = sha256(
                        ("boundary-v1:" + mid(chat, i - 1) + ":" + message_id).encode()
                    ).hexdigest()
                    boundary_candidates.append(
                        {
                            "boundary_id": key,
                            "left_group_id": prior_group["group_id"],
                            "right_group_id": gid,
                            "left_message_id": mid(chat, i - 1),
                            "right_message_id": message_id,
                            "gap_seconds": int(gap),
                            "crosses_group": crosses_group,
                            "crosses_day": crosses_day,
                        }
                    )
    # Stable pseudorandom rank; sample buckets separately for boundary coverage.
    buckets = {
        "between_groups": [x for x in boundary_candidates if x["crosses_group"]],
        "cross_day_within_group": [
            x
            for x in boundary_candidates
            if x["crosses_day"] and not x["crosses_group"]
        ],
    }
    sampled = []
    for name, bucket in buckets.items():
        for item in sorted(bucket, key=lambda x: x["boundary_id"])[:50]:
            sampled.append({"bucket": name, **item, "semantic_review": "not_started"})
    active = [g for g in manifest if g["split"] in ("train", "development", "test")]
    quarantine = []
    for group in manifest:
        issues = sorted(risks[group["group_id"]])
        if group["split"] in ("train", "development", "test"):
            issues += [
                "consent_evidence_not_verified",
                "local_redaction_not_verified",
                "semantic_boundary_review_not_complete",
            ]
        else:
            issues.append(group["split"])
        quarantine.append(
            {
                "group_id": group["group_id"],
                "provisional_split": group["split"],
                "eligibility": "quarantine",
                "reasons": sorted(issues),
            }
        )
    risk_counts = {
        name: sum(name in risks[g["group_id"]] for g in active)
        for name in (
            "group_chat_recipient_ambiguous",
            "continuation_after_system_header",
            "contains_placeholder",
        )
    }
    stats = {
        "version": "readiness-qa-v1",
        "status": "quarantined_pending_evidence_and_review",
        "inputs": {
            "manifest_sha256": digest(MANIFEST),
            "audit_report_sha256": digest(REPORT),
            "source_revision_sha256": prior_report["source_revision_sha256"],
            "qa_script_sha256": digest(Path(__file__)),
            "inventory_parser_sha256": digest(ROOT / "scripts/whatsapp_inventory.py"),
        },
        "provisional_active_groups": len(active),
        "groups_cleared_for_training_or_evaluation": 0,
        "groups_quarantined": len(manifest),
        "group_level_risk_counts_overlapping": risk_counts,
        "source_header_indicators": dict(header_tally),
        "placeholder_indicators": dict(indicator_counts),
        "pre_holdout_boundary_candidate_counts": {
            name: len(bucket) for name, bucket in buckets.items()
        },
        "pre_holdout_boundary_sample_counts": dict(
            Counter(x["bucket"] for x in sampled)
        ),
        "sample_status": "metadata-only; no manual semantic review",
        "consent_status": "No per-chat consent evidence verified by this audit; unknown, not evidence of absence.",
        "redaction_status": "No verified per-chat redaction evidence; raw parsed source is not certified redacted.",
        "rules": "All provisional groups are quarantined until consent, redaction and required boundary review are documented. Risk flags overlap; placeholder markers and group participation are indicators, not findings of bad data. Boundary sample uses only provisional train/development source pairs with both timestamps before test cutoff, ranked by SHA-256 boundary ID; maximum 50 per bucket.",
        "limitations": [
            "The parser can confuse sender and system lines containing colon-space; header checks do not establish perfect attribution.",
            "A marked message with alphanumeric content may still be a legitimate media or system placeholder; tail classification does not establish its meaning.",
            "No quote references, topic continuity or redaction quality were established; no manual review of final-test text was performed.",
            "Quarantine output is not an authorized or final split.",
        ],
    }
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    DIRECTORY.chmod(0o700)
    save(DIRECTORY / "quarantine-v1.json", quarantine)
    save(DIRECTORY / "boundary-sample-pre-holdout-v1.json", sampled)
    save(DIRECTORY / "readiness-qa-v1.json", stats)
    for filename in (
        "quarantine-v1.json",
        "boundary-sample-pre-holdout-v1.json",
        "readiness-qa-v1.json",
    ):
        print(filename, digest(DIRECTORY / filename))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
