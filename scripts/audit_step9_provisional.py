#!/usr/bin/env python3
"""Counts/IDs-only, provisional Step 9 audit; never exports chat content.

This is not a frozen dataset: unresolved continuation and consent reviews remain.
"""

from collections import Counter, defaultdict
from datetime import timedelta
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import json, re, unicodedata
from whatsapp_inventory import load_chats
from reply_transformer.tokenization import ByteBPE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "private/audits/step9"


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf8",
    )
    path.chmod(0o600)


def mid(chat, i):
    return sha256((chat["content_hash"] + ":" + str(i)).encode()).hexdigest()


def main():
    chats, _ = load_chats(ROOT / "private/whatsapp")
    counts = Counter(s for c in chats for s in {m.sender for m in c["messages"]})
    if len(counts) < 2 or counts.most_common(2)[0][1] == counts.most_common(2)[1][1]:
        raise ValueError("Writer identification is ambiguous")
    writer = counts.most_common(1)[0][0]
    old = []
    groups = []
    cross_day = 0
    nonmonotonic = 0
    no_target_runs = 0
    for c in chats:
        msgs = c["messages"]
        nonmonotonic += sum(b.ts < a.ts for a, b in zip(msgs, msgs[1:]))
        if writer not in {m.sender for m in msgs}:
            continue
        # Reconstruct the exact old 12-hour eligible episode ordering.
        valid = [(i, m) for i, m in enumerate(msgs) if not m.is_placeholder]
        eps = []
        for item in valid:
            if not eps or item[1].ts - eps[-1][-1][1].ts > timedelta(hours=12):
                eps.append([])
            eps[-1].append(item)
        for ep in eps:
            seen = False
            usable = False
            for i, m in ep:
                if m.sender != writer:
                    seen = True
                elif seen:
                    usable = True
            if usable:
                old.append(
                    (
                        ep[0][1].ts,
                        ep[-1][1].ts,
                        c["chat_id"],
                        {mid(c, i) for i, m in ep},
                    )
                )
        # Conservative 48h runs over all source messages, including placeholders.
        eps = []
        for item in enumerate(msgs):
            if not eps or item[1].ts - eps[-1][-1][1].ts > timedelta(hours=48):
                eps.append([])
            elif item[1].ts.date() != eps[-1][-1][1].ts.date():
                cross_day += 1
            eps[-1].append(item)
        for ep in eps:
            seen = False
            replies = []
            run = []
            for i, m in ep:
                if m.sender == writer and not m.is_placeholder:
                    if seen:
                        run.append((i, m))
                else:
                    if run:
                        replies.append(run)
                        run = []
                    if m.sender != writer and not m.is_placeholder:
                        seen = True
            if run:
                replies.append(run)
            if not replies:
                no_target_runs += 1
            if replies:
                ids = [mid(c, i) for i, m in ep]
                gid = sha256(("group-v1:" + "".join(ids)).encode()).hexdigest()
                groups.append(
                    {
                        "id": gid,
                        "chat_id": c["chat_id"],
                        "start": min(m.ts for _, m in ep),
                        "end": max(m.ts for _, m in ep),
                        "timestamp_inversion": any(
                            b[1].ts < a[1].ts for a, b in zip(ep, ep[1:])
                        ),
                        "message_ids": ids,
                        "replies": replies,
                    }
                )
    old.sort(key=lambda e: (e[0], e[1], e[2]))
    n = len(old)
    i1 = int(n * 0.70)
    i2 = int(n * 0.85)
    old_c1, old_c2 = old[i1][0], old[i2][0]
    old_dev = [e for e in old if e[0] >= old_c1 and e[1] <= old_c2]
    protected = set().union(*(e[3] for e in old[:i1] + old_dev))
    groups.sort(key=lambda g: (g["start"], g["end"], g["id"]))
    n2 = len(groups)
    if n2 < 3:
        raise ValueError("Insufficient candidate groups")
    cut1 = groups[int(n2 * 0.7)]["start"]
    cut2 = groups[int(n2 * 0.85)]["start"]
    for g in groups:
        if g["start"] < cut1 <= g["end"] or g["start"] < cut2 <= g["end"]:
            g["split"] = "excluded_cutoff"
        elif g["end"] < cut1:
            g["split"] = "train"
        elif g["start"] >= cut1 and g["end"] < cut2:
            g["split"] = "development"
        elif g["start"] >= cut2:
            g["split"] = "test"
        else:
            g["split"] = "excluded_cutoff"
        if g["timestamp_inversion"]:
            g["split"] = "excluded_timestamp_inversion"
        if g["split"] == "test" and protected.intersection(g["message_ids"]):
            g["split"] = "excluded_prior_exposure"
    # Long, substantive normalized reply exact / high-similarity pairs only.
    # Candidate pairs share a token bigram. Restrict to >=30 chars and >=5 words;
    # generic short utterances are not treated as leakage.
    index = defaultdict(set)
    examples = []
    short_exact = defaultdict(Counter)
    short_context = defaultdict(list)
    chat_by_id = {c["chat_id"]: c for c in chats}
    for gi, g in enumerate(groups):
        if g["split"] not in ("train", "development", "test"):
            continue
        for run in g["replies"]:
            s = norm("\n".join(m.text for _, m in run))
            words = re.findall(r"\w+", s)
            if len(s) < 30 or len(words) < 5:
                if s:
                    short_exact[sha256(s.encode()).hexdigest()][g["split"]] += 1
                    chat = chat_by_id[g["chat_id"]]
                    group_ids = set(g["message_ids"])
                    context = [
                        norm(m.text)
                        for i, m in enumerate(chat["messages"][: run[0][0]])
                        if mid(chat, i) in group_ids and not m.is_placeholder
                    ]
                    if context:
                        key = sha256(
                            json.dumps([context, s], ensure_ascii=False).encode()
                        ).hexdigest()
                        short_context[key].append(gi)
                continue
            k = len(examples)
            examples.append((gi, s))
            for bg in set(zip(words, words[1:])):
                index[bg].add(k)
    short_pairs = sum(
        c["train"] * c["development"]
        + c["train"] * c["test"]
        + c["development"] * c["test"]
        for c in short_exact.values()
    )
    pairs = set()
    for hits in index.values():
        hits = sorted(hits)
        for p, a in enumerate(hits):
            ga, sa = examples[a]
            for b in hits[p + 1 :]:
                gb, sb = examples[b]
                if ga == gb or groups[ga]["split"] == groups[gb]["split"]:
                    continue
                if 2 * min(len(sa), len(sb)) / (len(sa) + len(sb)) < 0.9:
                    continue
                pairs.add((a, b))
    overlaps = Counter()
    removals = set()
    rank = {"train": 0, "development": 1, "test": 2}
    for a, b in sorted(pairs):
        ga, sa = examples[a]
        gb, sb = examples[b]
        ratio = SequenceMatcher(None, sa, sb, autojunk=False).ratio()
        if ratio < 0.9:
            continue
        s1 = groups[ga]["split"]
        s2 = groups[gb]["split"]
        overlaps["exact" if sa == sb else "near"] += 1
        removals.add(ga if rank[s1] < rank[s2] else gb)
    short_context_pairs = 0
    for gis in short_context.values():
        for p, ga in enumerate(gis):
            for gb in gis[p + 1 :]:
                if ga == gb or groups[ga]["split"] == groups[gb]["split"]:
                    continue
                short_context_pairs += 1
                removals.add(
                    ga if rank[groups[ga]["split"]] < rank[groups[gb]["split"]] else gb
                )
    residual_substantive = sum(
        1
        for a, b in pairs
        if examples[a][0] not in removals
        and examples[b][0] not in removals
        and SequenceMatcher(
            None, examples[a][1], examples[b][1], autojunk=False
        ).ratio()
        >= 0.9
    )
    assert residual_substantive == 0
    for i in removals:
        groups[i]["split"] = "excluded_overlap"
    split_counts = Counter(g["split"] for g in groups)
    manifest = []
    for g in groups:
        manifest.append(
            {
                "group_id": g["id"],
                "chat_id": g["chat_id"],
                "writer_id": "writer_01",
                "start": g["start"].isoformat(),
                "end": g["end"].isoformat(),
                "message_ids": g["message_ids"],
                "target_message_ids": [
                    [mid(chat_by_id[g["chat_id"]], i) for i, m in run]
                    for run in g["replies"]
                ],
                "timestamp_inversion": g["timestamp_inversion"],
                "reply_count": len(g["replies"]),
                "split": g["split"],
            }
        )
    sets = {s: set() for s in ("train", "development", "test")}
    for g in groups:
        if g["split"] in sets:
            assert not sets[g["split"]].intersection(g["message_ids"])
            sets[g["split"]].update(g["message_ids"])
    assert all(
        not sets[a] & sets[b]
        for a, b in [
            ("train", "development"),
            ("train", "test"),
            ("development", "test"),
        ]
    )
    assert max(g["end"] for g in groups if g["split"] == "train") < min(
        g["start"] for g in groups if g["split"] == "development"
    )
    assert max(g["end"] for g in groups if g["split"] == "development") < min(
        g["start"] for g in groups if g["split"] == "test"
    )
    tok_path = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
    tok_hash = sha256(tok_path.read_bytes()).hexdigest()
    assert (
        tok_hash == "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"
    )
    tokenizer = ByteBPE.load(tok_path)
    token_counts = {
        split: sum(
            len(tokenizer.encode("\n".join(m.text for _, m in run)))
            for g in groups
            if g["split"] == split
            for run in g["replies"]
        )
        for split in ("train", "development", "test")
    }
    summary = {
        "audit_version": "provisional-v1",
        "audit_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "parser_script_sha256": sha256(
            (ROOT / "scripts/whatsapp_inventory.py").read_bytes()
        ).hexdigest(),
        "tokenizer_sha256": tok_hash,
        "split_reply_text_token_counts_no_eos": token_counts,
        "rules": "48-hour source-message adjacency; half-open cutoff boundaries; exclude timestamp inversions and prior train/dev message IDs from test; for normalized replies at least 30 characters and five words, compare shared-word-bigram candidates and remove earlier group at similarity >=0.90; short exact collisions counted; matching full normalized prior episode context plus target triggers exclusion.",
        "status": "provisional_not_frozen",
        "source_revision_sha256": sha256(
            "".join(c["content_hash"] for c in chats).encode()
        ).hexdigest(),
        "chats": len(chats),
        "old_12h_usable": n,
        "old_train_count": i1,
        "old_dev_count": len(old_dev),
        "old_holdout_count": n - i2,
        "old_train_message_ids": len(set().union(*(e[3] for e in old[:i1]))),
        "old_dev_message_ids": len(set().union(*(e[3] for e in old_dev))),
        "old_train_dev_message_ids": len(protected),
        "groups_48h": n2,
        "runs_without_attributable_target": no_target_runs,
        "cross_day_adjacencies_within_48h": cross_day,
        "source_timestamp_inversions": nonmonotonic,
        "cutoffs": [cut1.isoformat(), cut2.isoformat()],
        "split_groups": dict(sorted(split_counts.items())),
        "split_reply_counts": {
            s: sum(len(g["replies"]) for g in groups if g["split"] == s)
            for s in ("train", "development", "test")
        },
        "split_dates": {
            s: [
                (
                    min(
                        (g["start"] for g in groups if g["split"] == s), default=None
                    ).isoformat()
                    if any(g["split"] == s for g in groups)
                    else None
                ),
                (
                    max(
                        (g["end"] for g in groups if g["split"] == s), default=None
                    ).isoformat()
                    if any(g["split"] == s for g in groups)
                    else None
                ),
            ]
            for s in ("train", "development", "test")
        },
        "short_exact_cross_split_reply_pairs_before_removal": short_pairs,
        "short_exact_context_and_reply_pairs_before_removal": short_context_pairs,
        "residual_substantive_overlap_pairs": residual_substantive,
        "overlap_pairs_before_removal": dict(overlaps),
        "overlap_group_exclusions": len(removals),
        "retrospective_test_status": "Step 5 measured aggregate tokenizer fit across all usable episodes; fit used earlier train episodes. Step 6 evaluated the earlier development episodes. This is not a never-inspected final test.",
        "limitations": [
            "48-hour adjacency is a conservative heuristic, not proof of topic continuity or reply references.",
            "The parser does not extract quoted-message references; longer-gap continuations remain unresolved.",
            "Manual boundary audit, explicit consent evidence, redaction, and intent annotation remain pending.",
            "Near-duplicate detection is limited to >=30 characters, >=5 words, shared word bigram, and SequenceMatcher ratio >=0.90; semantic copies can be missed.",
            "Existing parser treats all U+200E-prefixed bodies as placeholders and may append continuation lines across system messages; parsing and attribution need review.",
            "No test text was manually reviewed.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    OUT.chmod(0o700)
    dump(OUT / "manifest-provisional-v1.json", manifest)
    dump(OUT / "report-provisional-v1.json", summary)
    for name in ("manifest-provisional-v1.json", "report-provisional-v1.json"):
        print(name, sha256((OUT / name).read_bytes()).hexdigest())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
