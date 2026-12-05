"""Prepare a writer review, learn from approved fictional examples, and export eligible targets."""
import argparse
import hashlib
import json
import os
import random
import unicodedata
from collections import Counter
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def save(path, records):
    # Exclusive creation protects writer edits from a repeated prepare or export.
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf8", opener=private_open) as out:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=out)


def private_open(path, flags):
    return os.open(path, flags, 0o600)


def index(records):
    result = {}
    for row in records:
        key = row["scenario_id"]
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError("Missing or duplicate scenario_id")
        result[key] = row
    return result


def required(row, field):
    value = row[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty {field}")
    return value


def fingerprint(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def design(row):
    return {field: required(row, field) for field in ("scenario_id", "context", "intent")}


CALIBRATION = Path(__file__).resolve().parents[1] / "examples" / "luna_tone_pilot.jsonl"


def normalized_context(row):
    context = unicodedata.normalize("NFC", required(row, "context"))
    return " ".join(context.casefold().split())


def check_originating_scenarios(records):
    calibration = index(rows(CALIBRATION))
    contexts = {normalized_context(row) for row in calibration.values()}
    for key, row in records.items():
        context = normalized_context(row)
        if key in calibration or context in contexts:
            raise ValueError(f"Repeated or reserved calibration scenario: {key}")
        contexts.add(context)


def read_manifest(path):
    records = index(rows(path))
    check_originating_scenarios(records)
    return records


def split(args):
    # Run on originating scenarios before requesting Luna variants.
    scenarios = index(rows(args.scenarios))
    check_originating_scenarios(scenarios)
    keys = sorted(scenarios)
    if len(keys) < 10:
        raise ValueError("Use at least ten originating scenarios for the 80/10/10 split")
    random.Random(42).shuffle(keys)
    train_end = len(keys) * 8 // 10
    dev_end = len(keys) * 9 // 10
    save(args.output, [dict(design(scenarios[key]), split="train" if i < train_end else
                            "development" if i < dev_end else "test") for i, key in enumerate(keys)])


def prepare(args):
    batch = index(rows(args.candidates))
    manifest = read_manifest(args.manifest) if args.manifest else {}
    if not batch:
        raise ValueError("Empty candidate batch")
    reviews = []
    for key, row in batch.items():
        scenario = design(row)
        partition = "calibration"
        if args.manifest:
            original = manifest[key]
            if design(original) != scenario or original["split"] not in {"train","development","test"}:
                raise ValueError(f"Scenario differs from frozen manifest: {key}")
            partition = original["split"]
        variants = row["candidates"]
        names = [required(v, "variant") for v in variants]
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Missing or duplicate variants: {key}")
        for variant in variants:
            required(variant, "reply")
        reviews.append(dict(scenario_id=key, source_hash=fingerprint(row), split=partition,
                            decision="pending", variant="", edited_reply="", tone_note=""))
    save(args.output, reviews)


def reviewed(args):
    candidates = index(rows(args.candidates))
    decisions = index(rows(args.review))
    if candidates.keys() != decisions.keys():
        raise ValueError("Review and candidate scenario IDs differ")
    manifest = read_manifest(args.manifest) if args.manifest else {}
    approved = []
    counts = Counter()
    for key, row in candidates.items():
        decision = decisions[key]
        partition = "calibration"
        if args.manifest:
            original = manifest[key]
            if design(original) != design(row) or original["split"] not in {"train","development","test"}:
                raise ValueError(f"Scenario differs from frozen manifest: {key}")
            partition = original["split"]
        if decision["source_hash"] != fingerprint(row) or decision["split"] != partition:
            raise ValueError(f"Candidate or review membership changed: {key}")
        action = decision["decision"]
        if action not in {"pending", "accept", "edit", "reject"}:
            raise ValueError(f"Unknown decision: {key}")
        counts[action] += 1
        if action in {"accept", "edit"}:
            variants = {v["variant"]: required(v,"reply") for v in row["candidates"]}
            reply = variants[decision["variant"]]
            if action == "edit":
                reply = required(decision,"edited_reply")
            elif decision.get("edited_reply"):
                raise ValueError(f"Use the edit decision to record revised text: {key}")
            approved.append((partition, dict(design(row), reply=reply, tone_note=decision["tone_note"])))
    return approved, counts


def export(args):
    approved, counts = reviewed(args)
    if args.command == "brief":
        records = [item for partition, item in approved if partition == "calibration"]
    else:
        records = [{k: item[k] for k in ("context","intent","reply")} for partition, item in approved
                   if partition == "train"]
    if records:
        save(args.output, records)
    print(json.dumps({"writer_decisions": dict(counts), "exported": len(records)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("split")
    plan.add_argument("scenarios", type=Path)
    plan.add_argument("output", type=Path)
    plan.set_defaults(run=split)
    for cmd in ("prepare", "brief", "train-rows"):
        sub = commands.add_parser(cmd)
        sub.add_argument("candidates", type=Path)
        if cmd != "prepare":
            sub.add_argument("review", type=Path)
        sub.add_argument("output", type=Path)
        if cmd != "brief":
            sub.add_argument("--manifest", type=Path, required=cmd == "train-rows")
        else:
            sub.set_defaults(manifest=None)
        sub.set_defaults(run=prepare if cmd == "prepare" else export)
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
