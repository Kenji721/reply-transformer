"""Select grounded personal facts for a teacher pilot. Inputs are local source snapshots."""
import argparse
import json
from pathlib import Path


def load_facts(notion, obsidian):
    facts = {}
    for item in json.loads(notion.read_text()):
        if not item["source"].startswith("https://app.notion.com/p/"):
            raise ValueError("Missing Notion source")
        facts[item["id"]] = item["statement"]
    for item in json.loads(obsidian.read_text())["facts"]:
        if item["status"].startswith("explicit_") and item["sources"]:
            if item["id"] in facts:
                raise ValueError("Duplicate fact ID")
            facts[item["id"]] = item["first_person_es"]
    return facts


def packetize(scenarios, facts):
    seen = set()
    for line in scenarios.read_text().splitlines():
        item = json.loads(line)
        key = item["packet_id"]
        if key in seen or not key:
            raise ValueError("Missing or duplicate packet ID")
        seen.add(key)
        turns = item["turns"]
        if not turns or turns[-1]["speaker"] != "other":
            raise ValueError(f"{key} must end at the incoming message")
        if any(t["speaker"] not in {"other", "writer"} or not t["text"].strip() for t in turns):
            raise ValueError(f"Invalid conversation turn in {key}")
        yield dict(packet_id=key, turns=turns, writer_intent=item.get("writer_intent"),
                   allowed_facts=[dict(id=i, statement=facts[i]) for i in item["fact_ids"]],
                   tone_observations=["Use ordinary conversational Spanish. Brief replies and multiple short bubbles are both common in the observed direct-chat sample. Match the situation."])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scenarios", "notion", "obsidian", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    records = list(packetize(args.scenarios, load_facts(args.notion, args.obsidian)))
    with args.output.open("x", encoding="utf8") as f:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
