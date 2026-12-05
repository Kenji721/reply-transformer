"""Export explicitly accepted grounded outgoing replies for local supervised training."""
import argparse
from pathlib import Path

from luna_reply_review import fingerprint, save
from review_luna_persona_batch import read_rows, verify


def example(packet, reply):
    roles = {"other": "CONTACT", "writer": "WRITER"}
    history = [f"<{roles[t['speaker']]}>\n{t['text']}" for t in packet["turns"]]
    if packet["allowed_facts"]:
        history.append("<FACTS>\n" + "\n".join(f["statement"] for f in packet["allowed_facts"]))
    return {"context": "\n".join(history), "intent": packet.get("writer_intent") or "", "reply": reply}


def export(candidates, decisions):
    by_id = {r["packet_id"]: r for r in decisions}
    if len(by_id) != len(decisions) or len(candidates) != len(decisions):
        raise ValueError("Mismatched review membership")
    result = []
    for item in candidates:
        packet, response = item["packet"], item["response"]
        verify(packet, response)
        review = by_id.pop(packet["packet_id"])
        if review["candidate_sha256"] != fingerprint(item):
            raise ValueError("Reviewed example changed")
        if review["decision"] in {"pending", "exclude"}:
            continue
        if review["decision"] != "accept" or response["decision"] != "reply":
            raise ValueError("Expected an accepted outgoing reply")
        result.append(example(packet, response["reply"]))
    return result


def verify_training_membership(candidates, manifest):
    frozen = {row["packet_id"]: row for row in manifest}
    if len(frozen) != len(manifest):
        raise ValueError("Duplicate scenario ID in manifest")
    for item in candidates:
        packet = item["packet"]
        row = frozen[packet["packet_id"]]
        if row["split"] != "train" or row["packet_sha256"] != fingerprint(packet):
            raise ValueError("Candidate differs from frozen training partition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "review", "output"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path, help="Frozen scenario membership for a training batch")
    mode.add_argument("--calibration-smoke", action="store_true", help="Isolated pipeline check on calibration examples")
    args = parser.parse_args()
    candidates = read_rows(args.candidates)
    if args.manifest:
        verify_training_membership(candidates, read_rows(args.manifest))
    records = export(candidates, read_rows(args.review))
    if records:
        save(args.output, records)
    print(f"Exported {len(records)} accepted replies")
