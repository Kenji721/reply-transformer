"""Validate Luna output against its inputs and render a local review with evidence."""
import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def verify(packet, response):
    if response["packet_id"] != packet["packet_id"]:
        raise ValueError("Response ID differs from packet ID")
    action = response["decision"]
    if action not in {"reply", "clarify", "skip"}:
        raise ValueError("Unknown decision")
    for field, needed in (("reply", action == "reply"), ("clarification", action == "clarify")):
        value = response[field]
        if needed and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Missing {field}")
        if not needed and value is not None:
            raise ValueError(f"Unexpected {field}")
    allowed = {row["id"]: row["statement"] for row in packet["allowed_facts"]}
    sources = response["grounded_evidence_ids"]
    if not isinstance(sources, list) or len(sources) != len(set(sources)) or set(sources) - allowed.keys():
        raise ValueError("Invalid cited facts")
    if action == "reply" and any(key in response["reply"] for key in allowed):
        raise ValueError("Internal citation in outgoing reply")
    return [allowed[key] for key in sources]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packets", "candidates", "review"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    packets = read_rows(args.packets)
    batch = read_rows(args.candidates)
    if packets != [item["packet"] for item in batch]:
        raise ValueError("Luna output differs from the frozen input packets")
    decisions = Counter()
    cards = []
    for packet, row in zip(packets, batch):
        response = row["response"]
        facts = verify(packet, response)
        decisions[response["decision"]] += 1
        turns = "".join(f'<p>{escape(t["speaker"])} · {escape(t["text"])}</p>' for t in packet["turns"])
        answer = response["reply"] or response["clarification"] or ""
        label = {"reply": "Borrador", "clarify": "Pregunta privada para Kenji", "skip": "Omitido"}[response["decision"]]
        citations = "".join(f"<li>{escape(s)}</li>" for s in facts)
        cards.append(f'<section>{turns}<p><b>{label}</b> · {escape(answer)}</p><ul>{citations}</ul></section>')
    html = ('<!doctype html><meta charset=utf-8><title>Revisión de Luna</title>'
            '<style>body{max-width:42rem;margin:3rem auto;font:17px/1.5 system-ui}section{border-top:1px solid #ccc}li{color:#444}</style>'
            '<h1>Borradores de Luna</h1><p>Conversaciones simuladas con datos personales documentados. Pendientes de revisión.</p>')
    with args.review.open("x", encoding="utf8") as handle:
        handle.write(html + "".join(cards))
    print(dict(decisions))


if __name__ == "__main__":
    main()
