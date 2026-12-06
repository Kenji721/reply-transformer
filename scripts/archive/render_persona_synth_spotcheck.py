"""Render a private, stratified HTML spot check of approved/revised train scenarios."""
import hashlib
import html
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "private/luna/persona-synth-v1"
RELATIONSHIPS = ("close_friend", "partner", "family", "coworker_school", "acquaintance_service")
CATEGORIES = ("fact_grounded", "everyday_banter", "uncertainty_noncommittal")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def esc(value):
    return html.escape(str(value), quote=True)


def main():
    manifests = read(DATA / "manifest.jsonl")
    facts_doc = json.loads((DATA / "facts_catalog.json").read_text(encoding="utf-8"))
    catalog = facts_doc if isinstance(facts_doc, list) else facts_doc.get("facts", [])
    fact_map = {f["id"]: f.get("statement", f.get("text", "")) for f in catalog}
    raw, reviews = {}, {}
    for n in range(1, 5):
        batch = f"batch_{n:02d}"
        raw.update((r["scenario_id"], r) for r in read(DATA / "raw" / f"{batch}.jsonl"))
        reviews.update((r["scenario_id"], r) for r in read(DATA / "reviewed" / f"{batch}.jsonl"))
    candidates = defaultdict(list)
    for m in manifests:
        if m.get("batch") not in {f"batch_{n:02d}" for n in range(1, 5)} or m.get("split") != "train":
            continue
        sid = m["scenario_id"]
        review = reviews.get(sid)
        if not review or review.get("verdict") not in {"approve", "revise"}:
            continue
        if sid not in raw or m.get("relationship") not in RELATIONSHIPS or m.get("category") not in CATEGORIES:
            continue
        candidates[(m["relationship"], m["category"])].append((m, raw[sid], review))
    if any(not candidates[(r, c)] for r in RELATIONSHIPS for c in CATEGORIES):
        raise ValueError("Missing train coverage cell")
    rng = random.Random(42)
    selected = []
    # Seed coverage for each relationship and category, then fill from the remaining pool.
    for relationship in RELATIONSHIPS:
        pool = [x for key, rows in candidates.items() if key[0] == relationship for x in rows]
        rng.shuffle(pool)
        if pool:
            selected.append(pool[0])
    for category in CATEGORIES:
        pool = [x for key, rows in candidates.items() if key[1] == category for x in rows if x not in selected]
        rng.shuffle(pool)
        if pool:
            selected.append(pool[0])
    remaining = [x for key, pool in candidates.items() for x in pool if x not in selected]
    rng.shuffle(remaining)
    selected.extend(remaining[:25 - len(selected)])
    rng.shuffle(selected)
    if len(selected) != 25:
        raise ValueError("Could not select 25 examples")

    cards = []
    for m, row, review in selected:
        if m.get("split") != "train" or m.get("batch") not in {f"batch_{n:02d}" for n in range(1, 5)}:
            raise ValueError("Non-train scenario rejected")
        turns = row["turns"]
        last_contact = max(i for i, t in enumerate(turns) if t["role"] == "CONTACT")
        bubbles = []
        for i, turn in enumerate(turns):
            role = turn["role"]
            cls = "contact" if role == "CONTACT" else "writer"
            for j, message in enumerate(turn["bubbles"]):
                highlight = " final-contact" if i == last_contact and j == len(turn["bubbles"]) - 1 else ""
                bubbles.append(f'<div class="bubble {cls}{highlight}">{esc(message)}</div>')
        reply = review.get("revised_reply_bubbles") or row.get("reply_bubbles", [])
        facts = review.get("cited_fact_ids") or row.get("cited_fact_ids", [])
        badges = "".join(f'<span class="badge">{esc(fid)}{": " + esc(fact_map[fid]) if fid in fact_map else ""}</span>' for fid in facts)
        intent = row.get("writer_intent", "")
        scores = " · ".join(f'{esc(k)} {esc(v)}/2' for k, v in review["scores"].items())
        cards.append(f'<article><header><b>{esc(m["scenario_id"])}</b><span>{esc(m["relationship"])} · {esc(m["category"])}</span></header><div class="chat">{"".join(bubbles)}</div><aside>{badges}{f"<span class=\"badge intent\">INTENT · {esc(intent)}</span>" if intent else ""}</aside><h3>Approved / revised reply</h3><div class="chat">{"".join(f"<div class=\"bubble writer\">{esc(x)}</div>" for x in reply)}</div><footer>{scores}<br>Verdict: {esc(review["verdict"])}<br>Review: {esc(review.get("review_note", ""))}</footer></article>')
    page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Persona synthesis spot check</title><style>body{max-width:900px;margin:32px auto;padding:0 18px;background:#fff;color:#222;font:15px/1.5 Arial,sans-serif}h1{color:#990f3d}article{border-top:3px solid #990f3d;padding:18px 0 26px}header{display:flex;justify-content:space-between;color:#990f3d}.chat{display:flex;flex-direction:column;gap:7px;margin:16px 0}.bubble{max-width:75%;padding:10px 14px;border-radius:16px;background:#f1f1f1;white-space:pre-wrap}.contact{align-self:flex-start}.writer{align-self:flex-end;background:#f8e8ee}.final-contact{outline:2px solid #990f3d}.badge{display:inline-block;margin:3px;padding:5px 9px;border-radius:12px;background:#990f3d;color:#fff;font-size:12px}.intent{background:#fff;color:#990f3d;border:1px solid #990f3d}footer{border-top:1px solid #ddd;padding-top:10px;color:#555;font-size:13px}h3{color:#990f3d}</style></head><body><h1>Persona synthesis · spot check</h1>' + ''.join(cards) + '</body></html>'
    target = DATA / "spot_check.html"
    target.write_text(page, encoding="utf-8")
    target.chmod(0o600)
    print(f"count={len(selected)} bytes={target.stat().st_size} sha256={hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
