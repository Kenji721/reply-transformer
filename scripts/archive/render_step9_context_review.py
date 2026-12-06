#!/usr/bin/env python3
"""Render the one requested local case, using context-only records and metadata."""

from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "private/reply-pilot/review-v1"


def main():
    report = json.loads((BASE / "report.json").read_text(encoding="utf8"))
    hits = report["query_check_train_only"]
    if len(hits) != 1:
        raise ValueError("Expected exactly one matched context")
    match = hits[0]
    case = None
    with (BASE / "quarantined-context-only.jsonl").open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            if row["example_id"] == match["example_id"]:
                case = row
                break
    if case is None:
        raise ValueError("Context example not found")
    annotation = (
        (BASE / "user-retrospective-event.txt").read_text(encoding="utf8").strip()
    )
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>Local context review</title><style>body{font:16px system-ui;max-width:50rem;margin:2rem auto;padding:0 1rem;line-height:1.5;background:#fafafa;color:#222}article,aside{background:white;border:1px solid #ddd;padding:1rem;margin:1rem 0;border-radius:.5rem}.bubble{white-space:pre-wrap}small{color:#555}</style></head><body>",
        "<h1>Local context review</h1><p><strong>Private and quarantined.</strong> The historical response is omitted. This view contains only retained turns before the response.</p>",
        "<aside><strong>User-supplied retrospective event annotation</strong><p>"
        + escape(annotation)
        + "</p><small>Provided after the export; it is separate from the archived context and does not establish an artist preference.</small></aside>",
        "<aside><strong>Earlier unlinked mention</strong><p>A literal EDC mention was found in a different training group approximately 97.2 days before this input. Its connection to this exchange has not been established.</p></aside>",
        "<h2>Archived turns, in order</h2>",
    ]
    for turn in case["context_turns"]:
        parts.append("<article><strong>" + escape(turn["role"]) + "</strong>")
        parts.extend(
            '<p class="bubble">' + escape(bubble) + "</p>" for bubble in turn["bubbles"]
        )
        parts.append("</article>")
    parts.append("</body></html>")
    out = BASE / "matched-context-review.html"
    out.write_text("".join(parts), encoding="utf8")
    out.chmod(0o600)
    print("Rendered local context-only review:", out)


if __name__ == "__main__":
    main()
