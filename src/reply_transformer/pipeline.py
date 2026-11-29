"""Run both fictional training stages and inspect one training prompt."""
import json
from pathlib import Path
from tempfile import mkdtemp

from .config import EXAMPLES, MODELS, REPORTS
from .features import encode_prompt
from .evaluate import preview
from .training import main as train


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    models = Path(mkdtemp(prefix="byte-smoke-", dir=MODELS))
    base = models / "base.pt"
    replies = models / "replies.pt"
    reply_data = EXAMPLES / "replies.jsonl"
    base_loss = train([str(EXAMPLES / "public.txt"), str(base)])
    reply_loss = train([str(reply_data), str(replies), "--post-train-from", str(base)])

    with reply_data.open(encoding="utf-8") as fixture:
        prompt = encode_prompt(json.loads(next(fixture)))
    reports = REPORTS / models.name
    reports.mkdir(parents=True)
    metrics = {"base_last_training_loss": base_loss, "reply_last_training_loss": reply_loss}
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    summary = ["# Fictional training prompt", "", bytes(prompt).decode(), "",
               "## Greedy predictions (up to 32 bytes)", ""]
    for checkpoint in (base, replies):
        result = preview(checkpoint, prompt)
        summary.append(f"- {checkpoint.name} generated {result!r}")
    (reports / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"Reports: {reports}")
