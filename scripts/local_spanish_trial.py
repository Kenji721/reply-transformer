"""Measure a byte decoder on Spanish documents held out before windowing."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time
import tomllib
import unicodedata

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reply_transformer import mlx_training
from reply_transformer.config import EOS, WINDOW
from reply_transformer.models import Decoder


def windows(documents):
    result = []
    for doc in documents:
        tokens = [*doc["text"].encode(), EOS]
        for start in range(0, len(tokens) - 1, WINDOW):
            chunk = tokens[start:start + WINDOW + 1]
            result.append((chunk[:-1], chunk[1:]))
    return result


@torch.inference_mode()
def loss(model, rows):
    total = 0
    count = 0
    for x, y in rows:
        logits = model(torch.tensor([x]))[0]
        total += F.cross_entropy(logits, torch.tensor(y), reduction="sum").item()
        count += len(y)
    return total / count


@torch.inference_mode()
def complete(model, prompt, limit):
    ids = list(prompt.encode())
    result = []
    for _ in range(limit):
        p = model(torch.tensor([ids[-WINDOW:]]))[0, -1].softmax(dim=-1)
        token = int(torch.multinomial(p, 1))
        if token == EOS:
            break
        result.append(token)
        ids.append(token)
    return bytes(result).decode(errors="backslashreplace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/spanish_byte_diagnostic.toml")
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    corpus = ROOT / cfg["corpus"]
    if not 0 < cfg["training_group_fraction"] < 1 or cfg["epochs"] < 1:
        parser.error("Choose a training fraction between zero and one and at least one epoch")
    docs = [json.loads(line) for line in corpus.read_text().splitlines()]
    rng = random.Random(cfg["seed"])
    groups = {}
    for doc in docs:
        key = " ".join(unicodedata.normalize("NFC", doc["text"]).casefold().split())
        groups.setdefault(key, []).append(doc)
    keys = sorted(groups)
    rng.shuffle(keys)
    boundary = int(cfg["training_group_fraction"] * len(keys))
    if not 0 < boundary < len(keys):
        parser.error("The split must contain at least one group on each side")
    train_docs, dev_docs = ([d for key in part for d in groups[key]] for part in (keys[:boundary], keys[boundary:]))
    train, dev = windows(train_docs), windows(dev_docs)
    torch.manual_seed(cfg["seed"])
    model = Decoder().eval()
    before = loss(model, dev)
    pairs = Counter((a, b) for x, y in train for a, b in zip(x, y))
    counts = Counter(a for x, _ in train for a in x)
    baseline = sum(-math.log((pairs[a,b] + 1) / (counts[a] + EOS + 1))
                   for x,y in dev for a,b in zip(x,y)) / sum(len(y) for _,y in dev)
    schedule = []
    for _ in range(cfg["epochs"]):
        batch = train.copy()
        rng.shuffle(batch)
        schedule.extend(batch)
    start = time.perf_counter()
    mlx_training.train(model, schedule, len(schedule), cfg["learning_rate"], None)
    seconds = time.perf_counter() - start
    after = loss(model, dev)
    torch.manual_seed(cfg["seed"])
    prompts = cfg["prompts"]
    report = dict(config=cfg, seed=cfg["seed"], corpus_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
                  train_ids=[d["id"] for d in train_docs], development_ids=[d["id"] for d in dev_docs],
                  epochs=cfg["epochs"], steps=len(schedule), train_targets=sum(len(y) for _,y in schedule),
                  development_targets=sum(len(y) for _,y in dev), seconds=seconds,
                  dev_loss_initial=before, dev_loss_bigram=baseline, dev_loss_final=after,
                  samples={prompt:complete(model, prompt, cfg["generation_bytes"]) for prompt in prompts})
    folder = ROOT / "outputs/reports"
    folder.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="spanish-byte-", dir=folder))
    models = ROOT / "outputs/models" / run.name
    models.mkdir(parents=True)
    torch.save(model.state_dict(), models / "final.pt")
    (run / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(run, len(train_docs), len(dev_docs), {k:v for k,v in report.items() if not k.endswith("_ids")})


if __name__ == "__main__":
    main()
