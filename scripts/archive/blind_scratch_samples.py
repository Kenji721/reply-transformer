"""Create a blinded Spanish prompt sheet and separate answer key for saved runs."""

import argparse
import csv
import json
from pathlib import Path
import random

import mlx.core as mx
import numpy as np

from train_overnight_mlx import ROOT, ByteBPE
from reply_transformer.mlx_training import forward, generate_completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Local run names under outputs/reports")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if len(set(args.runs)) != len(args.runs):
        parser.error("Run names must be distinct")
    prompts = (ROOT / "prompts/scratch_coherence_es.txt").read_text().splitlines()
    if len(set(prompts)) != 24:
        raise ValueError("Expected 24 unique public prompts")
    rows = []
    for run in args.runs:
        report = json.loads((ROOT / "outputs/reports" / run / "results.json").read_text())
        cfg = report["config"]
        selected = report["final_public_eval"]
        tokenizer = ByteBPE.load(ROOT / cfg["tokenizer_path"])
        with np.load(ROOT / selected["checkpoint"] / "weights.npz") as saved:
            weights = {key: mx.array(saved[key]).astype(mx.bfloat16) for key in saved}

        def logits(params, ids):
            return forward(params, ids, cfg["layers"], cfg["heads"]).astype(mx.float32)

        for i, prompt in enumerate(prompts):
            result = generate_completion(logits, weights, tokenizer, prompt, cfg["context"], 64,
                                         0.8, 0.9, np.random.default_rng(420000 + i))
            rows.append((prompt, result["continuation"], run, selected["step"]))
    random.Random(20261129).shuffle(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "review.csv").open("w", newline="") as review, (args.out / "key.csv").open("w", newline="") as key:
        writer, lookup = csv.writer(review), csv.writer(key)
        writer.writerow(["id", "prompt", "continuation", "coherent_0_or_1", "failure_category"])
        lookup.writerow(["id", "run", "step"])
        for i, (prompt, continuation, run, step) in enumerate(rows, 1):
            writer.writerow([i, prompt, continuation, "", ""])
            lookup.writerow([i, run, step])
    print(f"{len(rows)} blinded samples from {len(args.runs)} runs")


if __name__ == "__main__":
    main()
