#!/usr/bin/env python3
"""Train a Spanish causal LM on Apple Silicon with the upgraded MLX trainer.

Features: linear warmup + cosine LR decay, gradient clipping, periodic dev
evaluation, resumable checkpoints (weights, AdamW state, RNG, data cursor),
and both greedy and nucleus-sampled generations.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unicodedata

import mlx.core as mx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reply_transformer.mlx_training import train_lm  # noqa: E402
from reply_transformer.models import Decoder  # noqa: E402
from reply_transformer.streaming import ShardStreamer  # noqa: E402
from reply_transformer.tokenization import BOS, EOS, Hybrid  # noqa: E402


def split_docs(docs: list[dict], cfg: dict) -> tuple[list[dict], list[dict]]:
    rng = random.Random(int(cfg["seed"]))
    docs_copy = list(docs)
    rng.shuffle(docs_copy)
    selected = []
    seen = set()
    for doc in docs_copy:
        key = " ".join(unicodedata.normalize("NFC", doc["text"]).casefold().split())
        if key and key not in seen:
            selected.append(doc)
            seen.add(key)
        if len(selected) == int(cfg["max_documents"]):
            break
    n = int(len(selected) * float(cfg["train_group_fraction"]))
    return selected[:n], selected[n:]


def build_windows(tokenizer: Hybrid, docs: list[dict], context: int) -> tuple[np.ndarray, dict, list[dict]]:
    rows, counts, per_doc = [], Counter(), []
    for doc in docs:
        text = doc["text"]
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text, f"Round-trip failed: {doc['id']}"
        n_bytes = len(text.encode("utf-8"))
        counts.update(documents=1, bytes=n_bytes, text_tokens=len(ids), eos=1)
        per_doc.append(dict(id=doc["id"], bytes=n_bytes, text_tokens=len(ids), first_window=len(rows)))
        seq = [BOS] + ids + [EOS]
        for i in range(0, len(seq) - 1, context):
            row = seq[i : i + context + 1]
            rows.append(row + [-1] * (context + 1 - len(row)))
    data = np.asarray(rows, dtype=np.int32)
    counts["windows"] = len(data)
    assert int((data[:, 1:] >= 0).sum()) == counts["text_tokens"] + counts["eos"]
    assert int((data[:, 1:] == EOS).sum()) == counts["eos"]
    return data, dict(counts), per_doc


def load_corpus_and_windows(cfg: dict) -> tuple[Hybrid, np.ndarray, dict, np.ndarray, dict, list[dict], str, list[str], list[str]]:
    corpus = ROOT / cfg["corpus"]
    blob = corpus.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    manifest = json.loads((corpus.parent / "manifest.json").read_text(encoding="utf-8"))
    assert sha == manifest["documents_sha256"], "Corpus SHA-256 mismatch"
    docs = [json.loads(line) for line in blob.splitlines()]
    assert len(docs) == manifest["documents"] == len({d["id"] for d in docs})
    train_docs, dev_docs = split_docs(docs, cfg)
    assert not set(d["id"] for d in train_docs) & set(d["id"] for d in dev_docs)

    tokenizer = Hybrid.load(ROOT / cfg["tokenizer_path"])
    train_w, train_counts, _ = build_windows(tokenizer, train_docs, int(cfg["context"]))
    dev_w, dev_counts, dev_doc_meta = build_windows(tokenizer, dev_docs, int(cfg["context"]))
    return (
        tokenizer,
        train_w,
        train_counts,
        dev_w,
        dev_counts,
        dev_doc_meta,
        sha,
        [d["id"] for d in train_docs],
        [d["id"] for d in dev_docs],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mlx_upgraded_3_7m.json")
    parser.add_argument("--shards-manifest", type=Path, default=None, help="On-disk token shards manifest.json for streaming")
    parser.add_argument("--target-tokens", type=int, default=None, help="Target training tokens when streaming from shards")
    parser.add_argument("--run-name", type=str, default=None, help="Fixed output directory name under outputs/{reports,models}/")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint directory to resume from")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after this total step count (for testing resume)")
    parser.add_argument("--eval-every", type=int, default=None, help="Override eval_every from config")
    parser.add_argument("--checkpoint-every", type=int, default=None, help="Override checkpoint_every from config")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.shards_manifest is not None:
        cfg["shards_manifest"] = str(args.shards_manifest)
    if args.target_tokens is not None:
        cfg["target_tokens"] = int(args.target_tokens)
    if args.eval_every is not None:
        cfg["eval_every"] = args.eval_every
    if args.checkpoint_every is not None:
        cfg["checkpoint_every"] = args.checkpoint_every

    shards_manifest = Path(cfg["shards_manifest"]) if cfg.get("shards_manifest") else None
    if shards_manifest is not None and not shards_manifest.is_absolute():
        shards_manifest = ROOT / shards_manifest

    if shards_manifest is not None:
        # Stream training from on-disk shards; keep the fixed 800 dev docs from the local corpus
        corpus = ROOT / cfg["corpus"]
        blob = corpus.read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        docs = [json.loads(line) for line in blob.splitlines()]
        _, dev_docs = split_docs(docs, cfg)
        tokenizer = Hybrid.load(ROOT / cfg["tokenizer_path"])
        dev_w, dev_counts, dev_doc_meta = build_windows(tokenizer, dev_docs, int(cfg["context"]))
        streamer = ShardStreamer(shards_manifest, int(cfg["context"]), int(cfg["batch_size"]), seed=int(cfg["seed"]))
        train_w = None
        train_counts = streamer.manifest["counts"]
        train_ids = []
        dev_ids = [d["id"] for d in dev_docs]
    else:
        streamer = None
        tokenizer, train_w, train_counts, dev_w, dev_counts, dev_doc_meta, sha, train_ids, dev_ids = load_corpus_and_windows(cfg)

    (ROOT / "outputs/reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/models").mkdir(parents=True, exist_ok=True)
    if args.run_name:
        report_dir = ROOT / "outputs/reports" / args.run_name
        model_dir = ROOT / "outputs/models" / args.run_name
        report_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
    else:
        report_dir = Path(tempfile.mkdtemp(prefix="mlx-upgraded-", dir=ROOT / "outputs/reports"))
        model_dir = ROOT / "outputs/models" / report_dir.name
        model_dir.mkdir(parents=True, exist_ok=True)

    tokenizer.save(model_dir / "tokenizer.json")
    print("REPORT:", report_dir, flush=True)
    print("MODEL:", model_dir, flush=True)

    report = dict(
        config=cfg,
        corpus_sha256=sha,
        tokenizer_sha256=hashlib.sha256((ROOT / cfg["tokenizer_path"]).read_bytes()).hexdigest(),
        train_ids=train_ids,
        development_ids=dev_ids,
        device=mx.device_info()["device_name"],
        resumed_from=str(args.resume) if args.resume else None,
        protocol=dict(
            bos_id=BOS,
            eos_id=EOS,
            pad_id=-1,
            evaluation="All raw text targets plus separately reported EOS; non-overlapping targets and context reset every 128 positions.",
        ),
    )

    def save_report():
        tmp = report_dir / "results.json.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(report_dir / "results.json")

    save_report()
    torch.manual_seed(int(cfg["seed"]))
    net = Decoder(cfg["vocab_size"], cfg["context"], cfg["width"], cfg["heads"], cfg["layers"], cfg["ff_width"])
    train_lm(
        net=net,
        cfg=cfg,
        train_windows=train_w,
        dev_windows=dev_w,
        train_counts=train_counts,
        dev_counts=dev_counts,
        dev_doc_meta=dev_doc_meta,
        tokenizer=tokenizer,
        model_dir=model_dir,
        report=report,
        save_report=save_report,
        resume_from=args.resume,
        max_steps=args.max_steps,
        train_streamer=streamer,
    )
    print("COMPLETE:", report_dir, flush=True)


if __name__ == "__main__":
    main()
