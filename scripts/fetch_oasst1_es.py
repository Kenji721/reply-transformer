#!/usr/bin/env python3
"""Fetch OpenAssistant/oasst1 (pinned revision), extract Spanish conversation trees,
split 80/10/10 by message_tree_id (seed 42), and pre-tokenize train with byte_bpe_8k_v2."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import random
import sys

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reply_transformer.tokenization import BOS, EOS, ByteBPE  # noqa: E402

DATASET = "OpenAssistant/oasst1"
REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
PARQUET_FILES = (
    "data/train-00000-of-00001-b42a775f407cee45.parquet",
    "data/validation-00000-of-00001-134b8fd0c89408b6.parquet",
)


def extract_tree_threads(messages: list[dict]) -> list[str]:
    """Reconstruct root-to-leaf Spanish dialogue threads within one message_tree_id."""
    by_id = {m["message_id"]: m for m in messages}
    children: dict[str | None, list[dict]] = defaultdict(list)
    for m in messages:
        parent = m.get("parent_id")
        if parent not in by_id:
            parent = None
        children[parent].append(m)

    # Sort deterministically by message_id
    for k in children:
        children[k].sort(key=lambda x: x["message_id"])

    threads: list[str] = []

    def dfs(node: dict, path: list[str]) -> None:
        cur = path + [node["text"].strip()]
        kids = children.get(node["message_id"], [])
        if not kids:
            threads.append("\n\n".join(cur))
        else:
            for kid in kids:
                dfs(kid, cur)

    for root in children.get(None, []):
        dfs(root, [])
    return threads


def main() -> None:
    raw_dir = ROOT / "data/raw/oasst1-es"
    shard_dir = ROOT / "data/shards/oasst1-es-v2"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    tok_path = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
    tokenizer = ByteBPE.load(tok_path)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    trees: dict[str, list[dict]] = defaultdict(list)
    total_rows = 0
    es_rows = 0

    for rel in PARQUET_FILES:
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{rel}"
        print(f"Downloading {rel} ...", flush=True)
        resp = requests.get(url, timeout=(15, 120))
        resp.raise_for_status()
        table = pq.read_table(io.BytesIO(resp.content), columns=["message_id", "parent_id", "message_tree_id", "text", "lang", "deleted"])
        for rec in table.to_pylist():
            total_rows += 1
            if rec.get("lang") != "es" or rec.get("deleted"):
                continue
            txt = (rec.get("text") or "").strip()
            if not txt:
                continue
            es_rows += 1
            trees[rec["message_tree_id"]].append(rec)

    tree_ids = sorted(trees.keys())
    rng = random.Random(42)
    rng.shuffle(tree_ids)
    n = len(tree_ids)
    n_train = int(n * 0.80)
    n_dev = int(n * 0.10)
    split_trees = {
        "train": tree_ids[:n_train],
        "dev": tree_ids[n_train : n_train + n_dev],
        "test": tree_ids[n_train + n_dev :],
    }

    split_docs: dict[str, list[dict]] = {}
    for split_name, tids in split_trees.items():
        docs = []
        for tid in tids:
            for idx, thread_text in enumerate(extract_tree_threads(trees[tid])):
                docs.append({"id": f"{tid}#{idx}", "tree_id": tid, "text": thread_text})
        split_docs[split_name] = docs

    # Save dev & test conversations locally for reproducible chat-like evaluation
    dev_path = raw_dir / "dev_conversations.jsonl"
    dev_blob = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in split_docs["dev"]).encode("utf-8")
    dev_path.write_bytes(dev_blob)
    dev_sha = hashlib.sha256(dev_blob).hexdigest()

    test_path = raw_dir / "test_conversations.jsonl"
    test_blob = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in split_docs["test"]).encode("utf-8")
    test_path.write_bytes(test_blob)

    # Pre-tokenize train split into uint16 shard
    train_buf: list[int] = []
    train_bytes = 0
    train_text_tokens = 0
    for d in split_docs["train"]:
        ids = tokenizer.encode(d["text"])
        assert tokenizer.decode(ids) == d["text"], f"Round-trip failed: {d['id']}"
        train_buf.extend([BOS] + ids + [EOS])
        train_bytes += len(d["text"].encode("utf-8"))
        train_text_tokens += len(ids)

    arr = np.asarray(train_buf, dtype=np.uint16)
    shard_file = "train_000.bin"
    raw_shard = arr.tobytes()
    (shard_dir / shard_file).write_bytes(raw_shard)
    shard_sha = hashlib.sha256(raw_shard).hexdigest()

    dev_bytes = sum(len(d["text"].encode("utf-8")) for d in split_docs["dev"])
    dev_tokens = sum(len(tokenizer.encode(d["text"])) for d in split_docs["dev"])

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": DATASET,
        "revision": REVISION,
        "license": "Apache-2.0",
        "language": "es",
        "split_rule": "80/10/10 by message_tree_id, seed 42",
        "tokenizer_path": "configs/tokenizers/byte_bpe_8k_v2.json",
        "tokenizer_sha256": tok_sha,
        "dtype": "uint16",
        "counts": {
            "source_total_rows": total_rows,
            "source_es_nondeleted_messages": es_rows,
            "total_trees": n,
            "train_trees": len(split_trees["train"]),
            "dev_trees": len(split_trees["dev"]),
            "test_trees": len(split_trees["test"]),
            "train_threads": len(split_docs["train"]),
            "dev_threads": len(split_docs["dev"]),
            "test_threads": len(split_docs["test"]),
            "train_utf8_bytes": train_bytes,
            "train_text_tokens": train_text_tokens,
            "train_total_tokens": int(len(arr)),
            "dev_utf8_bytes": dev_bytes,
            "dev_text_tokens": dev_tokens,
        },
        "dev_conversations_sha256": dev_sha,
        "shards": [
            {
                "file": shard_file,
                "tokens": int(len(arr)),
                "bytes": int(len(raw_shard)),
                "sha256": shard_sha,
            }
        ],
    }

    m_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (shard_dir / "manifest.json").write_text(m_text, encoding="utf-8")
    (ROOT / "configs/data/oasst1-es-v2.manifest.json").write_text(m_text, encoding="utf-8")

    print("\n=== OASST1 SPANISH READY ===")
    print(f"Spanish non-deleted messages: {es_rows:,} across {n:,} conversation trees")
    print(f"Train: {len(split_trees['train']):,} trees -> {len(split_docs['train']):,} threads -> {len(arr):,} tokens ({train_bytes/max(1,train_text_tokens):.3f} B/tok)")
    print(f"Dev:   {len(split_trees['dev']):,} trees -> {len(split_docs['dev']):,} threads -> {dev_tokens:,} tokens ({dev_bytes:,} bytes)")
    print(f"Test:  {len(split_trees['test']):,} trees -> {len(split_docs['test']):,} threads (reserved)")
    print(f"Train shard SHA-256: {shard_sha}")
    print(f"Dev JSONL SHA-256:   {dev_sha}")


if __name__ == "__main__":
    main()
