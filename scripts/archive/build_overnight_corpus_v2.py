#!/usr/bin/env python3
"""Build expanded byte_bpe_8k_v2 pretraining shards from 4 public Spanish sources:
  1. FineWeb2 Spanish (all 98,200 deduplicated docs already on disk in fineweb2-es-250m-v1)
  2. OpenAssistant/oasst1 Spanish (existing 3.81M-token shard, untouched)
  3. OpenAssistant/oasst2 Spanish (Apache-2.0, strictly excluding all oasst1 tree IDs & dev/test text)
  4. wikimedia/wikipedia 20231101.es (CC-BY-SA-3.0, first N parquet shards, deduplicated against FineWeb2 dev)

Writes uint16 memory-mappable shards under data/shards/ and tracked SHA-256 manifests under configs/data/.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_fineweb2_shards import load_fixed_local_split, norm_key, write_shard  # noqa: E402
from fetch_oasst1_es import extract_tree_threads  # noqa: E402
from reply_transformer.tokenization import BOS, EOS, ByteBPE  # noqa: E402

OASST2_DATASET = "OpenAssistant/oasst2"
OASST2_REVISION = "179dd21fc55159c8789d4288687026853c48528e"
OASST2_FILES = (
    "data/train-00000-of-00001-88ba0162028a73fc.parquet",
    "data/validation-00000-of-00001-1deeef95c3248fe0.parquet",
)

WIKI_DATASET = "wikimedia/wikipedia"
WIKI_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WIKI_FILES = (
    "20231101.es/train-00000-of-00013.parquet",
    "20231101.es/train-00001-of-00013.parquet",
)


def flush_shards(out_dir: Path, docs_iter, tokenizer: ByteBPE, shard_tokens: int = 10_000_000) -> tuple[dict, list[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    buffer: list[int] = []
    shards_meta: list[dict] = []
    n_docs = 0
    total_bytes = 0
    text_tokens = 0
    total_tokens = 0

    for text in docs_iter:
        if not text:
            continue
        ids = tokenizer.encode(text)
        if not ids:
            continue
        n_docs += 1
        total_bytes += len(text.encode("utf-8"))
        text_tokens += len(ids)
        buffer.append(BOS)
        buffer.extend(ids)
        buffer.append(EOS)
        total_tokens += len(ids) + 2
        if len(buffer) >= shard_tokens:
            shards_meta.append(write_shard(out_dir, len(shards_meta), buffer))
            buffer.clear()

    if buffer:
        shards_meta.append(write_shard(out_dir, len(shards_meta), buffer))
        buffer.clear()

    counts = {
        "train_docs": n_docs,
        "train_utf8_bytes": total_bytes,
        "train_text_tokens": text_tokens,
        "train_total_tokens": total_tokens,
    }
    return counts, shards_meta


def build_fineweb2_bpe8k(tokenizer: ByteBPE, tok_sha: str) -> dict:
    src_gz = ROOT / "data/shards/fineweb2-es-250m-v1/train_docs.jsonl.gz"
    out_dir = ROOT / "data/shards/fineweb2-es-bpe8k-v2"
    cfg_manifest = ROOT / "configs/data/fineweb2-es-bpe8k-v2.manifest.json"
    if (out_dir / "manifest.json").exists() and cfg_manifest.exists():
        print("[fineweb2-es-bpe8k-v2] Already built, skipping.", flush=True)
        return json.loads(cfg_manifest.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print(f"[fineweb2-es-bpe8k-v2] Re-tokenizing {src_gz} with byte_bpe_8k_v2 ...", flush=True)

    def doc_gen():
        with gzip.open(src_gz, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)["text"]

    counts, shards_meta = flush_shards(out_dir, doc_gen(), tokenizer)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": "HuggingFaceFW/fineweb-2",
        "source_docs_gz": "data/shards/fineweb2-es-250m-v1/train_docs.jsonl.gz",
        "license": "ODC-BY-1.0",
        "language": "es",
        "tokenizer_path": "configs/tokenizers/byte_bpe_8k_v2.json",
        "tokenizer_sha256": tok_sha,
        "dtype": "uint16",
        "counts": counts,
        "bytes_per_text_token": round(counts["train_utf8_bytes"] / max(1, counts["train_text_tokens"]), 4),
        "shards": shards_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cfg_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[fineweb2-es-bpe8k-v2] Done in {time.perf_counter()-t0:.1f}s: "
        f"{counts['train_docs']:,} docs | {counts['train_utf8_bytes']/1e6:.1f} MB UTF-8 | "
        f"{counts['train_total_tokens']:,} tokens ({len(shards_meta)} shards)",
        flush=True,
    )
    return manifest


def build_oasst2_es(tokenizer: ByteBPE, tok_sha: str) -> dict:
    out_dir = ROOT / "data/shards/oasst2-es-v2"
    cfg_manifest = ROOT / "configs/data/oasst2-es-v2.manifest.json"
    if (out_dir / "manifest.json").exists() and cfg_manifest.exists():
        print("[oasst2-es-v2] Already built, skipping.", flush=True)
        return json.loads(cfg_manifest.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    # Collect oasst1 dev/test tree IDs and normalized text to prevent ANY leakage
    oasst1_exclude_trees: set[str] = set()
    oasst1_exclude_keys: set[str] = set()
    for split_file in ("dev_conversations.jsonl", "test_conversations.jsonl"):
        p = ROOT / "data/raw/oasst1-es" / split_file
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    oasst1_exclude_trees.add(rec["tree_id"])
                    oasst1_exclude_keys.add(norm_key(rec["text"]))

    trees: dict[str, list[dict]] = defaultdict(list)
    es_rows = 0
    for rel in OASST2_FILES:
        url = f"https://huggingface.co/datasets/{OASST2_DATASET}/resolve/main/{rel}"
        print(f"[oasst2-es-v2] Downloading {rel} ...", flush=True)
        resp = requests.get(url, timeout=(15, 120))
        resp.raise_for_status()
        table = pq.read_table(
            io.BytesIO(resp.content),
            columns=["message_id", "parent_id", "message_tree_id", "text", "lang", "deleted"],
        )
        for rec in table.to_pylist():
            if rec.get("lang") != "es" or rec.get("deleted"):
                continue
            txt = (rec.get("text") or "").strip()
            if not txt:
                continue
            es_rows += 1
            trees[rec["message_tree_id"]].append(rec)

    seen_keys: set[str] = set(oasst1_exclude_keys)
    dropped_overlap = 0
    threads: list[str] = []
    for tid in sorted(trees.keys()):
        if tid in oasst1_exclude_trees:
            dropped_overlap += 1
            continue
        for thread_text in extract_tree_threads(trees[tid]):
            k = norm_key(thread_text)
            if not k or k in seen_keys:
                dropped_overlap += 1
                continue
            seen_keys.add(k)
            threads.append(thread_text)

    counts, shards_meta = flush_shards(out_dir, threads, tokenizer)
    counts["source_es_nondeleted_messages"] = es_rows
    counts["total_trees"] = len(trees)
    counts["dropped_oasst1_or_dup"] = dropped_overlap

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": OASST2_DATASET,
        "license": "Apache-2.0",
        "language": "es",
        "leakage_guard": "Excluded all oasst1 dev/test tree_ids and exact normalized thread duplicates",
        "tokenizer_path": "configs/tokenizers/byte_bpe_8k_v2.json",
        "tokenizer_sha256": tok_sha,
        "dtype": "uint16",
        "counts": counts,
        "bytes_per_text_token": round(counts["train_utf8_bytes"] / max(1, counts["train_text_tokens"]), 4),
        "shards": shards_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cfg_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[oasst2-es-v2] Done in {time.perf_counter()-t0:.1f}s: "
        f"{counts['train_docs']:,} threads | {counts['train_utf8_bytes']/1e6:.1f} MB UTF-8 | "
        f"{counts['train_total_tokens']:,} tokens ({len(shards_meta)} shards, dropped {dropped_overlap} overlaps)",
        flush=True,
    )
    return manifest


def build_wiki_es(tokenizer: ByteBPE, tok_sha: str, max_shards: int = 2) -> dict:
    out_dir = ROOT / "data/shards/wiki-es-v2"
    cfg_manifest = ROOT / "configs/data/wiki-es-v2.manifest.json"
    if (out_dir / "manifest.json").exists() and cfg_manifest.exists():
        print("[wiki-es-v2] Already built, skipping.", flush=True)
        return json.loads(cfg_manifest.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    _, dev_docs = load_fixed_local_split(ROOT / "data/raw/fineweb2-es-local/documents.jsonl")
    dev_keys = {norm_key(d["text"]) for d in dev_docs}

    def wiki_gen():
        for rel in WIKI_FILES[:max_shards]:
            url = f"https://huggingface.co/datasets/{WIKI_DATASET}/resolve/main/{rel}"
            print(f"[wiki-es-v2] Downloading {rel} ...", flush=True)
            resp = requests.get(url, timeout=(15, 180))
            resp.raise_for_status()
            table = pq.read_table(io.BytesIO(resp.content), columns=["title", "text"])
            titles = table["title"].to_pylist()
            texts = table["text"].to_pylist()
            for title, body in zip(titles, texts):
                body = (body or "").strip()
                if len(body) < 200:
                    continue
                if norm_key(body) in dev_keys:
                    continue
                yield f"{title}\n\n{body}" if title else body

    counts, shards_meta = flush_shards(out_dir, wiki_gen(), tokenizer)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": WIKI_DATASET,
        "subset": "20231101.es",
        "files_used": list(WIKI_FILES[:max_shards]),
        "license": "CC-BY-SA-3.0",
        "language": "es",
        "tokenizer_path": "configs/tokenizers/byte_bpe_8k_v2.json",
        "tokenizer_sha256": tok_sha,
        "dtype": "uint16",
        "counts": counts,
        "bytes_per_text_token": round(counts["train_utf8_bytes"] / max(1, counts["train_text_tokens"]), 4),
        "shards": shards_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cfg_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[wiki-es-v2] Done in {time.perf_counter()-t0:.1f}s: "
        f"{counts['train_docs']:,} articles | {counts['train_utf8_bytes']/1e6:.1f} MB UTF-8 | "
        f"{counts['train_total_tokens']:,} tokens ({len(shards_meta)} shards)",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wiki-shards", type=int, default=2, help="Number of Spanish Wikipedia parquet shards (1-2)")
    args = parser.parse_args()

    tok_path = ROOT / "configs/tokenizers/byte_bpe_8k_v2.json"
    tokenizer = ByteBPE.load(tok_path)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    fw = build_fineweb2_bpe8k(tokenizer, tok_sha)
    oasst1 = json.loads((ROOT / "configs/data/oasst1-es-v2.manifest.json").read_text(encoding="utf-8"))
    oasst2 = build_oasst2_es(tokenizer, tok_sha)
    wiki = build_wiki_es(tokenizer, tok_sha, max_shards=args.wiki_shards)

    total_toks = (
        fw["counts"]["train_total_tokens"]
        + oasst1["counts"]["train_total_tokens"]
        + oasst2["counts"]["train_total_tokens"]
        + wiki["counts"]["train_total_tokens"]
    )
    total_mb = (
        fw["counts"]["train_utf8_bytes"]
        + oasst1["counts"]["train_utf8_bytes"]
        + oasst2["counts"]["train_utf8_bytes"]
        + wiki["counts"]["train_utf8_bytes"]
    ) / 1e6
    print(f"\n=== TOTAL byte_bpe_8k_v2 CORPUS: {total_toks:,} tokens | {total_mb:.1f} MB raw UTF-8 ===", flush=True)


if __name__ == "__main__":
    main()
