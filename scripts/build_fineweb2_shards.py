#!/usr/bin/env python3
"""Fetch FineWeb2 Spanish row groups and pre-tokenize into on-disk uint16 shards.

Keeps the 800 development documents from `data/raw/fineweb2-es-local/documents.jsonl`
strictly fixed, removes any exact/normalized duplicates of dev documents (and
within-train duplicates) from training, tokenizes with the frozen
`whole_word_bytes_v1.json` tokenizer, and writes memory-mappable `uint16` shards
with SHA-256 checksums and a reproducible manifest.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import unicodedata

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_fineweb2_es_local import DATASET, REVISION, SHARDS, HTTPRangeFile  # noqa: E402
from reply_transformer.tokenization import BOS, EOS, Hybrid  # noqa: E402


def norm_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def load_fixed_local_split(local_jsonl: Path, seed: int = 42, train_fraction: float = 0.9) -> tuple[list[dict], list[dict]]:
    """Reproduce the exact 7,200 train / 800 dev split from the local 8,000-doc sample."""
    docs = [json.loads(line) for line in local_jsonl.read_bytes().splitlines()]
    rng = random.Random(seed)
    rng.shuffle(docs)
    selected = []
    seen = set()
    for doc in docs:
        key = norm_key(doc["text"])
        if key and key not in seen:
            selected.append(doc)
            seen.add(key)
    n_train = int(len(selected) * train_fraction)
    return selected[:n_train], selected[n_train:]


def write_shard(out_dir: Path, shard_idx: int, tokens: list[int]) -> dict:
    arr = np.asarray(tokens, dtype=np.uint16)
    fname = f"train_{shard_idx:03d}.bin"
    path = out_dir / fname
    raw = arr.tobytes()
    path.write_bytes(raw)
    return {
        "file": fname,
        "tokens": int(len(arr)),
        "bytes": int(len(raw)),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-tokens", type=int, default=260_000_000, help="Target minimum training tokens on disk")
    parser.add_argument("--shard-tokens", type=int, default=10_000_000, help="Approximate tokens per .bin shard")
    parser.add_argument("--max-row-groups-per-shard", type=int, default=40, help="Safety cap on row groups per HF shard")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/shards/fineweb2-es-250m-v1")
    parser.add_argument("--config-manifest", type=Path, default=ROOT / "configs/data/fineweb2-es-250m-v1.manifest.json")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "configs/tokenizers/whole_word_bytes_v1.json")
    parser.add_argument("--local-sample", type=Path, default=ROOT / "data/raw/fineweb2-es-local/documents.jsonl")
    parser.add_argument("--save-docs-gz", action="store_true", default=True, help="Save deduplicated train docs as .jsonl.gz for Step 5")
    parser.add_argument("--no-save-docs-gz", dest="save_docs_gz", action="store_false")
    args = parser.parse_args()

    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.config_manifest.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = Hybrid.load(args.tokenizer)
    tok_sha = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()

    # 1. Load fixed 7,200 train + 800 dev docs from local sample
    local_train_docs, dev_docs = load_fixed_local_split(args.local_sample)
    dev_ids = {d["id"] for d in dev_docs}
    dev_keys = {norm_key(d["text"]) for d in dev_docs}
    assert len(dev_docs) == 800, f"Expected 800 fixed dev docs, got {len(dev_docs)}"
    print(f"Loaded fixed local split: {len(local_train_docs):,} train docs, {len(dev_docs):,} dev docs.", flush=True)

    # Save dev_ids.json for provenance verification
    (args.out_dir / "dev_ids.json").write_text(
        json.dumps([d["id"] for d in dev_docs], indent=2), encoding="utf-8"
    )

    seen_train_ids: set[str] = set()
    seen_train_keys: set[str] = set()
    counts = {
        "fetched_docs": 0,
        "dropped_empty": 0,
        "dropped_dev_overlap": 0,
        "dropped_train_duplicate": 0,
        "train_docs": 0,
        "train_utf8_bytes": 0,
        "train_text_tokens": 0,
        "train_eos_tokens": 0,
        "train_bos_tokens": 0,
        "train_total_tokens": 0,
        "dev_docs_fixed": len(dev_docs),
    }

    buffer: list[int] = []
    shards_meta: list[dict] = []
    docs_gz_path = args.out_dir / "train_docs.jsonl.gz"
    gz_file = gzip.open(docs_gz_path, "wt", encoding="utf-8") if args.save_docs_gz else None

    def ingest_doc(doc: dict) -> None:
        counts["fetched_docs"] += 1
        text = doc.get("text") or ""
        doc_id = doc["id"]
        key = norm_key(text)
        if not key:
            counts["dropped_empty"] += 1
            return
        if doc_id in dev_ids or key in dev_keys:
            counts["dropped_dev_overlap"] += 1
            return
        if doc_id in seen_train_ids or key in seen_train_keys:
            counts["dropped_train_duplicate"] += 1
            return

        seen_train_ids.add(doc_id)
        seen_train_keys.add(key)

        ids = tokenizer.encode(text)
        seq = [BOS] + ids + [EOS]
        buffer.extend(seq)

        counts["train_docs"] += 1
        counts["train_utf8_bytes"] += len(text.encode("utf-8"))
        counts["train_text_tokens"] += len(ids)
        counts["train_bos_tokens"] += 1
        counts["train_eos_tokens"] += 1
        counts["train_total_tokens"] += len(seq)

        if gz_file is not None:
            gz_file.write(json.dumps({"id": doc_id, "text": text}, ensure_ascii=False) + "\n")

        if len(buffer) >= args.shard_tokens:
            meta = write_shard(args.out_dir, len(shards_meta), buffer)
            shards_meta.append(meta)
            buffer.clear()
            elapsed = time.perf_counter() - started
            print(
                f"  wrote {meta['file']} ({meta['tokens']:,} tok) | total={counts['train_total_tokens']:,} tok "
                f"| docs={counts['train_docs']:,} | dev_ov={counts['dropped_dev_overlap']} "
                f"| dup={counts['dropped_train_duplicate']} | {elapsed:.1f}s",
                flush=True,
            )

    try:
        # Ingest the 7,200 existing local train docs first (row groups 0 and 1 across the 4 shards)
        for doc in local_train_docs:
            ingest_doc(doc)

        # Open all 4 pinned Parquet shards and stream row groups round-robin starting at group 2
        row_groups_read: dict[str, list[int]] = {s: [0, 1] for s in SHARDS}
        remotes = []
        parquets = []
        for shard in SHARDS:
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{shard}"
            remote = HTTPRangeFile(url)
            pf = pq.ParquetFile(remote, pre_buffer=False)
            remotes.append(remote)
            parquets.append(pf)
            print(f"Opened {shard}: rows={pf.metadata.num_rows:,}, row_groups={pf.num_row_groups:,}", flush=True)

        try:
            rg_idx = 2
            while counts["train_total_tokens"] < args.target_tokens and rg_idx < args.max_row_groups_per_shard:
                any_read = False
                for shard, pf in zip(SHARDS, parquets):
                    if counts["train_total_tokens"] >= args.target_tokens:
                        break
                    if rg_idx >= pf.num_row_groups:
                        continue
                    any_read = True
                    table = pf.read_row_group(rg_idx, columns=["text", "id"], use_threads=False)
                    row_groups_read[shard].append(rg_idx)
                    for rec in table.to_pylist():
                        ingest_doc(rec)
                if not any_read:
                    break
                rg_idx += 1
                if rg_idx % 5 == 0:
                    print(
                        f"Progress rg={rg_idx}: train_total_tokens={counts['train_total_tokens']:,} "
                        f"({100.0 * counts['train_total_tokens'] / args.target_tokens:.1f}%)",
                        flush=True,
                    )
        finally:
            total_http_bytes = sum(r.bytes_downloaded for r in remotes)
            total_http_ranges = sum(r.range_requests for r in remotes)
            for r in remotes:
                r.close()

        if buffer:
            meta = write_shard(args.out_dir, len(shards_meta), buffer)
            shards_meta.append(meta)
            buffer.clear()
            print(f"  wrote final {meta['file']} ({meta['tokens']:,} tok)", flush=True)
    finally:
        if gz_file is not None:
            gz_file.close()

    # Compute combined SHA-256 over ordered shard checksums
    combined = hashlib.sha256()
    for s in shards_meta:
        combined.update(f"{s['file']}:{s['tokens']}:{s['sha256']}\n".encode("utf-8"))

    docs_gz_sha = None
    docs_gz_bytes = None
    if args.save_docs_gz and docs_gz_path.exists():
        h = hashlib.sha256()
        with docs_gz_path.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        docs_gz_sha = h.hexdigest()
        docs_gz_bytes = docs_gz_path.stat().st_size

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": DATASET,
        "revision": REVISION,
        "partition": "spa_Latn/train",
        "tokenizer_path": str(args.tokenizer.relative_to(ROOT)),
        "tokenizer_sha256": tok_sha,
        "dtype": "uint16",
        "special_ids": {"bos": BOS, "eos": EOS},
        "row_groups_read": row_groups_read,
        "http_bytes_downloaded": total_http_bytes,
        "http_range_requests": total_http_ranges,
        "counts": counts,
        "bytes_per_text_token": round(counts["train_utf8_bytes"] / max(1, counts["train_text_tokens"]), 4),
        "shards_count": len(shards_meta),
        "combined_shards_sha256": combined.hexdigest(),
        "train_docs_gz": {
            "file": docs_gz_path.name,
            "bytes": docs_gz_bytes,
            "sha256": docs_gz_sha,
        } if docs_gz_sha else None,
        "shards": shards_meta,
        "attribution": "Hugging Face FineWeb2, ODC-BY 1.0",
    }

    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (args.out_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
    args.config_manifest.write_text(manifest_text, encoding="utf-8")

    elapsed = time.perf_counter() - started
    print("\n=== SHARD BUILD COMPLETE ===", flush=True)
    print(f"Elapsed:            {elapsed:.1f} s", flush=True)
    print(f"Train docs:         {counts['train_docs']:,} (dev overlap dropped: {counts['dropped_dev_overlap']:,}, train dups dropped: {counts['dropped_train_duplicate']:,})", flush=True)
    print(f"Train text tokens:  {counts['train_text_tokens']:,}", flush=True)
    print(f"Train total tokens: {counts['train_total_tokens']:,} across {len(shards_meta)} shards", flush=True)
    print(f"Bytes/text token:   {manifest['bytes_per_text_token']}", flush=True)
    print(f"HTTP downloaded:    {total_http_bytes / (1024 * 1024):.1f} MB ({total_http_ranges:,} range requests)", flush=True)
    print(f"Combined SHA-256:   {manifest['combined_shards_sha256']}", flush=True)
    print(f"Manifest saved:     {args.out_dir / 'manifest.json'}", flush=True)
    print(f"Tracked manifest:   {args.config_manifest}", flush=True)


if __name__ == "__main__":
    main()
