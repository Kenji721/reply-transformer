#!/usr/bin/env python3
"""Stream and pre-tokenize `epfml/FineWeb2-HQ` (spa_Latn) into uint16 shards.

Key design choices:
- Column-pruned HTTP Range reading (`columns=["id", "text"]`) skips the 74%
  `embeddings` column in upstream Parquet files (~4x less bandwidth and zero
  raw Parquet disk staging).
- Deterministic shuffle across all 504 pinned `spa_Latn` Parquet files.
- Enforces strict held-out exclusion against the frozen 800 FineWeb2 web dev
  docs and OASST1 Spanish dev/test conversations via a tracked hash blocklist
  (`configs/data/heldout_exclusions_v1.json`), so it runs identically on this
  Mac or on a fresh RunPod CPU pod.
- Tokenizes with the frozen `configs/tokenizers/byte_bpe_8k_v2.json` tokenizer
  (`BOS=0, EOS=1, native_id + 2`), writes atomic `uint16` shards with SHA-256
  checksums, and supports `--resume` after network interruptions.
"""

from __future__ import annotations

import argparse
from array import array
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_fineweb2_shards import load_fixed_local_split, norm_key  # noqa: E402
from reply_transformer.tokenization import BOS, EOS, ByteBPE  # noqa: E402

DATASET = "epfml/FineWeb2-HQ"
SUBSET = "spa_Latn"
REVISION = "c0c06e94fd3a44ae9e802b2b0fc533817601eb5e"
LICENSE = "ODC-BY-1.0"
TOKENIZER_REL = "configs/tokenizers/byte_bpe_8k_v2.json"
TOKENIZER_SHA256 = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"
EXCLUSIONS_REL = "configs/data/heldout_exclusions_v1.json"


def file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def norm_sha256_hex(text: str) -> str:
    return hashlib.sha256(norm_key(text).encode("utf-8")).hexdigest()


def export_heldout_exclusions(out_path: Path) -> dict:
    """Export frozen public dev/test blocklist (IDs + normalized SHA-256 hashes only)."""
    fixed_jsonl = ROOT / "data/raw/fineweb2-es-local/documents.jsonl"
    fixed_manifest = json.loads((ROOT / "configs/data/fineweb2-es-local.manifest.json").read_text(encoding="utf-8"))
    if file_sha256(fixed_jsonl) != fixed_manifest["documents_sha256"]:
        raise ValueError("FineWeb2 local documents.jsonl SHA-256 mismatch")

    _, dev_docs = load_fixed_local_split(fixed_jsonl)
    if len(dev_docs) != 800:
        raise ValueError(f"Expected 800 FineWeb2 dev docs, got {len(dev_docs)}")

    fw2_dev_ids = sorted({str(row["id"]) for row in dev_docs})
    fw2_dev_hashes = sorted({norm_sha256_hex(row["text"]) for row in dev_docs})

    oasst_hashes: set[str] = set()
    oasst_counts: dict[str, int] = {}
    for split in ("dev", "test"):
        p = ROOT / f"data/raw/oasst1-es/{split}_conversations.jsonl"
        lines = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        oasst_counts[split] = len(lines)
        for rec in lines:
            oasst_hashes.add(norm_sha256_hex(rec["text"]))

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "fineweb2_local_documents_sha256": fixed_manifest["documents_sha256"],
        "counts": {
            "fineweb2_dev_ids": len(fw2_dev_ids),
            "fineweb2_dev_hashes": len(fw2_dev_hashes),
            "oasst1_dev_threads": oasst_counts["dev"],
            "oasst1_test_threads": oasst_counts["test"],
            "oasst1_dev_test_hashes": len(oasst_hashes),
        },
        "fineweb2_dev_ids": fw2_dev_ids,
        "fineweb2_dev_text_sha256": fw2_dev_hashes,
        "oasst1_dev_test_text_sha256": sorted(oasst_hashes),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return payload


def load_exclusions(path: Path) -> tuple[set[str], set[bytes], str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    blocked_ids = set(data["fineweb2_dev_ids"])
    blocked_hashes = {
        bytes.fromhex(h)
        for h in (*data["fineweb2_dev_text_sha256"], *data["oasst1_dev_test_text_sha256"])
    }
    return blocked_ids, blocked_hashes, file_sha256(path)


class HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader with retries for column-pruned Parquet streaming."""

    def __init__(self, session: requests.Session, url: str, size: int, retries: int = 5) -> None:
        self.session = session
        self.url = url
        self.size = size
        self.retries = retries
        self.pos = 0
        self.bytes_read = 0
        self.requests_made = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        end = self.pos + n - 1
        last_err: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=(15, 120),
                )
                resp.raise_for_status()
                data = resp.content
                got = len(data)
                b[:got] = data
                self.pos += got
                self.bytes_read += got
                self.requests_made += 1
                return got
            except Exception as err:  # noqa: BLE001
                last_err = err
                time.sleep(min(15.0, 1.5 * (2**attempt)))
        raise RuntimeError(f"Range read failed at {self.pos}-{end}: {last_err}") from last_err


def list_pinned_parquets(session: requests.Session) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/{SUBSET}"
    resp = session.get(url, timeout=(15, 60))
    resp.raise_for_status()
    items = resp.json()
    parquets = [
        {"path": item["path"], "size": int(item["size"])}
        for item in items
        if item.get("type") == "file" and str(item.get("path", "")).endswith(".parquet")
    ]
    parquets.sort(key=lambda item: item["path"])
    if not parquets:
        raise RuntimeError(f"No Parquet files found at {url}")
    return parquets


def open_remote_parquet(session: requests.Session, rel_path: str) -> tuple[pq.ParquetFile, HTTPRangeFile]:
    resolve_url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{rel_path}"
    head = session.head(resolve_url, allow_redirects=True, timeout=(15, 60))
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    rf = HTTPRangeFile(session, head.url, size)
    pf = pq.ParquetFile(io.BufferedReader(rf, buffer_size=1024 * 1024))
    return pf, rf


def write_uint16_shard_atomic(out_dir: Path, shard_idx: int, tokens: array) -> dict:
    fname = f"train_{shard_idx:04d}.bin"
    dest = out_dir / fname
    arr = np.frombuffer(tokens, dtype=np.uint16)
    raw = arr.tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    with tempfile.NamedTemporaryFile(dir=out_dir, prefix=f".{fname}.", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, dest)
    return {
        "file": fname,
        "tokens": int(len(arr)),
        "bytes": int(len(raw)),
        "sha256": digest,
    }


def save_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def verify_published_manifest(out_dir: Path, manifest: dict) -> int:
    total = 0
    for entry in manifest["shards"]:
        p = out_dir / entry["file"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing shard: {p}")
        if p.stat().st_size != 2 * entry["tokens"]:
            raise ValueError(f"Shard byte size mismatch for {p}")
        if file_sha256(p) != entry["sha256"]:
            raise ValueError(f"Shard SHA-256 mismatch for {p}")
        total += int(entry["tokens"])
    if total != int(manifest["counts"]["train_total_tokens"]):
        raise ValueError(f"Shard sum {total} != manifest count {manifest['counts']['train_total_tokens']}")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-exclusions", action="store_true", help="Rebuild tracked held-out hash blocklist from local data/raw and exit")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/shards/fineweb2-hq-es-bpe8k-3_74b")
    parser.add_argument("--tracked-manifest", type=Path, default=None, help="Optional tracked manifest path to copy manifest.json into on completion")
    parser.add_argument("--target-tokens", type=int, default=3_740_000_000)
    parser.add_argument("--shard-tokens", type=int, default=50_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encode-batch-size", type=int, default=256)
    parser.add_argument("--max-row-groups-per-file", type=int, default=0, help="0 = all row groups per shuffled Parquet file")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted build in --output-dir")
    args = parser.parse_args()

    exclusions_path = ROOT / EXCLUSIONS_REL
    if args.export_exclusions:
        payload = export_heldout_exclusions(exclusions_path)
        print(f"Exported held-out exclusions to {exclusions_path}: {payload['counts']}", flush=True)
        return

    if not exclusions_path.is_file():
        raise FileNotFoundError(f"Missing {exclusions_path}; run with --export-exclusions on the local checkout first")

    tok_path = ROOT / TOKENIZER_REL
    if file_sha256(tok_path) != TOKENIZER_SHA256:
        raise ValueError(f"Tokenizer checksum mismatch at {tok_path}")
    tokenizer = ByteBPE.load(tok_path)
    if tokenizer.tokenizer.get_vocab_size() + 2 > 65535:
        raise ValueError("Tokenizer vocabulary exceeds uint16 capacity")
    blocked_ids, blocked_hashes, exclusions_sha = load_exclusions(exclusions_path)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "build_state.json"
    manifest_path = out_dir / "manifest.json"

    session = requests.Session()
    session.headers.update({"User-Agent": "reply-transformer/fineweb2-hq-builder"})

    if args.resume and state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["revision"] != REVISION or state["seed"] != args.seed or state["tokenizer_sha256"] != TOKENIZER_SHA256:
            raise ValueError("Existing build_state.json does not match requested revision/seed/tokenizer")
        file_order: list[str] = state["file_order"]
        file_idx = int(state["next_file_idx"])
        rg_start = int(state["next_row_group"])
        shards: list[dict] = list(state["shards"])
        counts: dict[str, int] = dict(state["counts"])
        dropped: dict[str, int] = dict(state["dropped"])
        files_used: list[dict] = list(state["files_used"])
        http_bytes_total = int(state["http_bytes_downloaded"])
        print(
            f"[resume] Continuing from file_idx={file_idx}, rg={rg_start} | "
            f"{counts['train_total_tokens']:,}/{args.target_tokens:,} tokens across {len(shards)} shards",
            flush=True,
        )
    else:
        if manifest_path.exists() and not args.resume:
            raise FileExistsError(f"{manifest_path} already exists; pass --resume or pick a fresh --output-dir")
        parquets = list_pinned_parquets(session)
        rng = random.Random(args.seed)
        file_order = [p["path"] for p in parquets]
        rng.shuffle(file_order)
        file_idx = 0
        rg_start = 0
        shards = []
        counts = {
            "train_docs": 0,
            "train_utf8_bytes": 0,
            "train_text_tokens": 0,
            "train_total_tokens": 0,
        }
        dropped = {"empty": 0, "held_out": 0, "duplicate": 0}
        files_used = []
        http_bytes_total = 0

    # In-memory dedup sets (16-byte digests keep RAM low at multi-million doc scale)
    seen_ids: set[str] = set()
    seen_text_16: set[bytes] = set()
    tokens = array("H")
    started = time.perf_counter()
    start_tokens = counts["train_total_tokens"]

    def flush_if_needed(force: bool = False) -> bool:
        nonlocal tokens
        if not tokens:
            return False
        if force or len(tokens) >= args.shard_tokens:
            entry = write_uint16_shard_atomic(out_dir, len(shards), tokens)
            shards.append(entry)
            tokens = array("H")
            return True
        return False

    def persist_state(next_file: int, next_rg: int) -> None:
        save_json_atomic(
            state_path,
            {
                "dataset": DATASET,
                "subset": SUBSET,
                "revision": REVISION,
                "seed": args.seed,
                "tokenizer_sha256": TOKENIZER_SHA256,
                "exclusions_sha256": exclusions_sha,
                "file_order": file_order,
                "next_file_idx": next_file,
                "next_row_group": next_rg,
                "counts": counts,
                "dropped": dropped,
                "files_used": files_used,
                "http_bytes_downloaded": http_bytes_total,
                "shards": shards,
            },
        )

    print(
        f"Building {DATASET}/{SUBSET}@{REVISION[:12]} -> {out_dir} | "
        f"target={args.target_tokens:,} tokens | shard={args.shard_tokens:,} | "
        f"blocked_ids={len(blocked_ids):,} blocked_hashes={len(blocked_hashes):,}",
        flush=True,
    )

    while file_idx < len(file_order) and counts["train_total_tokens"] < args.target_tokens:
        rel_path = file_order[file_idx]
        pf, rf = open_remote_parquet(session, rel_path)
        n_rg = pf.metadata.num_row_groups
        rg_limit = min(n_rg, args.max_row_groups_per_file) if args.max_row_groups_per_file > 0 else n_rg
        file_docs_accepted = 0
        file_tokens_accepted = 0
        rg_idx = rg_start

        while rg_idx < rg_limit and counts["train_total_tokens"] < args.target_tokens:
            table = pf.read_row_group(rg_idx, columns=["id", "text"])
            col_ids = table["id"].to_pylist()
            col_texts = table["text"].to_pylist()

            accepted_texts: list[str] = []
            for uid, body in zip(col_ids, col_texts):
                if not body or not uid or not body.strip():
                    dropped["empty"] += 1
                    continue
                uid_str = str(uid)
                full_hash = hashlib.sha256(norm_key(body).encode("utf-8")).digest()
                if uid_str in blocked_ids or full_hash in blocked_hashes:
                    dropped["held_out"] += 1
                    continue
                short_hash = full_hash[:16]
                if uid_str in seen_ids or short_hash in seen_text_16:
                    dropped["duplicate"] += 1
                    continue
                seen_ids.add(uid_str)
                seen_text_16.add(short_hash)
                accepted_texts.append(body)

            for i in range(0, len(accepted_texts), args.encode_batch_size):
                batch_texts = accepted_texts[i : i + args.encode_batch_size]
                encoded = tokenizer.tokenizer.encode_batch(batch_texts)
                for text, enc in zip(batch_texts, encoded):
                    native = enc.ids
                    if not native:
                        continue
                    tokens.append(BOS)
                    tokens.extend(tok + 2 for tok in native)
                    tokens.append(EOS)
                    doc_tok = len(native) + 2
                    counts["train_docs"] += 1
                    counts["train_utf8_bytes"] += len(text.encode("utf-8"))
                    counts["train_text_tokens"] += len(native)
                    counts["train_total_tokens"] += doc_tok
                    file_docs_accepted += 1
                    file_tokens_accepted += doc_tok
                    if counts["train_total_tokens"] >= args.target_tokens:
                        break
                if counts["train_total_tokens"] >= args.target_tokens:
                    break

            rg_idx += 1

            # Flush & checkpoint strictly at row-group boundaries so --resume is 100% lossless
            if len(tokens) >= args.shard_tokens or counts["train_total_tokens"] >= args.target_tokens:
                if flush_if_needed(force=True):
                    elapsed = max(1e-6, time.perf_counter() - started)
                    tok_s = (counts["train_total_tokens"] - start_tokens) / elapsed
                    print(
                        f"  shard {len(shards):04d} | docs={counts['train_docs']:,} | "
                        f"tokens={counts['train_total_tokens']:,}/{args.target_tokens:,} | "
                        f"{tok_s/1e6:.2f}M tok/s | http={(http_bytes_total + rf.bytes_read)/1e6:.1f} MB | "
                        f"dropped={dropped}",
                        flush=True,
                    )
                next_f = file_idx + 1 if rg_idx >= rg_limit else file_idx
                next_r = 0 if rg_idx >= rg_limit else rg_idx
                persist_state(next_f, next_r)

        http_bytes_total += rf.bytes_read
        files_used.append(
            {
                "file": rel_path,
                "row_groups_read": rg_idx - rg_start,
                "docs_accepted": file_docs_accepted,
                "tokens_accepted": file_tokens_accepted,
                "http_bytes": rf.bytes_read,
            }
        )
        file_idx += 1
        rg_start = 0

        if counts["train_total_tokens"] >= args.target_tokens:
            break

    # Flush any final partial shard
    flush_if_needed(force=True)

    if counts["train_total_tokens"] < args.target_tokens:
        raise RuntimeError(
            f"Exhausted {len(file_order)} files at {counts['train_total_tokens']:,} < {args.target_tokens:,} tokens"
        )

    elapsed = max(1e-6, time.perf_counter() - started)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": DATASET,
        "subset": SUBSET,
        "revision": REVISION,
        "license": LICENSE,
        "language": "es",
        "seed": args.seed,
        "tokenizer_path": TOKENIZER_REL,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "exclusions_path": EXCLUSIONS_REL,
        "exclusions_sha256": exclusions_sha,
        "dtype": "uint16",
        "counts": counts,
        "dropped": dropped,
        "bytes_per_text_token": round(counts["train_utf8_bytes"] / max(1, counts["train_text_tokens"]), 4),
        "http_bytes_downloaded": http_bytes_total,
        "build_seconds": round(elapsed, 2),
        "files_used": files_used,
        "shards": shards,
    }
    verified_total = verify_published_manifest(out_dir, manifest)
    save_json_atomic(manifest_path, manifest)
    if args.tracked_manifest is not None:
        args.tracked_manifest.parent.mkdir(parents=True, exist_ok=True)
        save_json_atomic(args.tracked_manifest, manifest)
    if state_path.exists():
        state_path.unlink()

    print(
        f"DONE & VERIFIED: {verified_total:,} tokens ({counts['train_docs']:,} docs, "
        f"{manifest['bytes_per_text_token']} B/tok) across {len(shards)} shards in {elapsed:.1f}s "
        f"({(verified_total - start_tokens)/elapsed/1e6:.2f}M tok/s) | "
        f"HTTP downloaded={http_bytes_total/1e6:.1f} MB | dropped={dropped}",
        flush=True,
    )


if __name__ == "__main__":
    main()
