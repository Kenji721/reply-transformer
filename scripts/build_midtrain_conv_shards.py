#!/usr/bin/env python3
"""Build public Spanish conversational mid-training uint16 shards (ChatSubs ES, MADLAD es-419, WildChat LatAm).

Strictly zero private data. Enforces film/document/conversation deduplication and excludes
all frozen held-out public dev/test documents (`configs/data/heldout_exclusions_v1.json`)
as well as the newly carved `data/raw/chatsubs-es-v1/dev_dialogues.jsonl` (bucket == 0).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from tempfile import NamedTemporaryFile
import time
import unicodedata
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from reply_transformer.tokenization import BOS, EOS, ByteBPE  # noqa: E402

TOKENIZER_REL = "configs/tokenizers/byte_bpe_8k_v2.json"
TOKENIZER_PATH = ROOT / TOKENIZER_REL
TOKENIZER_SHA256 = "247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f"
EXCLUSIONS_PATH = ROOT / "configs/data/heldout_exclusions_v1.json"

CHATSUBS_RECORD = 8220853
CHATSUBS_URL = "https://zenodo.org/api/records/8220853/files/ChatSubs.tar.gz/content"
MADLAD_REPO = "Ugiat/madlad-400-es_419-sentences"
WILDCHAT_REPO = "david735/wildchat-latam-conversaciones"

HTML_TAG_RE = re.compile(r"<[^>]+>")
STAGE_CUE_RE = re.compile(r"\[[^\]]{1,60}\]")
LEAD_DASH_RE = re.compile(r"^\s*[-–—]+\s*")
CREDIT_OR_URL_RE = re.compile(
    r"(?:"
    r"subt[ií]tulos?\b|"
    r"traducci[oó]n\b|"
    r"sincronizaci[oó]n|"
    r"correcci[oó]n\s+por|"
    r"opensubtitles|"
    r"argenteam|"
    r"subdivx|"
    r"tuSubtitulo|"
    r"https?://|"
    r"\bwww\.|"
    r"\.[a-z]{2,4}/"
    r")",
    re.I,
)


def norm_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def norm_blake12(text: str) -> bytes:
    return hashlib.blake2b(norm_key(text).encode("utf-8"), digest_size=12).digest()


def norm_sha256_hex(text: str) -> str:
    return hashlib.sha256(norm_key(text).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def download_resumable(url: str, dest: Path, expected_bytes: int | None = None) -> Path:
    """Download a file with HTTP Range resume when supported and atomic rename on completion."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, allow_redirects=True, timeout=30)
    total = expected_bytes
    if head.ok and head.headers.get("Content-Length"):
        total = int(head.headers["Content-Length"])
    accept_ranges = head.headers.get("Accept-Ranges", "").lower() == "bytes"

    if dest.is_file() and (total is None or dest.stat().st_size == total):
        print(f"  [cache] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB) already complete", flush=True)
        return dest

    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    if existing > 0 and total is not None and existing == total:
        os.replace(part, dest)
        return dest

    headers: dict[str, str] = {}
    mode = "wb"
    if existing > 0 and accept_ranges:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"  [resume] {dest.name} from {existing / 1e6:.1f} MB / {(total or 0) / 1e6:.1f} MB", flush=True)
    else:
        existing = 0
        print(f"  [download] {dest.name} ({(total or 0) / 1e6:.1f} MB)...", flush=True)

    last_log = time.monotonic()
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as resp:
        if mode == "ab" and resp.status_code != 206:
            existing = 0
            mode = "wb"
        resp.raise_for_status()
        if total is None and resp.headers.get("Content-Length"):
            total = existing + int(resp.headers["Content-Length"])
        downloaded = existing
        with part.open(mode) as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                now = time.monotonic()
                if now - last_log >= 15.0:
                    pct = f" ({100.0 * downloaded / total:.1f}%)" if total else ""
                    print(f"    {dest.name}: {downloaded / 1e6:.1f} MB{pct}", flush=True)
                    last_log = now

    if total is not None and part.stat().st_size != total:
        raise IOError(f"Incomplete download for {dest}: {part.stat().st_size} != {total}")
    os.replace(part, dest)
    print(f"  [downloaded] {dest.name}: {dest.stat().st_size / 1e6:.1f} MB", flush=True)
    return dest


def encode_batch_bpe(tok: ByteBPE, texts: list[str]) -> list[list[int]]:
    """Rust-parallel ByteBPE encoding shifted by +2 matching `ByteBPE.encode` identically."""
    encs = tok.tokenizer.encode_batch(texts)
    return [[i + 2 for i in enc.ids] for enc in encs]


def write_shard_atomic(out_dir: Path, shard_idx: int, arr: np.ndarray) -> dict[str, Any]:
    fname = f"train_{shard_idx:03d}.bin"
    dest = out_dir / fname
    raw = arr.tobytes()
    with NamedTemporaryFile(dir=out_dir, delete=False) as tmp:
        tmp.write(raw)
    os.replace(tmp.name, dest)
    return {
        "file": fname,
        "tokens": int(len(arr)),
        "bytes": int(len(raw)),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


class ShardWriter:
    """Buffered uint16 shard writer ensuring every shard exceeds context=1024."""

    def __init__(self, out_dir: Path, tok: ByteBPE, shard_tokens: int = 50_000_000, context: int = 1024) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tok = tok
        self.shard_tokens = int(shard_tokens)
        self.context = int(context)
        self.shards: list[dict[str, Any]] = []
        self.buf_chunks: list[np.ndarray] = []
        self.buf_len = 0
        self.train_docs = 0
        self.train_utf8_bytes = 0
        self.train_text_tokens = 0
        self.train_total_tokens = 0

    def add_docs(self, texts: list[str]) -> None:
        if not texts:
            return
        ids_batch = encode_batch_bpe(self.tok, texts)
        seq_parts: list[np.ndarray] = []
        for text, ids in zip(texts, ids_batch):
            if not ids:
                continue
            arr = np.empty(len(ids) + 2, dtype=np.uint16)
            arr[0] = BOS
            arr[1:-1] = np.asarray(ids, dtype=np.uint16)
            arr[-1] = EOS
            seq_parts.append(arr)
            self.train_docs += 1
            self.train_utf8_bytes += len(text.encode("utf-8"))
            self.train_text_tokens += len(ids)
            self.train_total_tokens += len(arr)
        if not seq_parts:
            return
        cat = np.concatenate(seq_parts)
        self.buf_chunks.append(cat)
        self.buf_len += len(cat)
        while self.buf_len >= self.shard_tokens:
            merged = np.concatenate(self.buf_chunks)
            head = merged[: self.shard_tokens]
            tail = merged[self.shard_tokens :]
            self.shards.append(write_shard_atomic(self.out_dir, len(self.shards), head))
            self.buf_chunks = [tail] if len(tail) > 0 else []
            self.buf_len = len(tail)

    def finalize(self) -> list[dict[str, Any]]:
        if self.buf_len > 0:
            tail = np.concatenate(self.buf_chunks)
            if len(tail) < max(4096, self.context * 2) and self.shards:
                # Merge tiny tail into previous shard so ShardStreamer always has valid blocks
                last = self.shards.pop()
                prev = np.fromfile(self.out_dir / last["file"], dtype=np.uint16)
                combined = np.concatenate([prev, tail])
                self.shards.append(write_shard_atomic(self.out_dir, len(self.shards), combined))
            else:
                if len(tail) <= self.context:
                    raise ValueError(f"Final shard too short ({len(tail)} tokens) for context={self.context}")
                self.shards.append(write_shard_atomic(self.out_dir, len(self.shards), tail))
            self.buf_chunks = []
            self.buf_len = 0
        return self.shards


def clean_chatsubs_segment(seg: str) -> str | None:
    if "\ufffd" in seg or "\x00" in seg:
        return None
    s = HTML_TAG_RE.sub("", seg).replace("♪", "").replace("♫", "")
    s = STAGE_CUE_RE.sub("", s)
    lines: list[str] = []
    for raw_ln in s.splitlines():
        ln = LEAD_DASH_RE.sub("", raw_ln).strip()
        ln = " ".join(ln.split())
        if not ln:
            continue
        if CREDIT_OR_URL_RE.search(ln):
            continue
        lines.append(ln)
    if len(lines) < 2:
        return None
    out = "\n".join(lines)
    if not (24 <= len(out) <= 8000):
        return None
    alphas = [c for c in out if c.isalpha()]
    if len(alphas) < 12:
        return None
    upper_share = sum(1 for c in alphas if c.isupper()) / len(alphas)
    if upper_share > 0.60:
        return None
    return out


def build_chatsubs(
    tok: ByteBPE,
    blocked_sha256: set[str],
    shard_tokens: int,
    max_tokens: int | None = None,
    force: bool = False,
) -> tuple[dict[str, Any], set[str]]:
    raw_dir = ROOT / "data/raw/chatsubs-es-v1"
    dev_path = raw_dir / "dev_dialogues.jsonl"
    dev_manifest_path = ROOT / "configs/data/chatsubs_es_dev_v1.manifest.json"
    out_dir = ROOT / "data/shards/chatsubs-es-v1"
    manifest_path = out_dir / "manifest.json"

    if not force and manifest_path.is_file() and dev_path.is_file() and dev_manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        dm = json.loads(dev_manifest_path.read_text(encoding="utf-8"))
        if m.get("tokenizer_sha256") == TOKENIZER_SHA256:
            print("[chatsubs] Existing shards & dev split found; skipping.", flush=True)
            return m, set(dm["dev_text_sha256"])

    tar_path = download_resumable(CHATSUBS_URL, raw_dir / "ChatSubs.tar.gz")
    t0 = time.monotonic()

    # Pass 1: Extract strictly isolated held-out dev split from film bucket == 0 (~1% of films)
    print("[chatsubs Pass 1] Streaming tar.gz to carve bucket==0 held-out dev scenes...", flush=True)
    dev_docs: list[dict[str, Any]] = []
    dev_blocked_blake: set[bytes] = set()
    dev_blocked_sha: set[str] = set()
    dev_seen_films: set[bytes] = set()
    bucket0_files = 0
    total_es_files = 0

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            tf.members.clear()
            if not member.isfile():
                continue
            name = member.name
            if "open_subtitles_es/" not in name or not name.endswith(".jsonl"):
                continue
            total_es_files += 1
            stem = Path(name).stem
            bucket = int(hashlib.sha256(stem.encode("utf-8")).hexdigest()[:8], 16) % 100
            if bucket != 0:
                continue
            bucket0_files += 1
            fh = tf.extractfile(member)
            if fh is None:
                continue
            try:
                payload = json.loads(fh.read().decode("utf-8", errors="replace"))
            except Exception:
                continue
            segs = [c for s in payload.get("dialogues", []) if (c := clean_chatsubs_segment(s)) is not None]
            if not segs:
                continue
            first_h = norm_blake12(segs[0])
            is_dup_film = first_h in dev_seen_films
            dev_seen_films.add(first_h)
            for s in segs:
                dev_blocked_blake.add(norm_blake12(s))
                dev_blocked_sha.add(norm_sha256_hex(s))
            if is_dup_film:
                continue
            if len(dev_docs) < 500:
                chosen_for_film = 0
                for idx_s, s in enumerate(segs):
                    if s.count("\n") >= 2 and 80 <= len(s) <= 1200:
                        dev_docs.append(
                            {
                                "id": f"chatsubs_es_{stem}_{idx_s}",
                                "file_id": stem,
                                "turns": s.count("\n") + 1,
                                "text": s,
                            }
                        )
                        chosen_for_film += 1
                        if chosen_for_film >= 2 or len(dev_docs) >= 500:
                            break

    atomic_write_text(dev_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_docs))
    dev_sha_list = sorted({norm_sha256_hex(r["text"]) for r in dev_docs})
    dev_manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": f"Zenodo:{CHATSUBS_RECORD} (open_subtitles_es, bucket == 0)",
        "total_es_files_scanned": total_es_files,
        "bucket0_files": bucket0_files,
        "dev_dialogues_count": len(dev_docs),
        "dev_dialogues_sha256": file_sha256(dev_path),
        "dev_text_sha256": dev_sha_list,
        "dev_blocked_sha256_count": len(dev_blocked_sha),
    }
    atomic_write_text(dev_manifest_path, json.dumps(dev_manifest, indent=2) + "\n")
    print(
        f"[chatsubs Pass 1] {len(dev_docs)} dev scenes from {bucket0_files} bucket-0 files "
        f"(blocked {len(dev_blocked_blake):,} bucket-0 hashes) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    # Pass 2: Stream bucket != 0 films, deduplicate whole films & segments, batch-tokenize into uint16 shards
    print("[chatsubs Pass 2] Streaming tar.gz to tokenize deduplicated Spanish dialogues...", flush=True)
    writer = ShardWriter(out_dir, tok, shard_tokens=shard_tokens, context=1024)
    seen_films: set[bytes] = set(dev_seen_films)
    seen_diags: set[bytes] = set(dev_blocked_blake)
    all_blocked_hex = blocked_sha256 | dev_blocked_sha

    stats = Counter()
    batch_texts: list[str] = []
    batch_chars = 0

    def flush_batch() -> None:
        nonlocal batch_texts, batch_chars
        if not batch_texts:
            return
        writer.add_docs(batch_texts)
        batch_texts = []
        batch_chars = 0

    last_log = time.monotonic()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            tf.members.clear()
            if not member.isfile():
                continue
            name = member.name
            if "open_subtitles_es/" not in name or not name.endswith(".jsonl"):
                continue
            stats["es_files_seen"] += 1
            stem = Path(name).stem
            bucket = int(hashlib.sha256(stem.encode("utf-8")).hexdigest()[:8], 16) % 100
            if bucket == 0:
                stats["skipped_bucket0_files"] += 1
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            try:
                payload = json.loads(fh.read().decode("utf-8", errors="replace"))
            except Exception:
                stats["json_errors"] += 1
                continue
            segs = [c for s in payload.get("dialogues", []) if (c := clean_chatsubs_segment(s)) is not None]
            if not segs:
                stats["empty_files"] += 1
                continue
            first_h = norm_blake12(segs[0])
            if first_h in seen_films:
                stats["dropped_duplicate_films"] += 1
                continue
            seen_films.add(first_h)
            stats["kept_films"] += 1

            for s in segs:
                stats["raw_clean_segments"] += 1
                bh = norm_blake12(s)
                if bh in seen_diags:
                    stats["dropped_duplicate_segments"] += 1
                    continue
                if norm_sha256_hex(s) in all_blocked_hex:
                    stats["dropped_heldout_overlap"] += 1
                    continue
                seen_diags.add(bh)
                batch_texts.append(s)
                batch_chars += len(s)
                if len(batch_texts) >= 4096 or batch_chars >= 1_500_000:
                    flush_batch()
                    now = time.monotonic()
                    if now - last_log >= 20.0:
                        print(
                            f"  [chatsubs] films={stats['kept_films']:,} (dup={stats['dropped_duplicate_films']:,}) "
                            f"docs={writer.train_docs:,} tok={writer.train_total_tokens/1e6:.2f}M ({now - t0:.1f}s)",
                            flush=True,
                        )
                        last_log = now
                if max_tokens is not None and writer.train_total_tokens >= max_tokens:
                    break
            if max_tokens is not None and writer.train_total_tokens >= max_tokens:
                break

    flush_batch()
    shards_meta = writer.finalize()
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": f"Zenodo:{CHATSUBS_RECORD} (ChatSubs open_subtitles_es)",
        "license": "CC BY-NC 4.0 (underlying OpenSubtitles attribution noted)",
        "language": "es",
        "split_rule": "Film-level hash bucket != 0 (99% train, 1% bucket==0 dev_dialogues.jsonl) + film-first-segment dedup + dialogue dedup",
        "tokenizer_path": TOKENIZER_REL,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "dtype": "uint16",
        "counts": {
            **dict(stats),
            "train_docs": writer.train_docs,
            "train_utf8_bytes": writer.train_utf8_bytes,
            "train_text_tokens": writer.train_text_tokens,
            "train_total_tokens": writer.train_total_tokens,
            "dev_dialogues": len(dev_docs),
        },
        "dev_manifest": "configs/data/chatsubs_es_dev_v1.manifest.json",
        "shards": shards_meta,
    }
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    print(
        f"[chatsubs DONE] {writer.train_docs:,} docs | {writer.train_total_tokens:,} tokens | "
        f"{len(shards_meta)} shards in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return manifest, set(dev_sha_list)


def split_long_doc(text: str, max_chars: int = 3800) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in text.splitlines():
        if cur and cur_len + len(ln) + 1 > max_chars:
            chunks.append("\n".join(cur))
            cur = [ln]
            cur_len = len(ln)
        else:
            cur.append(ln)
            cur_len += len(ln) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def build_madlad_es419(
    tok: ByteBPE,
    blocked_sha256: set[str],
    shard_tokens: int,
    force: bool = False,
) -> dict[str, Any]:
    out_dir = ROOT / "data/shards/madlad-es419-v1"
    raw_dir = ROOT / "data/raw/madlad-es419-v1"
    manifest_path = out_dir / "manifest.json"
    if not force and manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("tokenizer_sha256") == TOKENIZER_SHA256:
            print("[madlad] Existing shards found; skipping.", flush=True)
            return m

    t0 = time.monotonic()
    api_resp = requests.get(f"https://huggingface.co/api/datasets/{MADLAD_REPO}/tree/main/data", timeout=30)
    api_resp.raise_for_status()
    train_files = sorted(
        (it for it in api_resp.json() if it["path"].startswith("data/train-") and it["path"].endswith(".parquet")),
        key=lambda it: it["path"],
    )
    assert len(train_files) == 14, f"Expected 14 MADLAD train parquets, got {len(train_files)}"

    writer = ShardWriter(out_dir, tok, shard_tokens=shard_tokens, context=1024)
    seen_docs: set[bytes] = set()
    stats = Counter()
    batch_texts: list[str] = []

    def maybe_ingest(doc_id: str | None, lines: list[str], tld: str | None) -> None:
        if not doc_id or not lines:
            return
        full = "\n".join(lines).strip()
        for piece in split_long_doc(full, max_chars=3800):
            if len(piece) < 80 or "\ufffd" in piece or "\x00" in piece:
                stats["dropped_short_or_bad"] += 1
                continue
            alphas = sum(1 for c in piece if c.isalpha())
            if alphas / len(piece) < 0.55:
                stats["dropped_low_alpha"] += 1
                continue
            bh = norm_blake12(piece)
            if bh in seen_docs:
                stats["dropped_duplicate"] += 1
                continue
            if norm_sha256_hex(piece) in blocked_sha256:
                stats["dropped_heldout_overlap"] += 1
                continue
            seen_docs.add(bh)
            if tld == "mx":
                stats["mx_tld_docs"] += 1
            batch_texts.append(piece)
            if len(batch_texts) >= 2048:
                writer.add_docs(batch_texts)
                batch_texts.clear()

    for idx_f, finfo in enumerate(train_files, 1):
        rel = finfo["path"]
        assert "dev" not in rel
        url = f"https://huggingface.co/datasets/{MADLAD_REPO}/resolve/main/{rel}"
        local_pq = download_resumable(url, raw_dir / Path(rel).name, expected_bytes=finfo.get("size"))
        pf = pq.ParquetFile(local_pq)
        cur_doc: str | None = None
        cur_tld: str | None = None
        cur_lines: list[str] = []
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i, columns=["text", "doc", "tld"])
            for txt, doc_id, tld in zip(tbl["text"].to_pylist(), tbl["doc"].to_pylist(), tbl["tld"].to_pylist()):
                t_clean = (txt or "").strip()
                if not t_clean:
                    continue
                if doc_id != cur_doc:
                    maybe_ingest(cur_doc, cur_lines, cur_tld)
                    cur_doc = doc_id
                    cur_tld = tld
                    cur_lines = [t_clean]
                else:
                    cur_lines.append(t_clean)
        maybe_ingest(cur_doc, cur_lines, cur_tld)
        print(
            f"  [madlad {idx_f}/{len(train_files)}] docs={writer.train_docs:,} tok={writer.train_total_tokens/1e6:.2f}M ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    if batch_texts:
        writer.add_docs(batch_texts)
        batch_texts.clear()
    shards_meta = writer.finalize()
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": f"HuggingFace:{MADLAD_REPO} (train split only)",
        "language": "es-419",
        "split_rule": "Upstream train-00000..00013 parquets only (dev excluded) + doc reconstruction + dedup",
        "tokenizer_path": TOKENIZER_REL,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "dtype": "uint16",
        "counts": {
            **dict(stats),
            "train_docs": writer.train_docs,
            "train_utf8_bytes": writer.train_utf8_bytes,
            "train_text_tokens": writer.train_text_tokens,
            "train_total_tokens": writer.train_total_tokens,
        },
        "shards": shards_meta,
    }
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    print(
        f"[madlad DONE] {writer.train_docs:,} docs (mx={stats['mx_tld_docs']:,}) | {writer.train_total_tokens:,} tokens | "
        f"{len(shards_meta)} shards in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return manifest


def build_wildchat_latam(
    tok: ByteBPE,
    blocked_sha256: set[str],
    shard_tokens: int,
    force: bool = False,
) -> dict[str, Any]:
    out_dir = ROOT / "data/shards/wildchat-latam-es-v1"
    raw_dir = ROOT / "data/raw/wildchat-latam-es-v1"
    manifest_path = out_dir / "manifest.json"
    if not force and manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("tokenizer_sha256") == TOKENIZER_SHA256:
            print("[wildchat] Existing shards found; skipping.", flush=True)
            return m

    t0 = time.monotonic()
    url = f"https://huggingface.co/datasets/{WILDCHAT_REPO}/resolve/main/data/train-00000-of-00001.parquet"
    local_pq = download_resumable(url, raw_dir / "train-00000-of-00001.parquet")
    tbl = pq.read_table(local_pq, columns=["conversation_hash", "country", "language", "conversation"])

    writer = ShardWriter(out_dir, tok, shard_tokens=shard_tokens, context=1024)
    seen_hashes: set[str] = set()
    seen_blakes: set[bytes] = set()
    country_counts: Counter[str] = Counter()
    stats = Counter()
    batch_texts: list[str] = []

    for chash, country, lang, conv in zip(
        tbl["conversation_hash"].to_pylist(),
        tbl["country"].to_pylist(),
        tbl["language"].to_pylist(),
        tbl["conversation"].to_pylist(),
    ):
        stats["rows_seen"] += 1
        if lang != "Spanish":
            stats["dropped_non_spanish"] += 1
            continue
        if not conv or any(t.get("toxic") or t.get("redacted") for t in conv):
            stats["dropped_toxic_or_redacted"] += 1
            continue
        turns = [(t.get("content") or "").strip() for t in conv]
        turns = [t for t in turns if t]
        if len(turns) < 2:
            stats["dropped_single_turn"] += 1
            continue
        text = "\n\n".join(turns)
        if "\ufffd" in text or "\x00" in text:
            stats["dropped_bad_chars"] += 1
            continue
        bh = norm_blake12(text)
        if (chash and chash in seen_hashes) or bh in seen_blakes:
            stats["dropped_duplicate"] += 1
            continue
        if norm_sha256_hex(text) in blocked_sha256:
            stats["dropped_heldout_overlap"] += 1
            continue
        if chash:
            seen_hashes.add(chash)
        seen_blakes.add(bh)
        country_counts[country or "unknown"] += 1
        batch_texts.append(text)
        if len(batch_texts) >= 1024:
            writer.add_docs(batch_texts)
            batch_texts.clear()

    if batch_texts:
        writer.add_docs(batch_texts)
        batch_texts.clear()
    shards_meta = writer.finalize()
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": f"HuggingFace:{WILDCHAT_REPO}",
        "language": "Spanish (LatAm)",
        "split_rule": "Non-toxic, non-redacted multi-turn Spanish dialogues joined with \\n\\n",
        "tokenizer_path": TOKENIZER_REL,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "dtype": "uint16",
        "counts": {
            **dict(stats),
            "mexico_docs": country_counts.get("Mexico", 0),
            "top_countries": dict(country_counts.most_common(12)),
            "train_docs": writer.train_docs,
            "train_utf8_bytes": writer.train_utf8_bytes,
            "train_text_tokens": writer.train_text_tokens,
            "train_total_tokens": writer.train_total_tokens,
        },
        "shards": shards_meta,
    }
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    print(
        f"[wildchat DONE] {writer.train_docs:,} docs (Mexico={country_counts.get('Mexico', 0):,}) | "
        f"{writer.train_total_tokens:,} tokens in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sources",
        nargs="+",
        choices=("chatsubs", "madlad", "wildchat"),
        default=["chatsubs", "madlad", "wildchat"],
    )
    p.add_argument("--shard-tokens", type=int, default=50_000_000)
    p.add_argument("--chatsubs-max-tokens", type=int, default=None)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    assert file_sha256(TOKENIZER_PATH) == TOKENIZER_SHA256, "Tokenizer SHA mismatch"
    tok = ByteBPE.load(TOKENIZER_PATH)

    # Verify batch encoder matches single-doc ByteBPE.encode identically
    probes = ["Hola, qué onda? Todo bien!", "No sé bro, ahorita te aviso 😂", "En Monterrey hace calor."]
    assert encode_batch_bpe(tok, probes) == [tok.encode(p) for p in probes]

    excl = json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8"))
    blocked_sha256: set[str] = set(excl["fineweb2_dev_text_sha256"]) | set(excl["oasst1_dev_test_text_sha256"])
    dev_manifest = ROOT / "configs/data/chatsubs_es_dev_v1.manifest.json"
    if dev_manifest.is_file() and "chatsubs" not in args.sources:
        blocked_sha256 |= set(json.loads(dev_manifest.read_text(encoding="utf-8"))["dev_text_sha256"])

    summary: dict[str, Any] = {}
    if "chatsubs" in args.sources:
        cm, cdev_hashes = build_chatsubs(
            tok,
            blocked_sha256,
            shard_tokens=args.shard_tokens,
            max_tokens=args.chatsubs_max_tokens,
            force=args.force,
        )
        blocked_sha256 |= cdev_hashes
        summary["chatsubs_es_v1"] = cm["counts"]
    if "madlad" in args.sources:
        mm = build_madlad_es419(tok, blocked_sha256, shard_tokens=args.shard_tokens, force=args.force)
        summary["madlad_es419_v1"] = mm["counts"]
    if "wildchat" in args.sources:
        wm = build_wildchat_latam(tok, blocked_sha256, shard_tokens=args.shard_tokens, force=args.force)
        summary["wildchat_latam_es_v1"] = wm["counts"]

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
