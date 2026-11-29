"""Reconstruct or verify the local FineWeb2 Spanish sample via pinned Parquet ranges.

Default is verification only. --output writes the reconstructed JSONL to a new
file, refusing to overwrite existing files. No full Parquet download is needed.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
DATASET = "HuggingFaceFW/fineweb-2"
REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
SHARDS = (
    "data/spa_Latn/train/000_00028.parquet",
    "data/spa_Latn/train/000_00006.parquet",
    "data/spa_Latn/train/002_00004.parquet",
    "data/spa_Latn/train/001_00029.parquet",
)
ROW_GROUPS = (0, 1)
SAMPLE = ROOT / "data/raw/fineweb2-es-local"
EXPECTED_COUNT = 8_000
EXPECTED_SHA256 = "eadef648308a55bf8d971a92214e1296f14bf7cf325d615608afb76cd5b40b60"
TIMEOUT = (15, 120)


class HTTPRangeFile(io.RawIOBase):
    """Seekable, read-only HTTP file with exact byte-range validation."""

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.session = requests.Session()
        self.position = 0
        with self.session.head(url, allow_redirects=True, timeout=TIMEOUT) as response:
            response.raise_for_status()
            self.size = int(response.headers["Content-Length"])
        self.bytes_downloaded = 0
        self.range_requests = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        elif whence != io.SEEK_SET:
            raise ValueError(f"Invalid whence: {whence}")
        if offset < 0:
            raise ValueError("Cannot seek before the file start")
        self.position = offset
        return self.position

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        size = available if size is None or size < 0 else min(size, available)
        if not size:
            return b""
        start, end = self.position, self.position + size - 1
        expected_range = f"bytes {start}-{end}/{self.size}"
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        with self.session.get(self.url, headers=headers, timeout=TIMEOUT, stream=True) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                raise RuntimeError(f"Invalid range response: {response.status_code}, {response.headers.get('Content-Range')!r}; expected {expected_range}")
            content = response.content
        if len(content) != size:
            raise RuntimeError(f"Short read: expected {size} bytes, got {len(content)}")
        self.position += size
        self.bytes_downloaded += size
        self.range_requests += 1
        return content

    def readinto(self, buffer):
        content = self.read(len(buffer))
        buffer[:len(content)] = content
        return len(content)

    def close(self):
        if not self.closed:
            self.session.close()
        super().close()


def source_records():
    for shard in SHARDS:
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{shard}"
        with HTTPRangeFile(url) as remote:
            parquet = pq.ParquetFile(remote, pre_buffer=False)
            print(f"Shard: {shard}; rows={parquet.metadata.num_rows:,}; row_groups={parquet.num_row_groups:,}", flush=True)
            for index in ROW_GROUPS:
                expected_rows = parquet.metadata.row_group(index).num_rows
                group = parquet.read_row_group(index, columns=["text", "id"], use_threads=False)
                if len(group) != expected_rows:
                    raise RuntimeError(f"{shard} group {index}: metadata and decoded row count differ")
                print(f"  group={index}: rows={len(group):,}", flush=True)
                yield from group.to_pylist()
            print(f"  HTTP ranges={remote.range_requests:,}; bytes transferred={remote.bytes_downloaded:,}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=SAMPLE, help="Directory containing documents.jsonl and manifest.json")
    parser.add_argument("--output", type=Path, help="Optional new file for reconstructed JSONL (never overwrites)")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    manifest_path = args.sample / "manifest.json"
    path = args.sample / "documents.jsonl"
    has_local = path.is_file()
    if not has_local and not args.output:
        parser.error(f"Missing local sample: {path}; use --output to reconstruct it")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["dataset"] != DATASET or manifest["revision"] != REVISION
                or tuple(manifest["sampling"]["shards_sorted_and_selected_from_existing_manifest"]) != SHARDS
                or tuple(manifest["sampling"]["row_groups_per_shard"]) != ROW_GROUPS
                or manifest["documents"] != EXPECTED_COUNT
                or manifest["unique_ids"] != EXPECTED_COUNT
                or manifest["text_nonempty"] != EXPECTED_COUNT
                or manifest["documents_sha256"] != EXPECTED_SHA256):
            raise ValueError("Local manifest does not match the pinned retrieval configuration")
    elif has_local:
        parser.error(f"Missing local sample manifest: {manifest_path}")
    local_digest, source_digest = hashlib.sha256(), hashlib.sha256()
    reconstructed = []
    ids = set()
    count, nonempty, mismatches = 0, 0, 0
    with (path.open("rb") if has_local else nullcontext(None)) as local:
        for source in source_records():
            count += 1
            serialized = (json.dumps(source, ensure_ascii=False) + "\n").encode("utf-8")
            source_digest.update(serialized)
            if local:
                original = local.readline()
                local_digest.update(original)
                if not original or json.loads(original) != source:
                    mismatches += 1
                    if mismatches <= 5:
                        print(f"Mismatch at record {count:,}; source_id={source['id']!r}", flush=True)
            ids.add(source["id"])
            nonempty += bool(source["text"])
            if args.output:
                reconstructed.append(serialized)
        if local:
            for extra in local:
                local_digest.update(extra)
                mismatches += 1
    source_sha = source_digest.hexdigest()
    print(f"Source rows: {count:,}; unique IDs: {len(ids):,}; nonempty texts: {nonempty:,}")
    print(f"Reconstructed SHA-256: {source_sha}; expected SHA-256: {EXPECTED_SHA256}")
    if has_local:
        local_sha = local_digest.hexdigest()
        print(f"Raw file SHA-256: {local_sha}; expected SHA-256: {EXPECTED_SHA256}")
        print(f"Exact id/text record mismatches (including extra local rows): {mismatches:,}")
        if local_sha != EXPECTED_SHA256 or mismatches:
            raise SystemExit("LOCAL VERIFICATION FAILED")
    if count != EXPECTED_COUNT or len(ids) != EXPECTED_COUNT or nonempty != EXPECTED_COUNT or source_sha != EXPECTED_SHA256:
        raise SystemExit("SOURCE VERIFICATION FAILED")
    if args.output:
        with args.output.open("xb") as file:
            file.writelines(reconstructed)
        print(f"Reconstructed new file: {args.output}")
    print("VERIFICATION PASSED")


if __name__ == "__main__":
    main()
