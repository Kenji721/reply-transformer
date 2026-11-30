"""Extend the frozen Spanish BPE corpus to 600M tokens on this checkout."""

from array import array
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import pyarrow.parquet as pq
import requests

from build_fineweb2_shards import ROOT, load_fixed_local_split, norm_key, write_shard
from fetch_fineweb2_es_local import DATASET, REVISION, SHARDS
from reply_transformer.tokenization import BOS, EOS, ByteBPE

TARGET = 600_000_000
SOURCE = SHARDS[0]
SOURCE_SHA = "243b9c485817cd68b3d3dca6ff42dd70574029dd3d0324f16d45dec09ae8bee7"
DEST = ROOT / "data/shards/fineweb2-es-bpe8k-600m"
TRACKED = ROOT / "configs/data/fineweb2-es-bpe8k-600m.manifest.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_key(text):
    return hashlib.sha256(norm_key(text).encode()).digest()


def fetch():
    path = ROOT / "data/raw/fineweb2-es-expanded" / Path(SOURCE).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SOURCE}"
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                with requests.get(url, stream=True, timeout=(15, 120)) as response:
                    response.raise_for_status()
                    for chunk in response.iter_content(1 << 20):
                        tmp.write(chunk)
                tmp.close()
                if sha(Path(tmp.name)) != SOURCE_SHA:
                    raise ValueError("Upstream SHA-256 mismatch")
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    if sha(path) != SOURCE_SHA:
        raise ValueError(f"Unexpected source checksum: {path}")
    return path


def build(out):
    base = ROOT / "data/shards/fineweb2-es-bpe8k-v2"
    base_manifest = json.loads((base / "manifest.json").read_text())
    tokenizer_path = ROOT / base_manifest["tokenizer_path"]
    if sha(tokenizer_path) != base_manifest["tokenizer_sha256"]:
        raise ValueError("Unexpected tokenizer checksum")
    tokenizer = ByteBPE.load(tokenizer_path)
    counts = dict(base_manifest["counts"])
    shards = list(base_manifest["shards"])
    for entry in shards:
        path = base / entry["file"]
        if sha(path) != entry["sha256"]:
            raise ValueError(f"Base shard checksum mismatch: {path}")
        shutil.copyfile(path, out / path.name)

    fixed = ROOT / "data/raw/fineweb2-es-local/documents.jsonl"
    _, dev = load_fixed_local_split(fixed)
    fixed_manifest = json.loads((ROOT / "configs/data/fineweb2-es-local.manifest.json").read_text())
    if len(dev) != 800 or sha(fixed) != fixed_manifest["documents_sha256"]:
        raise ValueError("Unexpected held-out source")
    blocked_ids = {row["id"] for row in dev}
    blocked_keys = {text_key(row["text"]) for row in dev}
    for split in ("dev", "test"):
        with (ROOT / f"data/raw/oasst1-es/{split}_conversations.jsonl").open() as lines:
            blocked_keys.update(text_key(json.loads(line)["text"]) for line in lines)
    archive = ROOT / base_manifest["source_docs_gz"]
    parent = json.loads((archive.parent / "manifest.json").read_text())
    if sha(archive) != parent["train_docs_gz"]["sha256"]:
        raise ValueError("Unexpected base document archive")
    seen_ids = set()
    seen_keys = set()
    with gzip.open(archive, "rt") as lines:
        for line in lines:
            doc = json.loads(line)
            seen_ids.add(doc["id"])
            seen_keys.add(text_key(doc["text"]))
    if len(seen_ids) != counts["train_docs"] or len(seen_keys) != counts["train_docs"]:
        raise ValueError("Base document index disagrees with manifest")

    parquet = pq.ParquetFile(fetch())
    tokens = array("H")
    dropped = {"empty": 0, "held_out": 0, "duplicate": 0}
    with gzip.open(out / "added_ids.jsonl.gz", "wt") as ids:
        for batch in parquet.iter_batches(batch_size=96, columns=["id", "text"]):
            docs = []
            for doc in batch.to_pylist():
                body = doc["text"] or ""
                uid = doc["id"]
                if not body.strip() or not uid:
                    dropped["empty"] += 1
                    continue
                key = text_key(body)
                if uid in blocked_ids or key in blocked_keys:
                    dropped["held_out"] += 1
                    continue
                if uid in seen_ids or key in seen_keys:
                    dropped["duplicate"] += 1
                    continue
                seen_ids.add(uid)
                seen_keys.add(key)
                docs.append(doc)
            encoded = tokenizer.tokenizer.encode_batch([doc["text"] for doc in docs])
            for doc, enc in zip(docs, encoded):
                native = enc.ids
                tokens.append(BOS)
                tokens.extend(i + 2 for i in native)
                tokens.append(EOS)
                counts["train_docs"] += 1
                counts["train_utf8_bytes"] += len(doc["text"].encode())
                counts["train_text_tokens"] += len(native)
                counts["train_total_tokens"] += len(native) + 2
                ids.write(json.dumps(doc["id"]) + "\n")
            if len(tokens) >= 10_000_000 or counts["train_total_tokens"] >= TARGET:
                shards.append(write_shard(out, len(shards), tokens))
                tokens = array("H")
                print(f"{counts['train_docs']:,} docs, {counts['train_total_tokens']:,} tokens", flush=True)
            if counts["train_total_tokens"] >= TARGET:
                break
    if counts["train_total_tokens"] < TARGET:
        raise ValueError("Pinned source exhausted below target")
    return dict(dataset=DATASET, revision=REVISION, license=base_manifest["license"], language="es",
                base_manifest_sha256=sha(base / "manifest.json"), source=SOURCE, source_sha256=SOURCE_SHA,
                base_doc_ids_archive=str(archive.relative_to(ROOT)), added_ids="added_ids.jsonl.gz",
                added_ids_sha256=sha(out / "added_ids.jsonl.gz"), dropped=dropped,
                tokenizer_path=base_manifest["tokenizer_path"], tokenizer_sha256=sha(tokenizer_path),
                dtype="uint16", counts=counts, shards=shards)


def main():
    if not DEST.exists():
        with tempfile.TemporaryDirectory(dir=DEST.parent) as staging:
            out = Path(staging) / "corpus"
            out.mkdir()
            manifest = build(out)
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            out.rename(DEST)
    manifest = json.loads((DEST / "manifest.json").read_text())
    if sha(DEST / manifest["added_ids"]) != manifest["added_ids_sha256"]:
        raise ValueError("Added document index checksum mismatch")
    if sha(ROOT / manifest["tokenizer_path"]) != manifest["tokenizer_sha256"]:
        raise ValueError("Frozen tokenizer checksum mismatch")
    total = 0
    for entry in manifest["shards"]:
        path = DEST / entry["file"]
        if sha(path) != entry["sha256"] or path.stat().st_size != 2 * entry["tokens"]:
            raise ValueError(f"Invalid published shard: {path}")
        total += entry["tokens"]
    if total < TARGET or total != manifest["counts"]["train_total_tokens"]:
        raise ValueError("Invalid published token count")
    with tempfile.NamedTemporaryFile(dir=TRACKED.parent, delete=False) as tmp:
        tmp.write((DEST / "manifest.json").read_bytes())
    Path(tmp.name).replace(TRACKED)
    print(f"Verified {total:,} tokens across {len(manifest['shards'])} shards", flush=True)


if __name__ == "__main__":
    main()
