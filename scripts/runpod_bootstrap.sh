#!/usr/bin/env bash
# Bootstrap a RunPod Linux pod for Step 8 (176.2M Spanish scratch pretraining).
# Run from the repository root inside the pod (with 40 GB network volume mounted at /workspace).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VOLUME_ROOT="${VOLUME_ROOT:-/workspace}"
SCRATCH_DATA_ROOT="${SCRATCH_DATA_ROOT:-/tmp/runpod_data}"
TARGET_HQ_TOKENS="${TARGET_HQ_TOKENS:-3740000000}"
SHARD_TOKENS="${SHARD_TOKENS:-50000000}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== RunPod Step 8 Bootstrap ==="
echo "REPO_ROOT=$REPO_ROOT"
echo "VOLUME_ROOT=$VOLUME_ROOT"
echo "SCRATCH_DATA_ROOT=$SCRATCH_DATA_ROOT"
echo "TARGET_HQ_TOKENS=$TARGET_HQ_TOKENS"

cd "$REPO_ROOT"

# 1. Install lightweight data/tokenizer packages if missing on the RunPod PyTorch image
"$PYTHON_BIN" - <<'EOF' || pip install --quiet --no-cache-dir tokenizers pyarrow requests
import tokenizers, pyarrow, requests
print("Deps already installed:", tokenizers.__version__, pyarrow.__version__, requests.__version__)
EOF

mkdir -p "$VOLUME_ROOT/data/raw" "$VOLUME_ROOT/data/shards" "$VOLUME_ROOT/outputs"

# Link repo data/ -> persistent /workspace/data so all scripts store shards on the network volume
if [ ! -L "$REPO_ROOT/data" ]; then
  if [ -d "$REPO_ROOT/data" ]; then
    echo "Migrating existing $REPO_ROOT/data into $VOLUME_ROOT/data ..."
    cp -rn "$REPO_ROOT/data/." "$VOLUME_ROOT/data/" || true
    rm -rf "$REPO_ROOT/data"
  fi
  ln -s "$VOLUME_ROOT/data" "$REPO_ROOT/data"
fi

# 2. Reconstruct frozen 8,000-doc FineWeb2 public split (for 800 held-out web dev docs)
if [ ! -f "$REPO_ROOT/data/raw/fineweb2-es-local/documents.jsonl" ]; then
  echo "=== [1/4] Fetching pinned FineWeb2 local split (8,000 docs) ==="
  mkdir -p "$REPO_ROOT/data/raw/fineweb2-es-local"
  cp -n "$REPO_ROOT/configs/data/fineweb2-es-local.manifest.json" "$REPO_ROOT/data/raw/fineweb2-es-local/manifest.json"
  "$PYTHON_BIN" scripts/fetch_fineweb2_es_local.py --output "$REPO_ROOT/data/raw/fineweb2-es-local/documents.jsonl"
else
  echo "=== [1/4] FineWeb2 local split already present, verifying ==="
  "$PYTHON_BIN" scripts/fetch_fineweb2_es_local.py
fi

# 3. Build OASST1 ES train shard + held-out dev/test JSONLs
if [ ! -f "$REPO_ROOT/data/shards/oasst1-es-v2/manifest.json" ] || [ ! -f "$REPO_ROOT/data/raw/oasst1-es/dev_conversations.jsonl" ]; then
  echo "=== [2/4] Building OASST1 ES shards & held-out dev/test splits ==="
  "$PYTHON_BIN" scripts/fetch_oasst1_es.py
else
  echo "=== [2/4] OASST1 ES already built ==="
fi

# 4. Build OASST2 ES + Wikipedia ES shards (only those two; skip legacy fineweb2-250m)
if [ ! -f "$REPO_ROOT/data/shards/oasst2-es-v2/manifest.json" ] || [ ! -f "$REPO_ROOT/data/shards/wiki-es-v2/manifest.json" ]; then
  echo "=== [3/4] Building OASST2 ES and Wikipedia ES (511.8M tokens) shards ==="
  "$PYTHON_BIN" - <<'EOF'
import hashlib, sys
from pathlib import Path
sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from reply_transformer.tokenization import ByteBPE
from build_overnight_corpus_v2 import build_oasst2_es, build_wiki_es

tok_path = Path("configs/tokenizers/byte_bpe_8k_v2.json")
tok = ByteBPE.load(tok_path)
tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
build_oasst2_es(tok, tok_sha)
build_wiki_es(tok, tok_sha, max_shards=2)
EOF
else
  echo "=== [3/4] OASST2 ES and Wikipedia ES already built ==="
fi

# 5. Stream & pre-tokenize 3.74B tokens of epfml/FineWeb2-HQ (spa_Latn)
HQ_DIR="$REPO_ROOT/data/shards/fineweb2-hq-es-bpe8k-3_74b"
if [ ! -f "$HQ_DIR/manifest.json" ]; then
  echo "=== [4/4] Building FineWeb2-HQ ES ($TARGET_HQ_TOKENS tokens, resumable) ==="
  RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}" "$PYTHON_BIN" scripts/build_fineweb2_hq_shards.py \
    --target-tokens "$TARGET_HQ_TOKENS" \
    --shard-tokens "$SHARD_TOKENS" \
    --output-dir "$HQ_DIR" \
    --resume
else
  echo "=== [4/4] FineWeb2-HQ ES already built: $HQ_DIR/manifest.json ==="
fi

# 6. Stage uint16 shards onto pod-local NVMe scratch disk for fast random memmap reads
echo "=== Staging uint16 shards to pod-local disk ($SCRATCH_DATA_ROOT/data/shards) ==="
mkdir -p "$SCRATCH_DATA_ROOT/data/shards"
for name in fineweb2-hq-es-bpe8k-3_74b wiki-es-v2 oasst1-es-v2 oasst2-es-v2; do
  if [ ! -f "$SCRATCH_DATA_ROOT/data/shards/$name/manifest.json" ]; then
    echo "  Copying $name ..."
    cp -r "$VOLUME_ROOT/data/shards/$name" "$SCRATCH_DATA_ROOT/data/shards/$name"
  else
    echo "  $name already staged on local scratch disk"
  fi
done

echo "=== Disk usage summary ==="
du -sh "$VOLUME_ROOT/data/shards"/* "$SCRATCH_DATA_ROOT/data/shards"/*
echo "BOOTSTRAP COMPLETE. Ready for 10-minute cost-guard benchmark."
