#!/usr/bin/env bash
# Idempotent RunPod pod setup for Step 5/6 (2.0B Spanish conversational mid-training).
# Strictly zero private data on pod; mounts persistent storage at /workspace and stages shards onto /tmp/runpod_data.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VOLUME_ROOT="${VOLUME_ROOT:-/workspace}"
SCRATCH_DATA_ROOT="${SCRATCH_DATA_ROOT:-/tmp/runpod_data}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EXPECTED_BASE_SHA="c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0"

echo "=== RunPod Step 5/6 Conversational Mid-Training Bootstrap ==="
cd "$REPO_ROOT"

if [ -d "$REPO_ROOT/private" ] || [ -d "$VOLUME_ROOT/private" ]; then
  echo "ERROR: private/ directory detected on cloud pod. Refusing to continue." >&2
  exit 1
fi

# 1. Reuse Step 8 base bootstrap (FineWeb2-HQ, Wiki ES, OASST1, OASST2 + local scratch staging)
bash "$REPO_ROOT/scripts/runpod_bootstrap.sh"

# 2. Build public conversational shards (ChatSubs ES, MADLAD es-419, WildChat LatAm ES)
"$PYTHON_BIN" scripts/build_midtrain_conv_shards.py

# 3. Stage the 3 conversational shard sets alongside Step 8 shards on fast NVMe scratch disk
mkdir -p "$SCRATCH_DATA_ROOT/data/shards"
for name in chatsubs-es-v1 madlad-es419-v1 wildchat-latam-es-v1; do
  if [ ! -f "$SCRATCH_DATA_ROOT/data/shards/$name/manifest.json" ]; then
    echo "  Staging $name to $SCRATCH_DATA_ROOT/data/shards/ ..."
    cp -r "$VOLUME_ROOT/data/shards/$name" "$SCRATCH_DATA_ROOT/data/shards/$name"
  else
    echo "  $name already staged on $SCRATCH_DATA_ROOT"
  fi
done

# 4. Verify frozen 4.0B public base checkpoint (if already uploaded to /workspace/outputs or repo outputs)
BASE_CKPT="${BASE_CKPT:-$VOLUME_ROOT/outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt}"
if [ -f "$BASE_CKPT" ]; then
  ACTUAL_SHA="$(sha256sum "$BASE_CKPT" | awk '{print $1}')"
  if [ "$ACTUAL_SHA" != "$EXPECTED_BASE_SHA" ]; then
    echo "ERROR: Base checkpoint SHA mismatch: $ACTUAL_SHA != $EXPECTED_BASE_SHA" >&2
    exit 1
  fi
  echo "Verified frozen 4.0B public base checkpoint: $ACTUAL_SHA"
else
  echo "NOTE: Upload public base checkpoint ($EXPECTED_BASE_SHA) to $BASE_CKPT before launching training."
fi

echo "=== Pod Disk Summary ==="
du -sh "$SCRATCH_DATA_ROOT/data/shards"/*
echo "MID-TRAINING BOOTSTRAP COMPLETE."
