# RunPod Step 8 Launch Runbook (`176.2M × 4.0B` Spanish Decoder) · 30 November 2026

Companion to [2026-11-29-runpod-step8-plan.md](2026-11-29-runpod-step8-plan.md). Use this exact sequence to prepare public shards, enforce the 10-minute cost guard, run the 4.0B WSD pretraining job within **$60 max ($48 training)**, and pull the best checkpoint back to your Mac for private WhatsApp evaluation and Step 9 post-training.

**Privacy boundary:** Never upload `private/` or any WhatsApp exports/reports to GitHub or RunPod. All cloud inputs are 100% public (`epfml/FineWeb2-HQ`, Spanish Wikipedia, OASST1/OASST2).

---

## Phase 0 · Local Mac Preflight (Before Renting Any Pod)

1. Verify `private/` is completely untracked (`git status --ignored` / `git status`).
2. Commit and push the Step 8 code and configs (`src/reply_transformer/modern_decoder.py`, `configs/runpod_176m_4b.json`, `configs/data/heldout_exclusions_v1.json`, `scripts/build_fineweb2_hq_shards.py`, `scripts/train_runpod_cuda.py`, `scripts/runpod_bootstrap.sh`).

---

## Phase 1 · Provision Volume & Build 4.0B Public Shards

1. In RunPod, verify availability of **1× L40S 48 GB** (primary, ~$0.79–$1.40/h) or **1× H100 SXM 80 GB** (fast backup, ~$2.49–$4.76/h) in a specific region.
2. Create a **40 GB Network Volume** in that **exact same region** (~$2.80–$4.00/mo, mounted at `/workspace`).
3. Start a **cheap CPU pod** (or attach directly to your GPU pod if prepping in ~15–20 min on datacenter fiber) with:
   - PyTorch 2.4+ / CUDA 12.x template
   - Network volume mounted at `/workspace`
   - **30 GB Container/Temporary Disk** (used for `/tmp/runpod_data` fast local NVMe staging)
4. Clone your repo into `/workspace/reply-transformer` and run the idempotent bootstrap:

```sh
cd /workspace
git clone <YOUR_REPO_URL> reply-transformer
cd reply-transformer
bash scripts/runpod_bootstrap.sh
```

What this builds onto `/workspace/data/shards/` (~8.5 GB total) and stages onto `/tmp/runpod_data/data/shards/`:
- `fineweb2-hq-es-bpe8k-3_74b` (**3.74B** tokens, ~7.48 GB, column-pruned HTTP Range stream skipping 74% `embeddings`, strictly excluding all 800 FineWeb2 dev IDs + 3,572 dev/test hashes)
- `wiki-es-v2` (**511.8M** tokens, ~976 MB)
- `oasst1-es-v2` (**3.81M** tokens) + `oasst2-es-v2` (**5.18M** tokens)
- Public dev JSONLs (`fineweb2-es-local/documents.jsonl` + `oasst1-es/dev_conversations.jsonl`)

*(If you used a cheap CPU pod for Phase 1, terminate the CPU pod now and spin up the **1× L40S 48 GB** or **1× H100 SXM 80 GB** GPU pod attached to the same 40 GB `/workspace` volume, then re-run `bash scripts/runpod_bootstrap.sh` — steps 1–4 will skip instantly and step 6 will stage the shards to the GPU pod's local `/tmp/runpod_data` in ~15 seconds.)*

---

## Phase 2 · Mandatory 10-Minute Cost-Guard Benchmark

Replace `<LIVE_HOURLY_USD>` with your exact RunPod pod quote (e.g., `1.14` for L40S or `2.99` for H100 SXM):

```sh
cd /workspace/reply-transformer
python3 scripts/train_runpod_cuda.py \
  --config configs/runpod_176m_4b.json \
  --data-root /tmp/runpod_data \
  --output-root /workspace/outputs \
  --run-name runpod-176m-bench \
  --skip-eval \
  --benchmark-warmup-steps 10 \
  --benchmark-seconds 600 \
  --gpu-hourly-usd <LIVE_HOURLY_USD> \
  --training-budget-usd 48.0
```

**Go / No-Go rule:**
- Check the printed `[BENCHMARK PASS/FAIL]` line and `/workspace/outputs/reports/runpod-176m-bench/benchmark.json`.
- **PASS:** `projected_usd_buffered <= 48.0` (e.g., **≥ 38,889 tok/s** on L40S at $1.40/h, or **≥ 132,223 tok/s** on H100 at $4.76/h) and peak VRAM comfortably `< 44 GB` on L40S (`< 72 GB` on H100). Proceed to Phase 3.
- **FAIL:** Stop immediately (< $1 spent), inspect `benchmark.json` (e.g. try `micro_batch_size=16, grad_accum_steps=4` to raise MFU on 48/80 GB VRAM, or switch GPU), and do not launch full training until PASS.

---

## Phase 3 · Full 4.0B WSD Training (Resumable, in `tmux`)

Launch inside `tmux` with a hard `--max-seconds` wall deadline matching your remaining training budget (e.g., `36000` s = 10 h on L40S, or `18000` s = 5 h on H100):

```sh
tmux new -s train176m
cd /workspace/reply-transformer
python3 -u scripts/train_runpod_cuda.py \
  --config configs/runpod_176m_4b.json \
  --data-root /tmp/runpod_data \
  --output-root /workspace/outputs \
  --max-seconds 36000 \
  2>&1 | tee -a /workspace/outputs/reports/runpod-176m-4b-es-v1/training.log
```

- **Checkpoints saved on `/workspace/outputs/models/runpod-176m-4b-es-v1/checkpoints/`:**
  - `latest` every **100M tokens** (atomic symlink swap, ~2.04 GB)
  - `best` by lowest `selection_256_bpb` across milestones (`1B, 2B, 3.6B, 4B`)
  - `pre_cooldown` automatically saved at **3.6B tokens** right before LR decay
- **If interrupted:** Re-attach pod to `/workspace`, re-stage local shards (`bash scripts/runpod_bootstrap.sh`), and add `--resume`:

```sh
python3 -u scripts/train_runpod_cuda.py \
  --config configs/runpod_176m_4b.json \
  --data-root /tmp/runpod_data \
  --output-root /workspace/outputs \
  --max-seconds 36000 \
  --resume \
  2>&1 | tee -a /workspace/outputs/reports/runpod-176m-4b-es-v1/training.log
```

- **Optional WSD plateau extension to 6.0B tokens (only if $/B is cheap and 3.6B samples still improve):** Copy `checkpoints/pre_cooldown` over `checkpoints/latest` (or pause before 3.6B) and run with `--resume --stage1-tokens 5400000000 --target-tokens 6000000000`.

---

## Phase 4 · Pull Checkpoint to Mac, Terminate Pod, Run Private Eval

1. On your **local Mac**, pull the weights (`~705 MB`) and public report (replace `<POD_SSH>` and `<PORT>`):

```sh
mkdir -p outputs/models/runpod-176m-4b-es-v1/checkpoints/best outputs/reports/runpod-176m-4b-es-v1
scp -P <PORT> root@<POD_SSH>:/workspace/outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt outputs/models/runpod-176m-4b-es-v1/checkpoints/best/
scp -P <PORT> root@<POD_SSH>:/workspace/outputs/models/runpod-176m-4b-es-v1/checkpoints/best/trainer_state.json outputs/models/runpod-176m-4b-es-v1/checkpoints/best/
scp -P <PORT> root@<POD_SSH>:/workspace/outputs/reports/runpod-176m-4b-es-v1/results.json outputs/reports/runpod-176m-4b-es-v1/
scp -P <PORT> root@<POD_SSH>:/workspace/outputs/reports/runpod-176m-bench/benchmark.json outputs/reports/runpod-176m-4b-es-v1/
```

2. Verify `model.pt` loads cleanly on your Mac, then **terminate the RunPod GPU pod immediately** so billing stops.
3. Locally on your Mac, score private WhatsApp dev bpb (326 episodes, never uploaded) + the 24 frozen blind prompts, check the **2026-12-05** gate, and proceed to **Step 9** local reply post-training.
