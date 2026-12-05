# Step 5/6 RunPod Conversational Mid-Training Runbook (`176.2M × 2.0B` WSD) · 05 December 2026

**Objective:** Continue pretraining the frozen `176.2M` public Spanish base checkpoint ([model.pt](../../outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt), SHA-256 `c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0`) for **2.0B additional tokens** on clean public Spanish conversational + LatAm corpora inside **$30 total cloud spend** (`$14.0` training budget guard, `$4.0` overhead reserve).

**Privacy Boundary:** `private/` must NEVER be uploaded to GitHub or RunPod. Only public repo code, configs, public shards (`7` sources), and the public 4.0B base checkpoint touch RunPod.

---

## Measured Corpus & Economic Basis
- **Public shards verified locally (Step 5):**
  - `chatsubs-es-v1`: **629.68M** tokens (`9,934,482` deduplicated scenes from `134,614` films; `500` bucket-0 held-out dev scenes in `data/raw/chatsubs-es-v1/dev_dialogues.jsonl`)
  - `madlad-es419-v1`: **539.84M** tokens (`1,149,722` docs; `182,843` `.mx` TLD docs)
  - `wildchat-latam-es-v1`: **19.76M** tokens (`9,872` clean multi-turn dialogues; `2,363` Mexico)
  - Plus Step 8 public shards: `fineweb2_hq_es`, `wiki_es`, `oasst1_es`, `oasst2_es`.
- **Historical L40S 48 GB benchmark:** `66,819.4 tok/s` (`$4.57/B` benchmark, **`$4.92/B`** elapsed):
  - `250M` gate: **~1.04h**, ~`$1.23`
  - `1.0B` milestone: **~4.16h**, ~`$4.92`
  - `2.0B` full run: **~8.31h**, ~**`$9.84`** (well under `$14.0` training budget & `$30.0` total ceiling)

---

## Phase 0 · Preflight Push & Provision Pod

1. Confirm `git status` shows zero tracked files under `private/` and push Step 5 public scripts/configs to GitHub.
2. On RunPod, rent a **50 GB Network Volume** mounted at `/workspace` (same region as **1× L40S 48 GB** primary, ~$1.10/h, or **1× H100 SXM 80 GB** backup) with **>= 40 GB Container Disk** for `/tmp/runpod_data`.
3. Clone the repo into `/workspace/reply-transformer` and `scp` ONLY the frozen 4.0B public base checkpoint up to `/workspace/outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt`.

## Phase 1 · Bootstrap Public Shards & 10-Minute Cost Guard

```sh
cd /workspace/reply-transformer
bash scripts/runpod_midtrain_bootstrap.sh

python3 scripts/train_runpod_cuda.py \
  --config configs/runpod_176m_midtrain_conv_2b.json \
  --init-from /workspace/outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt \
  --data-root /tmp/runpod_data \
  --output-root /workspace/outputs \
  --run-name runpod-176m-midtrain-bench \
  --skip-eval \
  --benchmark-warmup-steps 10 \
  --benchmark-seconds 600 \
  --gpu-hourly-usd <LIVE_HOURLY_USD> \
  --training-budget-usd 14.0
```

Proceed only if `[BENCHMARK PASS]` prints (`projected_usd_buffered <= 14.0`).

## Phase 2 · Staged 2.0B WSD Mid-Training (`250M` Early Gate)

Run in `tmux` with `--max-seconds 10800` first or `--max-seconds 36000` watching the `250M` eval milestone (~1h):

```sh
tmux new -s midtrain2b
cd /workspace/reply-transformer
python3 -u scripts/train_runpod_cuda.py \
  --config configs/runpod_176m_midtrain_conv_2b.json \
  --init-from /workspace/outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt \
  --save-milestones \
  --data-root /tmp/runpod_data \
  --output-root /workspace/outputs \
  --max-seconds 36000 \
  2>&1 | tee -a /workspace/outputs/reports/runpod-176m-midtrain-conv-2b-v1/training.log
```

**Go / No-Go at `250M` milestone (~$1.23 spent):**
- Check `chatsubs_dev_1024_bpb` improves strictly vs. Step 0, while `web_1024_bpb` regression stays `< +0.10`.
- Continue through `1.0B` (`milestone_1000m`) -> `1.6B` (cooldown start, `pre_cooldown`) -> `2.0B` (`best`, `latest`).

## Phase 3 · Pull Checkpoints to Mac & Terminate Pod

```sh
mkdir -p outputs/models/runpod-176m-midtrain-conv-2b-v1/checkpoints/{best,milestone_250m,milestone_1000m} \
         outputs/reports/runpod-176m-midtrain-conv-2b-v1
for tag in best milestone_250m milestone_1000m; do
  scp -P <PORT> root@<POD_SSH>:/workspace/outputs/models/runpod-176m-midtrain-conv-2b-v1/checkpoints/$tag/model.pt \
    outputs/models/runpod-176m-midtrain-conv-2b-v1/checkpoints/$tag/
  scp -P <PORT> root@<POD_SSH>:/workspace/outputs/models/runpod-176m-midtrain-conv-2b-v1/checkpoints/$tag/trainer_state.json \
    outputs/models/runpod-176m-midtrain-conv-2b-v1/checkpoints/$tag/
done
scp -P <PORT> root@<POD_SSH>:/workspace/outputs/reports/runpod-176m-midtrain-conv-2b-v1/results.json \
  outputs/reports/runpod-176m-midtrain-conv-2b-v1/
```

**Terminate the GPU pod immediately** after `scp` completes, verify local SHA-256 integrity, and re-run our proven `v3.1 2× SFT` + `DPO+NLL` pipeline locally on Mac against `KenjiBench-20`.
