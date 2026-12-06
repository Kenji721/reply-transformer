# Reply Transformer

Given a Spanish conversation and the writer’s intent, can a small model draft the reply they would actually send? The main experiment starts from random weights, learns Spanish on public text, then compares teacher-written and consented personal replies as supervision. Fine-tuning a pretrained model (`Qwen2.5-1.5B` LoRA) stays as the fallback / final experiment.

**6 December 2026.** Completed end-to-end **8.4B-token from-scratch training (`176.2M` parameters)** — `4.0B` public Spanish pretraining (`1× NVIDIA L40S`) + `4.4B` conversational mid-training (`1× NVIDIA H100`, `ChatSubs 1.4330 → 1.1378` BPB) — followed by local `v3.1 2×` SFT (`1.6038` WA v3 BPB), `DPO+NLL` (**Final Scratch Champion**, frozen at `private/reply-pilot/final/best/model.pt`, `35.83%` `KenjiBench-20` 4-way wins, `68.0%` `Best-of-8` `pass@8`), and the matched `256`-update `Qwen2.5-1.5B` LoRA & single-use Sealed Test comparison (`176.2M` ties `KenjiBench-20` at `35.83%` and leads `Best-of-8` `68.0%` vs `48.0%`, while `Qwen2.5-1.5B` LoRA leads `0.9223` Sealed Test BPB and `45.71%` vs `34.29%` single-seed win share; `outputs/figures/step6_final_comparison_ft.png`). The FastAPI/Next.js playground (`backend/`, `web/`) is configured for Modal serverless L4 GPU serving. [Comprehensive project guide](docs/PROJECT_GUIDE.md) · [Final comparison report](outputs/reports/step6-final-comparison/summary.json) · [Deployment guide](web/README_DEPLOY.md) · [Experiments ledger](docs/experiments.html)

## Project Highlights & Serving

1. **Frozen Final Champion (`176.2M`):** Wired into `backend/engine.py` (`REGISTRY["final"]`) with `0.0%` hard failures on `WA-40` and Sealed Test, matching `8.8×`-larger `Qwen2.5-1.5B` LoRA on `KenjiBench-20` (`35.83%`) and leading `WA v3 Dev` BPB via `midtrain4p4b_sft` (`1.6038` vs `1.6376`).
2. **Serverless Modal L4 + Vercel Playground:** Upload `final`, `midtrain_conv`, and `frozen_base` with `scripts/upload_modal_checkpoints.py` and deploy `backend/modal_app.py` (scales to zero after `180 s`; see [Deployment guide](web/README_DEPLOY.md)).
3. **Archived Prototypes:** Historical pre-Step-8 Mac MLX / tokenizer prototypes and superseded Step 9 v1/v2 pilot scripts are organized under [scripts/archive/](scripts/archive/README.md).
4. **Deferred:** Multi-GPU DDP and Colab CUDA rehearsal.

## Run the fictional prototype

From the repository root, use Python 3.12 and uv. The first two commands run the byte-level smoke test. The third opens the read-only results server.

```sh
uv sync --locked
uv run --locked python scripts/run_pipeline.py
uv run --locked python scripts/inspect_results.py
```

Open the [local viewer](http://127.0.0.1:8765/). Each smoke run writes checkpoints to `outputs/models/` and metrics and predictions to `outputs/reports/`. The public Spanish runs have their own configs and manifests under `configs/`. [Environment and commands](docs/Environment.md)

## Find your way around

| If you need to… | Start here |
| --- | --- |
| **Understand the full project (data, model, RunPod, $35 plan)** | **[Comprehensive Project & Engineering Guide](docs/PROJECT_GUIDE.md)** |
| Resume the project & see next steps | [Latest handover (Dec 3)](docs/status/2026-12-03-handover.md) · [Step 9 pilot log](docs/status/2026-12-01-step9-local-reply-pilot.md) · [Nov 29 handover](docs/status/2026-11-29-handover.md) |
| Use the frozen `v2` tokenizer & manifests | [Frozen `byte_bpe_8k_v2`](configs/tokenizers/byte_bpe_8k_v2.json) · [FineWeb2 250M manifest](configs/data/fineweb2-es-250m-v1.manifest.json) · [OASST1 Spanish manifest](configs/data/oasst1-es-v2.manifest.json) |
| Understand data, splits or privacy | [Data contract](docs/DataContract.md) · [Source inventory workbook](docs/Data%20Contract.xlsx) |
| Understand the model or evaluation | [Interactive architecture guide](docs/architecture.html) · [Experiment guide](docs/Experiment.md) |
| Trace every measured result & decision | [Investigation log](docs/Investigation.md) |
| Start a new working session | [Setup prompt](docs/SetupPrompt.md) · [Colab byte rehearsal](notebooks/colab_byte_rehearsal.ipynb) |
| Run the inference API | [FastAPI and Pydantic v2 backend with Docker deployment](backend/) |
| Explore the web app | [Next.js 16 and TypeScript playground and architecture explainer](web/) · [Deployment guide](web/README_DEPLOY.md) |
| Find code | [Model, streaming & trainer package](src/reply_transformer/) · [Experiments & verification scripts](scripts/) · [Configs](configs/) |

`examples/` contains fictional fixtures. `data/` and `outputs/` hold local corpora, shards, figures, and run artifacts. Restricted local data and counts-only reports are Git-ignored. `runs/` contains earlier checkpoints and the local MLflow database.
