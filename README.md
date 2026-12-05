# Reply Transformer

Given a Spanish conversation and the writer’s intent, can a small model draft the reply they would actually send? The main experiment starts from random weights, learns Spanish on public text, then compares teacher-written and consented personal replies as supervision. Fine-tuning a pretrained model (`Qwen2.5-1.5B` LoRA) stays as the fallback / final experiment.

**3 December 2026.** RunPod Step 8 (`176.2M` parameters, `4.0B` Spanish tokens on `1× NVIDIA L40S`) and local Step 9 v3 post-training (`WhatsApp v3` + NO-RAG `persona-synth-v2` + `pilot-mixed-v2`, winning `20/37` blinded Astra evaluations) are complete, alongside the local FastAPI/Next.js playground (`backend/`, `web/`). [Comprehensive project guide](docs/PROJECT_GUIDE.md) · [Latest handover](docs/status/2026-12-03-handover.md) · [All experiments](docs/experiments.html) · [Architecture guide](docs/architecture.html)

## Next steps

1. **Optional RunPod Mid-Training (~\$35 budget remaining):** Resume from the frozen `4B` Spanish weights (`outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt`) on public conversational Spanish (zero private WhatsApp on cloud) to improve multi-turn reasoning (`sense`), then re-run local Step 9 v3 SFT. See [PROJECT_GUIDE.md §4](docs/PROJECT_GUIDE.md#4-roadmap-for-the-remaining-35-runpod-budget-continued-pretraining--mid-training).
2. **Step 9 SFT Tuning & Blind Writer Review:** Evaluate a `2×–3×` synthetic multiplier over `1–1.5` epochs (avoiding epoch-2 synthetic overfitting), run writer A/B blind scoring on held-out episodes, and optionally register `pilot-mixed-v2` in the UI backend.
3. **Final Pretrained Comparison:** Run the `Qwen2.5-1.5B` LoRA fallback experiment on identical splits and sealed test episodes.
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
