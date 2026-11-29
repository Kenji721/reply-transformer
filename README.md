# Reply Transformer

Given a Spanish conversation and the writer’s intent, can a small model draft the reply they would actually send? The main experiment starts from random weights, learns Spanish on public text, then compares teacher-written and consented personal replies as supervision. Fine-tuning a pretrained model (`Qwen2.5-1.5B` LoRA) stays as the fallback / final experiment.

**Current status (28 November 2026 — Steps 1–7 complete):** See the [project handover](docs/status/2026-11-28-handover.md), [Step 7 decision gate](docs/status/2026-11-28-step7-decision-gate.md), and [review plan](docs/status/2026-11-28-review-plan.md). Local Mac M4 experiments established that 50 blind WhatsApp test episodes are feasible, upgraded the MLX loop with warmup/cosine decay, grad clipping, resumable streaming checkpoints, and nucleus sampling, built 255.1M on-disk FineWeb2 tokens, reversed the `v1` tokenizer choice in favor of **`byte_bpe_8k_v2`** (8,192 vocab, 60.1% WhatsApp ≤256-token fit), and verified that a **90.6% FineWeb2 + 9.4% OpenAssistant Spanish** mix improves all three dev sets simultaneously (Web **1.7225**, OASST1 chat **1.5801**, private WhatsApp **2.7079** bits/byte at 25M tokens).

## Next steps

1. **Step 8 · RunPod scratch pretraining (≤ USD 40 cap):** Benchmark one CUDA GPU, then train the **13.89M** decoder (`6L · d384 · 6H · ff 1,536 · ctx 256 · byte_bpe_8k_v2`) on the 90.6/9.4 FineWeb2 + OASST1 Spanish mix for 500M–1B tokens with persistent checkpoints.
2. **Hard Decision Gate (`2026-12-05`):** Require Web < 1.35 bpb, OASST1 < 1.30 bpb, WhatsApp < 2.35 bpb, and ≥ 3/4 coherent sampled Spanish completions; otherwise freeze scratch results and switch Step 9 to **`Qwen2.5-1.5B` LoRA**.
3. **Step 9 · Post-training & blind writer evaluation:** Teacher-only vs. personal-only supervision at matched reply-token budgets, followed by 50 blinded held-out WhatsApp A/B test episodes (wins/ties/losses, intent preservation, send-as-is rate).
4. **Deferred until after Step 9:** Web serving (Vercel/Modal), multi-GPU DDP, and the Colab rehearsal.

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
| Resume the project & see next steps | [Handover](docs/status/2026-11-28-handover.md) · [Review plan](docs/status/2026-11-28-review-plan.md) · [Step 7 decision gate](docs/status/2026-11-28-step7-decision-gate.md) |
| Use the frozen `v2` tokenizer & manifests | [Frozen `byte_bpe_8k_v2`](configs/tokenizers/byte_bpe_8k_v2.json) · [FineWeb2 250M manifest](configs/data/fineweb2-es-250m-v1.manifest.json) · [OASST1 Spanish manifest](configs/data/oasst1-es-v2.manifest.json) |
| Understand data, splits or privacy | [Data contract](docs/DataContract.md) · [Source inventory workbook](docs/Data%20Contract.xlsx) |
| Understand the model or evaluation | [Interactive architecture guide](docs/architecture.html) · [Experiment guide](docs/Experiment.md) |
| Trace every measured result & decision | [Investigation log](docs/Investigation.md) |
| Start a new working session | [Setup prompt](docs/SetupPrompt.md) · [Colab byte rehearsal](notebooks/colab_byte_rehearsal.ipynb) |
| Find code | [Model, streaming & trainer package](src/reply_transformer/) · [Experiments & verification scripts](scripts/) · [Configs](configs/) |

`examples/` contains fictional fixtures. `data/` and `outputs/` hold local corpora, shards, figures, and run artifacts. `private/` holds restricted local WhatsApp exports and counts-only reports (Git-ignored). `runs/` contains earlier checkpoints and the local MLflow database.
