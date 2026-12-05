# Experiment environments

| Environment | Current use | Evidence boundary |
| --- | --- | --- |
| Local MacBook Pro, M4, 16 GB | PyTorch (`ModernDecoder`, MPS BF16 + gradient checkpointing) and MLX. Used for Step 9 private WhatsApp post-training, local evaluation, and serving the FastAPI + Next.js playground. | Step 9 v3 (`pilot-mixed-v2`, 738 updates, 2 epochs) completed in `4,618.4 s` (`3,649.9 MiB` peak MPS). Local testing has no preset run limit. |
| Google Colab | Short CUDA rehearsal using fictional examples in the [portable notebook](../notebooks/colab_byte_rehearsal.ipynb). | Notebook training and generation were exercised locally on CPU. A Colab GPU result is still pending. |
| RunPod (`1× NVIDIA L40S 48 GB`) | Step 8 4.0B-token Spanish scratch pretraining (`runpod-176m-4b-es-v1`) and candidate for public mid-training. | Measured `66,819.4 tok/s`, `$4.573/B` tokens (`$1.10/hr`), `17.52 h` train / `~$19.67`. **~$35** remains in RunPod for optional public mid-training from frozen 4B weights. |
| Codex CLI (`gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna`) | Personal fact extraction from Obsidian + `12_Notion/`, NO-RAG synthetic scenario generation, 100% review, and blinded evaluation. | Completed `persona-synth-v2` (500 scenarios, 93.6% Terra yield) and 4-way blinded judge (`37` dev prompts). Live Notion MCP requires `codex mcp login notion`. |

## Start on the Mac

Run commands from the repository root. The project uses Python 3.12 and uv. The [README](../README.md#run-the-fictional-prototype) gives the three commands for setup, smoke training and the viewer. The [local experiments page](http://127.0.0.1:8765/experiments) reads available configs and saved results. If the server is already running on port 8765, open that address.

The frozen [whole-word vocabulary](../configs/tokenizers/whole_word_bytes_v1.json) and its [loader](../src/reply_transformer/tokenization.py) require only Python’s standard library. For the paired MLX runner and verifier, Hugging Face `tokenizers` is also needed for the BPE arm. It is outside the project lock. The tested installation on this Mac is a cached copy of version 0.23.3. On another machine supply a compatible runtime before running the paired tools.

To verify both saved checkpoints on this machine, the following command reloads their weights and tokenizers and checks the recorded greedy continuations. It refreshes the local verification JSON.

```sh
PYTHONPATH="$HOME/.cache/uv/archive-v0/vElkNI_k1_3yA3pO" .venv/bin/python scripts/verify_paired_tokenizers.py outputs/reports/paired-tokenizers-ix5mv8r7/results.json
```

For Step 8/9 `byte_bpe_8k_v2` scripts and `train_step9_v3.py`, supply the cached `tokenizers` wheel via `PYTHONPATH` (and run outside Seatbelt if MPS device access is blocked):

```sh
PYTHONPATH="$HOME/.cache/uv/archive-v0/vElkNI_k1_3yA3pO" .venv/bin/python scripts/preprocess_step9_pilot_v3.py
```

For the local web playground and FastAPI backend, see [`web/README_DEPLOY.md`](../web/README_DEPLOY.md) and [`scripts/serve_reply_api.py`](../scripts/serve_reply_api.py).

## Public corpus on a fresh checkout

The 8,000-document corpus is reproducible from the [pinned source manifest](../configs/data/fineweb2-es-local.manifest.json). The fetcher uses PyArrow and requests. From the repository root on a checkout where the destination files do not exist:

```sh
mkdir -p data/raw/fineweb2-es-local
cp -n configs/data/fineweb2-es-local.manifest.json data/raw/fineweb2-es-local/manifest.json
.venv/bin/python scripts/fetch_fineweb2_es_local.py --output data/raw/fineweb2-es-local/documents.jsonl
```

With the data already present, run the fetcher without arguments to compare it against upstream. The fetcher verifies the ordered document IDs, texts and SHA-256. Historical checkpoints and MLflow runs are local artifacts. Transfer the run directories from the original machine if the exact trained weights or run history are needed.

## Tracking and cloud budget

Start the existing local MLflow UI from the project root:

```sh
uv run --locked mlflow ui --backend-store-uri sqlite:///runs/mlflow/tracking.db --host 127.0.0.1 --port 5001
```

Open [MLflow](http://127.0.0.1:5001). Smoke CLI tracking is enabled by setting `MLFLOW_TRACKING_URI`. The matched trial records its metrics in JSON under `outputs/reports/`.

The proposed paid-cloud ceiling is **USD 200 total**, including storage and any paid Colab use. Confirm the budget before the first paid launch. Benchmark after warmup, record the actual GPU and memory, measure tokens/s and use the quoted hourly rate to estimate the remaining run. Copy tokenizer and checkpoints to persistent storage. Use public or fictional inputs for cloud rehearsals unless personal-data use on that infrastructure has been agreed.
