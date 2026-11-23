# Reply Transformer

A Spanish-first course experiment in drafting a short message from conversation context and the writer’s intent. We train a causal transformer from random initialization, then compare supervision from a larger model with supervision from the writer’s own replies.

## Run the first experiment

The starter uses UTF-8 bytes, two causal attention blocks, tied input/output embeddings and a 256-byte training window. Every weight is trainable. The examples are fictional. Run from the repository root with Python 3.12 and uv.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
python train.py examples/public.txt runs/base.pt
python train.py examples/replies.jsonl runs/replies.pt --post-train-from runs/base.pt
```

The first command that runs the trainer learns next-byte prediction on independent lines. The second loads those weights and computes loss on the reply and end token. Supply JSONL with the same context, intent and reply fields for either supervision source. The trainer prints the last local loss and saves model weights. These tiny fixtures verify wiring. The in-memory loader and weights-only checkpoints are intended for short runs.

For a two-process smoke test (one process per GPU on CUDA, Gloo on CPU):

```sh
# On macOS, select the loopback interface for this single-host test.
if [ "$(uname -s)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29691 --nproc-per-node=2 train.py examples/public.txt runs/ddp.pt --steps 2
```

## Dataset and evaluation decisions

| Stage | First candidate | Experiment |
| --- | --- | --- |
| Pretraining | [FineWeb2 Spanish](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/main/data/spa_Latn) | Pin the revision, sample train shards and reserve test documents. Fit a Spanish subword tokenizer on training text. Retain ODC-BY database attribution and review source terms. |
| Conversational control | [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) | Select reviewed Spanish turns. Rebuild context from parent IDs and split by conversation tree. Dataset card lists Apache-2.0. |
| Teacher supervision | Fictional contexts with explicit intent and larger-model replies | Use a teacher whose terms allow training on generated outputs. Keep a generation manifest. [Sequence-level distillation](https://arxiv.org/abs/1606.07947) |
| Personal supervision | Consented, locally redacted WhatsApp episodes | Use the writer’s replies as targets. Hold out recent whole episodes before making training windows. Keep exports and personal checkpoints outside Git. [Related email personalization research](https://arxiv.org/abs/2407.10994) |

Branch both post-training experiments from the same base. Compare against the base and a few-example prompting baseline. On blinded held-out prompts, measure intent preservation, invented commitments, send-as-is rate and edit time. Report public Spanish validation loss separately.

## Cloud pilot and web delivery

1. Start with a proposed 14M-parameter decoder and 10M Spanish subword tokens. Measure a short run on one 24 GB GPU. Record peak memory, tokens/s and held-out loss. A second GPU is worthwhile if the measured speedup justifies the cost. Compare at the same global batch size and token count. [PyTorch launcher](https://docs.pytorch.org/docs/stable/elastic/run.html)
2. Before scaling, implement streaming token shards and resumable training checkpoints. Estimate hours as target tokens divided by measured aggregate tokens/s and 3,600. For illustration, two A10s for one hour cost about USD 2.20 for GPUs alone at the consulted rate. [Modal pricing](https://modal.com/pricing)
3. Serve an evaluated checkpoint behind a private inference endpoint. Start by timing CPU inference, then try a GPU worker if latency requires it. Mount versioned weights and tokenizer together. Host the form and authenticated server-side proxy on Vercel, with the inference credential in a server-only environment variable. Use a public-data checkpoint for the class demo and restrict access to any personal model. [Modal model storage](https://modal.com/docs/guide/model-weights) · [Vercel environment variables](https://vercel.com/docs/environment-variables)

The first milestone is a reproducible Spanish dataset sample, tokenizer and measured single-GPU training curve. Cloud training and deployment are planned.
