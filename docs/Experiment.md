# Experiment guide

## Run the first experiment

The starter uses UTF-8 bytes, two causal attention blocks, tied input/output embeddings and a 256-byte training window. PyTorch defines the model and checkpoint format. Single-process training on Apple silicon uses MLX on the Metal GPU automatically. Colab and Linux use PyTorch. Every weight is trainable. The examples are fictional. Run from the repository root with Python 3.12 and uv.

```sh
uv sync --locked
uv run train.py examples/public.txt runs/base.pt
uv run train.py examples/replies.jsonl runs/replies.pt --post-train-from runs/base.pt
```

The first command that runs the trainer learns next-byte prediction on independent lines. The second loads those weights and computes loss on the reply and end token. Supply JSONL with the same context, intent and reply fields for either supervision source. The trainer prints the last local loss and saves model weights. These tiny fixtures verify wiring. The in-memory loader and weights-only checkpoints are intended for short runs.

For a two-process smoke test (one process per GPU on CUDA, Gloo on CPU):

```sh
# On macOS, select the loopback interface for this single-host test.
if [ "$(uname -s)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
uv run torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29691 --nproc-per-node=2 train.py examples/public.txt runs/ddp.pt --steps 2
```

## Dataset and evaluation decisions

| Stage | First candidate | Experiment |
| --- | --- | --- |
| Pretraining | [FineWeb2 Spanish](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/main/data/spa_Latn) | Pin the revision, sample train shards and reserve test documents. Fit a Spanish subword tokenizer on training text. Retain ODC-BY database attribution and review source terms. |
| Conversational control | [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) | Select reviewed Spanish turns. Rebuild context from parent IDs and split by conversation tree. Dataset card lists Apache-2.0. |
| Teacher supervision | Fictional contexts with explicit intent and larger-model replies | Use a teacher whose terms allow training on generated outputs. Keep a generation manifest. [Sequence-level distillation](https://arxiv.org/abs/1606.07947) |
| Personal supervision | Consented, locally redacted WhatsApp episodes | Use the writer’s replies as targets. Hold out recent whole episodes before making training windows. Keep exports and personal checkpoints outside Git. [Related email personalization research](https://arxiv.org/abs/2407.10994) |

Branch both post-training experiments from the same base. Compare against the base and a few-example prompting baseline. On blinded held-out prompts, measure intent preservation, invented commitments, send-as-is rate and edit time. Report public Spanish validation loss separately.

## Testing the writer’s voice

For each held-out episode, show the writer the context, intent and two drafts in random order. Hide the model labels and the original reply. Ask which sounds more like something they would write, allowing a tie. Compare the personalized model with its own starting checkpoint using identical prompts, decoding settings and few-shot examples from training. Report wins, ties and losses alongside intent preservation and send-as-is rate. If several writers participate, train and score each writer separately. Use a development split for model selection and reserve the final episodes for the blind comparison.

## Fallback if scratch pretraining falls short

At the end of the public-text pilot, inspect completions on fixed Spanish development prompts and compare projected training time with the remaining course GPU budget. Switch if the model still fails to form coherent Spanish sentences and another pretraining run will not fit. Keep the scratch results. The fallback answers whether personal post-training adds a recognizable voice when Spanish language ability is already present.

| Pretrained base | Why try it |
| --- | --- |
| [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | First pilot. A compact multilingual base with Spanish support and an Apache-2.0 license. It sits between the other candidates in size. |
| [Salamandra-2B](https://huggingface.co/BSC-LT/salamandra-2b) | Spanish-focused comparison. The developers doubled the sampling weight of Spanish, bringing it to 16.12% of the pretraining mix. Test whether that carries over to informal messages. Apache-2.0. |
| [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B) | Smallest candidate if GPU memory or training time limits the pilot. Spanish is an officially supported language. Access requires accepting Meta’s Llama 3.2 terms. |

Start with a short LoRA pilot on one Colab GPU. Load the released weights and matching tokenizer in a separate training path. The starter’s byte-level checkpoint loader only supports the scratch architecture. Reuse the same context, intent, reply targets and episode splits, and mask the prompt in the training loss. Measure peak memory and time per training example before committing to a full run. Choose among feasible candidates on the development split using intent preservation and writer preference.

## Cloud pilot and web delivery

1. Start with a proposed 14M-parameter decoder and 10M Spanish subword tokens. Measure a short run on one 24 GB GPU. Record peak memory, tokens/s and held-out loss. A second GPU is worthwhile if the measured speedup justifies the cost. Compare at the same global batch size and token count. [PyTorch launcher](https://docs.pytorch.org/docs/stable/elastic/run.html)
2. Before scaling, implement streaming token shards and resumable training checkpoints. Estimate hours as target tokens divided by measured aggregate tokens/s and 3,600. For illustration, two A10s for one hour cost about USD 2.20 for GPUs alone at the consulted rate. [Modal pricing](https://modal.com/pricing)
3. Serve an evaluated checkpoint behind a private inference endpoint. Start by timing CPU inference, then try a GPU worker if latency requires it. Mount versioned weights and tokenizer together. Host the form and authenticated server-side proxy on Vercel, with the inference credential in a server-only environment variable. Use a public-data checkpoint for the class demo and restrict access to any personal model. [Modal model storage](https://modal.com/docs/guide/model-weights) · [Vercel environment variables](https://vercel.com/docs/environment-variables)

The first milestone is a reproducible Spanish dataset sample, tokenizer and measured single-GPU training curve. Cloud training and deployment are planned.
