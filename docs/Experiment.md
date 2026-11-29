# Experiment guide

This is the experiment design and evaluation guide. See the [2026-11-28 handover](status/2026-11-28-handover.md) for the current state and next action, and the [investigation log](Investigation.md) for historical measurements.

## Run the first experiment

The starter uses UTF-8 bytes, two causal attention blocks, tied input/output embeddings and a 256-byte training window. PyTorch defines the model and checkpoint format. Single-process training on Apple silicon uses MLX on the Metal GPU automatically. Colab and Linux use PyTorch. Every weight is trainable. The examples are fictional. Run from the repository root with Python 3.12 and uv.

```sh
uv sync --locked
uv run train.py examples/public.txt runs/base.pt
uv run train.py examples/replies.jsonl runs/replies.pt --post-train-from runs/base.pt
```

The first command that runs the trainer learns next-byte prediction on independent lines. The second loads those weights and computes loss on the reply and end token. Supply JSONL with the same context, intent and reply fields for either supervision source. The trainer prints the last local loss and saves model weights. These tiny fixtures verify wiring. The in-memory loader and weights-only checkpoints are intended for short runs.

For the combined run and prediction report, use the [README commands](../README.md#run-the-fictional-prototype). The single-stage commands above remain available for existing workflows.

For a two-process smoke test (one process per GPU on CUDA, Gloo on CPU):

```sh
# On macOS, select the loopback interface for this single-host test.
if [ "$(uname -s)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
uv run torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29691 --nproc-per-node=2 train.py examples/public.txt runs/ddp.pt --steps 2
```

## Architecture and training objective

All scratch configurations use **decoder-only causal Transformers**. At each position, attention can read the current and earlier positions. At inference the model predicts one unit, appends it to the prompt, and repeats until the end token or length limit.

| Setting | Tested prototype | Tested Mac ablations (Steps 2–6) | Tested 11.5M Mac pilot (`v1`) | Step 8 RunPod target (`v2`) |
| --- | --- | --- | --- | --- |
| Prediction unit | UTF-8 bytes, 257 entries | `whole_word_bytes_v1` (2,048) & `byte_bpe_8k_v2` (8,192) | `whole_word_bytes_v1` (2,048) | **`byte_bpe_8k_v2` (8,192)** |
| Decoder blocks / width / attention heads | 2 / 64 / 4 | 4 / 256 / 8 | 6 / 384 / 6 | **6 / 384 / 6** |
| Feed-forward width | 256 | 1,024 | 1,536 | **1,536** |
| Context window | 256 bytes | 128 tokens | 256 tokens | **256 tokens** |
| Parameters (tied embeddings) | 132,928 | 3,716,608 (`v1`) · 5,289,472 (`v2`) | 11,532,288 | **13,891,584** |

**Pilot block design.** Add a learned position vector to each token embedding. Repeat six blocks. Each block first applies LayerNorm and causal self-attention (six heads of 64 features), then adds the result back to its input. The second stage applies LayerNorm and a feed-forward network (384 → 1,536 → GELU → 384), again adding the result back. Use zero dropout for the first pilot, matching the prototype. A final LayerNorm and the shared embedding matrix produce 2,048 next-token scores. The causal mask hides future positions during training.

**One learning step.** In the text “Nos vemos mañana”, the model sees the earlier pieces and predicts the next piece. The training text supplies the correct answer at every position. Cross-entropy measures the error, backpropagation computes gradients, and AdamW uses them to update the weights. At generation time the model feeds its own chosen piece back in and repeats.

During public pretraining, every next text unit is a target. During reply post-training, the model reads the conversation and writer intent as a prompt. Only the reply and its end token contribute to loss. The wider scratch model can train from a fresh initialization with the selected word-plus-byte tokenizer and its frozen ID map.

**Local smoke result.** MLX ran eight updates on two fictional public-text examples and eight on two fictional reply examples. Last training losses were 4.585 and 3.868 respectively. Both checkpoints loaded in PyTorch and produced finite predictions. These measurements verify the training path. Language quality and personalization still require held-out evaluation.

## Validation and success criteria

1. Apply the [split contract](DataContract.md#split-contract-for-the-planned-experiments). Keep the selected vocabulary fixed. Any future tokenizer fit must use training documents alone. Freeze a set of Spanish development prompts before the pilot and use seed 42 for seeded operations. Log the split manifest, tokenizer version, training configuration, checkpoint, decoding settings and seed.
2. Select scratch checkpoints by lowest development next-token loss, summed over target positions and divided by the number of target tokens. Report perplexity as the exponential of that loss. Compare token-level losses only within the same tokenization; use bits per original byte across tokenizers. Review fixed-prompt completions for coherent Spanish sentences. The pilot milestone is a reproducible 10M-token training curve, a measured resource budget and a documented decision on scaling.
3. Use writer development episodes to select the personalization checkpoint and decoding settings. Freeze these choices, baseline prompts and scoring instructions before opening final data. Evaluate each locked system once on the same final examples. Few-shot demonstrations must come from training episodes.
4. For each writer, compare the personalized model against its own starting checkpoint with matched prompts and decoding, then against a starting-checkpoint baseline supplied with a fixed set of example replies. Score one blinded pair per condition and episode using the procedure below.
5. Proposed practical success criterion per writer: the personalized drafts earn more voice wins than losses against their starting checkpoint, preserve intent at least as often, and introduce invented commitments no more often. Report send-as-is rate, edit time and the few-shot comparison alongside this decision. Publish counts and denominators, retain ties, and label small-sample results exploratory. Record a mixed or negative result if the criteria diverge.

## Dataset and evaluation decisions

| Stage | First candidate | Experiment |
| --- | --- | --- |
| Pretraining | [FineWeb2 Spanish](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/main/data/spa_Latn) | Pin the revision, sample train shards and reserve test documents. Reuse the frozen Spanish vocabulary, fitted on training text. Retain ODC-BY database attribution and review source terms. |
| Conversational control | [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) | Select reviewed Spanish turns. Rebuild context from parent IDs and split by conversation tree. Dataset card lists Apache-2.0. |
| Teacher supervision | Fictional contexts with explicit intent and larger-model replies | Use a teacher whose terms allow training on generated outputs. Keep a generation manifest. [Sequence-level distillation](https://arxiv.org/abs/1606.07947) |
| Personal supervision | Consented, locally redacted WhatsApp episodes | Use the writer’s replies as targets. Hold out recent whole episodes before making training windows. Keep exports and personal checkpoints outside Git. [Related email personalization research](https://arxiv.org/abs/2407.10994) |

### Comparison with the original research plan

The architecture, public Spanish source and wider 10M-token pilot follow the original plan. The local 3.72M-parameter experiments are complete; the wider pilot and RunPod training remain proposed. A pretrained fallback is proposed separately. The original research question compares the effects of different post-training signals on the edits a writer must make. Preserve that comparison even if the fallback becomes necessary. [Original Notion plan](https://app.notion.com/p/4215a545236281c193a9db1ff35e9538)

For any new tokenizer fit, inspect sampled training documents for Spanish content, boilerplate and duplication; retain source revision, IDs, seed, exclusions, counts and exact-text round-trip checks. Follow the selected word-plus-byte tokenizer and ID map for continued local training. Before booking the wider pilot, choose effective tokens per optimizer update, learning-rate schedule, precision, validation interval and checkpoint interval from a short local or CUDA trial. Verify reload of optimizer state, random state and data cursor. Record actual training tokens, development loss, GPU throughput after warmup and peak memory.

After pretraining, save one common starting checkpoint. Compare the base, teacher-only training on fictional scenarios, and personal-only training on consented replies. Add teacher-then-personal if enough data are available. Match supervised reply-token budgets between the single-source arms and report unique examples and repeats. Include few-example prompting and, on fictional prompts, a larger model given fictional style examples as a quality reference. Aim for the original 50 blinded held-out scenarios if the inventory supports it. Report actual counts by writer, invented facts and edit time alongside voice judgments. Check for near-copies of training replies locally before serving personal weights.

**Optional later experiment.** Begin with sequence-level distillation: a teacher writes a reply to a fictional context and explicit intent, and the student learns from the reviewed reply text. A separate experiment could add a task in which the student predicts a short teacher annotation of the constraints, such as “decline today and leave tomorrow open.” Compare against reply-only supervision with the same scenarios and report both reply and auxiliary token budgets. At inference request only the draft. This adapts a rationale-supervision method studied on reasoning benchmarks. Its benefit for Spanish messages is an open question. Google Cloud documents managed tuning for specified open-model students. For our custom decoder we can train directly on reviewed teacher outputs using the project's own trainer. [Google Research](https://research.google/blog/distilling-step-by-step-outperforming-larger-language-models-with-less-training-data-and-smaller-model-sizes/) · [Google Cloud tuning guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/open-model-tuning)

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

1. Start with the proposed 11.53M-parameter decoder and 10M Spanish training tokens with the selected tokenizer. Measure a short run on one 24 GB GPU. Record peak memory, tokens/s and held-out loss. A second GPU is worthwhile if the measured speedup justifies the cost. Compare at the same global batch size and token count. [PyTorch launcher](https://docs.pytorch.org/docs/stable/elastic/run.html)
2. Before scaling, implement streaming token shards and resumable training checkpoints. Use the [environment and budget plan](Environment.md) for the RunPod benchmark and cost estimate.
3. Serve an evaluated checkpoint behind a private inference endpoint. Start by timing CPU inference, then try a GPU worker if latency requires it. Mount versioned weights and tokenizer together. Host the form and authenticated server-side proxy on Vercel, with the inference credential in a server-only environment variable. Use a public-data checkpoint for the class demo and restrict access to any personal model. [Modal model storage](https://modal.com/docs/guide/model-weights) · [Vercel environment variables](https://vercel.com/docs/environment-variables)

The reproducible local sample, tokenizer and training curve are recorded in the investigation log. A measured wider cloud run and deployment remain planned.

## Individual-scale scratch training

For a laptop experiment, keep a fixed text corpus, document split, and decoding procedure. Measure whether the model gains anything from longer context by comparing it with a next-byte baseline that sees only the last byte. Save generated text alongside held-out loss. These choices are informed by three public, author-maintained experiments.

| Project | Evidence and limits | Application here |
| --- | --- | --- |
| [nanoGPT’s character-level Shakespeare recipe](https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py) | The repository supplies a reduced configuration for debugging on a MacBook and evaluates a small autoregressive LM. Shakespeare has a narrow domain. | Start with a small decoder, fixed prompts, and a validation curve before spending on GPUs. |
| [Independent Apple Silicon reproduction](https://github.com/nktkt/nanogpt-shakespeare-char) | The author reports character-level validation loss falling from 4.28 to 1.45 on Tiny Shakespeare. This is a self-reported experiment on different text and a different alphabet. | A laptop can test language learning beyond memorizing two prompts. Use our own Spanish held-out measurements as the reference. |
| [llama2.c vocabulary experiments](https://github.com/karpathy/llama2.c) | On narrow-domain English TinyStories the author reports a custom 4,096-token vocabulary giving similar sequence lengths to a general 32,000-token vocabulary. The main storyteller training used four A100s. | Borrow the tokenizer comparison. Estimate training resources from our own Mac measurements. |

### Tokenizer decision

The Step 5 matched-compute re-check ([Investigation log](Investigation.md#2026-11-28--step-5-matched-compute-tokenizer-re-check--freeze-v2-byte_bpe_8k)) reversed the earlier `whole_word_bytes_v1` choice and froze **`byte_bpe_8k_v2`** (8,192 entries, [`configs/tokenizers/byte_bpe_8k_v2.json`](../configs/tokenizers/byte_bpe_8k_v2.json), SHA-256 `247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f`). At matched updates (6,104 steps / 25M tokens), `byte_bpe_8k_v2` lowered FineWeb2 dev loss by **-0.0973 bits/byte** (`1.7273` vs `1.8246`), beat both 2k candidates at matched wall-clock time, and raised WhatsApp 256-token context fit (+24 intent margin) from **40.4% → 60.1%**. At width 384, switching from 2,048 to 8,192 tied embeddings brings the 6-block pilot from 11,532,288 to **13,891,584 parameters**. [Educational BPE implementation](https://github.com/karpathy/minbpe)

### Local Spanish benchmark

The historical 100-document byte benchmark is reproducible with `uv run python scripts/local_spanish_trial.py` and is described in the [investigation log](Investigation.md#experiment-settings-and-historical-evidence). The subsequent 8,000-document experiments use a different tokenizer, split and measurement protocol. Do not compare their token-level losses directly. [Interactive architecture guide](architecture.html)
