# Brief 1 · Reply Transformer Overview, Architecture & Privacy Firewall

## 1. What This Project Is Trying to Prove
**Reply Transformer** is an end-to-end research and engineering project answering a strict question:

> *Given a Spanish WhatsApp-style conversation and optional writer intent, can a compact **176.2M-parameter causal language model trained completely from random weights** draft natural replies in **Kenji's exact voice** — **without Retrieval-Augmented Generation (RAG)** at inference time?*

Most practical assistant apps inject external user memories into prompts via RAG or wrap a large commercial model. This project deliberately does the opposite to isolate what small-scale pretraining plus clean post-training can bake **directly into neural weights**:
1. **From-Scratch Main Experiment (`176.2M` parameters):** Every weight begins randomly initialized, learns Spanish from public text on RunPod, and then adapts locally on personal WhatsApp conversations + synthetic NO-RAG persona dialogues.
2. **NO-RAG Personal Grounding:** At inference time, there is no database lookup and no `<FACTS>` block. Both conversational rhythm (bubbles, casual Mexican Spanish, omitted inverted punctuation, `hahaha`) and personal identity must come from the parameters themselves.
3. **Final Pretrained Benchmark (`Qwen2.5-1.5B` LoRA):** Fine-tuning an off-the-shelf `1.5B` pretrained model stays strictly deferred as the **final controlled comparison** on identical held-out and sealed test splits once scratch mid-training and post-training finish.

---

## 2. Two-Track Architecture & The Strict Privacy Firewall
A foundational constraint governs every file and GPU minute in the repository: **no private WhatsApp message, contact identifier, or personal Obsidian excerpt may ever leave the owner's MacBook Pro.**

- **Cloud Track (`1× NVIDIA L40S`, 48 GB VRAM on RunPod):**
  - Sees **only public Spanish datasets** (`FineWeb2-HQ ES`, `Wikipedia ES`, `OASST1/2 ES`, and in Step 5 `ChatSubs ES`, `MADLAD-400 es-419`, `WildChat LatAm ES`).
  - Produces public frozen weights (`model.pt`, verified by SHA-256) that cross down onto the local machine.
- **Local Track (Apple M4 MacBook Pro, 16 GB unified memory, MPS BF16 + gradient checkpointing):**
  - Holds `private/` (`0o700`/`0o600`, Git-ignored), private WhatsApp preprocessing (`step9-v2` → `step9-v3_1`), NO-RAG synthetic persona dialogues (`persona-synth-v2`), preference pairs, and final SFT/DPO runs.
  - Also hosts the **Inference Playground UI track** (`backend/` FastAPI + `web/` Next.js 16) for side-by-side checkpoint inspection on CPU/MPS.

---

## 3. Model & Tokenizer Design

### 3.1 Lossless Tokenizer: `byte_bpe_8k_v2`
- **File:** `configs/tokenizers/byte_bpe_8k_v2.json` (`SHA-256 247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f`).
- **Design:** `8,192` tokens total (`BOS = 0`, `EOS = 1`, byte fallback + Spanish BPE merges).
- **Why 8K instead of 32K or 50K?**
  - **Parameter budget efficiency:** Tied input/output embeddings consume only `8,192 × 768 = 6,291,456` parameters (`3.57%` of the `176.2M` model), leaving `96.4%` of parameters inside Transformer reasoning blocks (vs. `38.6M` wasted in a `50K` table).
  - **100% lossless round-trip:** Preserves Spanish diacritics (`qué`, `mañana`), elongated laughter (`hahaha`, `jajaja`), informal typos, emojis, and `
` bubble separators without a single `<UNK>` token.
  - **Measured compression:** `3.820` UTF-8 bytes/token on formal web Spanish and `2.409` bytes/token on casual WhatsApp Spanish.

### 3.2 Decoder Architecture: `ModernDecoder` (`176,198,400` Params)
Implemented in `src/reply_transformer/modern_decoder.py` (LLaMA-style causal decoder):

| Hyperparameter | Value | Engineering Purpose |
| --- | --- | --- |
| **Layers (`layers`)** | `24` | Deep enough for multi-step phrasing and register switching |
| **Width (`width`)** | `768` | Balanced representational capacity (`64` dims per head) |
| **Attention Heads (`heads`)** | `12` | Multi-Head Attention with causal Flash SDPA (`F.scaled_dot_product_attention`) |
| **Context Window (`context`)** | `1,024` | Extending `256 → 1,024` raised private WhatsApp episode fit by **`+28.32 pp`** (`60.13% → 88.45%`) |
| **Positional Encoding** | **RoPE** (`θ = 10,000.0`) | Relative rotary embeddings computed in FP32 for BF16 precision |
| **Normalization** | **Pre-RMSNorm** (`eps = 1e-6`) | Variance normalized in FP32 prior to attention and MLP blocks |
| **MLP (`ff_width`)** | **SwiGLU** (`2,048`) | Fused `gate_up_proj (768 → 4,096)` + `F.silu(gate) * up` + `down_proj` |
| **Embeddings** | Tied `8,192 × 768` | Shares input token table with output LM head (`6,291,456` params) |

---

## 4. Plain-English Glossary for Understanding Every Metric in This Notebook
- **BPB (`dev_bits_per_utf8_byte`, lower is better):** Tokenizer-agnostic compression metric measuring average bits needed per UTF-8 character. Because different tokenizers split words differently, raw token perplexity isn't comparable across tokenizers—BPB is. Lower BPB = better prediction of unseen Spanish.
- **WSD Schedule (Warmup–Stable–Decay):** Learning rate linearly warms up, holds a high constant plateau for `80%–90%` of training to learn broad features cleanly, then decays via cosine schedule while shifting the data mix toward target domains (`OASST1/2`, subtitles). It lets us save checkpoints at any point cleanly and launch continued mid-training smoothly.
- **Prompt/Reply SFT Masking (`-100`):** During local fine-tuning on `<CONTEXT> ... <INTENT> ... <REPLY> ... <EOS>`, loss on prompt tokens is masked to `-100` so gradients **only** teach the model what Kenji writes after `<REPLY>` and when to emit `EOS` to stop talking.
- **DPO + NLL (`dpo_nll`):** Direct Preference Optimization teaches the model to assign higher probability ratio (relative to the SFT reference model) to a clean chosen reply than a flawed rejected reply, while a `0.5 × NLL` anchor keeps likelihood anchored so language quality doesn't drift.
- **Best-of-8 (`pass@1` vs `pass@8`):** Generating `8` random seeds per prompt separates two distinct failure causes:
  - *If `pass@8` is much higher than `pass@1`*, the model already knows good answers—it just picks bad seeds sometimes (**ranking / calibration problem**, fixable by DPO).
  - *If many prompts fail 0/8 times (`40%` unreachable)*, the base model simply lacks the underlying conversational knowledge (**pretraining domain ceiling**, which motivates Step 5/6!).
