# Reply Transformer — Comprehensive Project & Engineering Guide

> **Audience:** Project owner & contributors resuming or evaluating the scratch Spanish reply transformer.  
> **Scope & Privacy:** Public technical documentation only. Contains aggregate counts, hyperparameters, architecture specs, and benchmark metrics — **zero private WhatsApp messages, contact names, or PII**.

---

## 1. Project Objective & Core Philosophy

**Goal:** Train a small Spanish causal language model **from random weights (from scratch)** that talks and responds like **Kenji** in multi-bubble WhatsApp-style conversations — **without relying on Retrieval-Augmented Generation (RAG)** at inference time.

- **Why not RAG?** RAG can inject personal facts into a prompt at inference time, which is useful in production apps, but the research objective of this project is to see how far **from-scratch pretraining + personal/persona post-training** can internalize voice, phrasing, conversational rhythm, and personal identity directly into the model's weights.
- **Role of Pretrained Models:** Fine-tuning an existing pretrained model (`Qwen2.5-1.5B` LoRA) stays strictly as the **final comparison / fallback experiment** on identical held-out evaluation splits.
- **UI Track Separation:** The FastAPI backend (`backend/`) and Next.js frontend (`web/`) are maintained independently on the UI track and read existing checkpoints via `backend/engine.py`.

---

## 2. Model Architecture & Tokenization

### 2.1 Decoder Architecture (`src/reply_transformer/modern_decoder.py`)

The production scratch model (`ModernDecoder`, config [`configs/runpod_176m_4b.json`](../configs/runpod_176m_4b.json)) uses a modern LLaMA-style causal decoder design:

| Component | Setting | Notes |
| --- | --- | --- |
| **Total Parameters** | **176,198,400** (~176.2M) | `6,291,456` tied embeddings + `24 × 7,079,424` blocks + `768` final RMSNorm |
| **Layers (`layers`)** | `24` | Residual decoder blocks with pre-norm |
| **Model Width (`width`)** | `768` | Hidden dimension `d_model` |
| **Attention (`heads`)** | `12` MHA heads | `head_dim = 64`, bias-free fused QKV projection + `o_proj`, causal Flash SDPA |
| **Positional Encoding** | **RoPE** (`θ = 10,000.0`) | Applied in FP32 to Q/K; native context window **`1,024` tokens** |
| **Normalization** | **Pre-RMSNorm** (`eps = 1e-6`) | FP32 variance accumulation for BF16 stability |
| **MLP (`ff_width`)** | **SwiGLU** (`2,048`) | Bias-free `gate_up_proj (768 → 4,096)` + `F.silu(gate) * up` + `down_proj` |
| **Embeddings** | Tied input/output | `8,192 × 768` (`6,291,456` params) |

Why this shape won over the earlier Mac prototypes (`10L·d384` 21M and `16L·d512` 54.8M):
- In the 100M-token Mac screening runs, scaling width & depth (`16L·d512`) beat deeper-narrow (`16L·d384`) and baseline (`10L·d384`) on **every** held-out metric (`1.3809` vs `1.4138` / `1.4295` web BPB).
- Extending context from `256 → 1,024` captured **+28.32 percentage points** of private WhatsApp conversation fit (`60.13% → 88.45%` across 8,872 candidate examples).

### 2.2 Frozen Tokenizer (`configs/tokenizers/byte_bpe_8k_v2.json`)

- **Vocabulary:** `8,192` entries (`BOS = 0`, `EOS = 1`, byte fallback + learned Spanish BPE merges).
- **SHA-256:** `247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f`.
- **Properties:** **100% lossless UTF-8 round-trip** — preserves Spanish accents, informal typos, stretched laughs (`jajajaja` / `hahaha`), emoji, and multi-bubble `\n` boundaries without `<UNK>` tokens.
- **Compression vs. parameter cost:** At `d_model = 768`, `8,192` tied embeddings cost only `6.29M` params (`3.6%` of the model) vs. `25.17M` for `32K` or `38.6M` for `50K` GPT-2 vocabularies, while yielding `3.820` bytes/token on web Spanish and `2.409` bytes/token on WhatsApp Spanish.

---

## 3. Pre-training vs. Post-training Strategy

### 3.1 Stage Comparison Overview

| Dimension | Step 8: Pre-training (RunPod) | Step 9: Post-training (Local Mac M4) |
| --- | --- | --- |
| **Objective** | Next-token prediction over **all** text tokens | Masked SFT: loss **only** on `<REPLY>` tokens + `EOS` (`prompt` masked `-100`) |
| **Data Privacy** | **100% public** Spanish corpora | **Strictly local** private WhatsApp + curated synthetic persona |
| **Token Volume** | `4,000,000,000` tokens (`61,036` updates) | ~`50K–150K` reply tokens per epoch |
| **Format** | Raw web articles, encyclopedias, public QA threads | `<CONTEXT>\n<CONTACT>/<WRITER>\n...\n<INTENT>\n...\n<REPLY>\n...<EOS>` |
| **Hardware** | `1× NVIDIA L40S` (48 GB VRAM) | Apple M4 MacBook Pro (16 GB unified memory, MPS BF16 + grad checkpointing) |

---

### 3.2 Step 8 Pre-training Report (`runpod-176m-4b-es-v1`)

All numbers below come directly from [`outputs/reports/runpod-176m-4b-es-v1/results.json`](../outputs/reports/runpod-176m-4b-es-v1/results.json), [`benchmark.json`](../outputs/reports/runpod-176m-4b-es-v1/benchmark.json), and [`private/reports/runpod-176m-4b-es-v1_private_eval.json`](../private/reports/runpod-176m-4b-es-v1_private_eval.json).

#### GPU, Throughput, Runtime & Cost
- **GPU Used:** **1× NVIDIA L40S (48 GB)** (`compiled=true`, `bf16=true` autocast with FP32 master weights).
- **Benchmark Gate:** `66,819.4 tok/s` sustained (`9,572.2 MiB` peak allocated VRAM / `9,706.0 MiB` reserved), **$1.10/hr** benchmark rate → **$4.573 per billion tokens**.
- **Actual Training Run (`4.0B tokens`):**
  - **Total Updates:** `61,036` updates × `65,536` tokens/update (`micro_batch = 8`, `ctx = 1,024`, `grad_accum = 8`).
  - **Active Train Time:** `63,061.14 s` (**17.52 hours**).
  - **Total Wall Time (incl. evals & checkpointing):** `64,373.83 s` (**17.88 hours**).
  - **Estimated Compute Cost at $1.10/hr:** **~$19.67** (well under the $48 training ceiling; leaves ~$35 remaining RunPod balance).

#### Pre-training Data & Exact Epochs ("How many epochs did we run?")
Because pre-training used a **4-source weighted token stream** (`4.0B` total tokens drawn across datasets of very different sizes), each source saw a different number of epochs/passes:

| Corpus Source | Unique Tokens Available | Stage 1 Target (3.6B) | Stage 2 Cooldown Target (0.4B) | Actual Tokens Drawn | **Actual Epochs (Passes)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fineweb2_hq_es` (Top-10% Spanish web) | `3,740,000,127` | `3,420,000,000` | `320,000,000` | `3,740,170,240` | **1.0000×** |
| `wiki_es` (Spanish Wikipedia) | `511,813,198` | `176,000,000` | `68,000,000` | `243,827,712` | **0.4764×** |
| `oasst1_es` (OpenAssistant 1 ES) | `3,809,706` | `1,694,952` | `5,084,856` | `6,867,968` | **1.8028×** (`max 2.0`) |
| `oasst2_es` (OpenAssistant 2 ES) | `5,181,123` | `2,305,048` | `6,915,144` | `9,189,376` | **1.7736×** (`max 2.0`) |
| **Total Pre-training** | **`4,260,804,154`** | **`3,600,000,000`** | **`400,000,000`** | **`4,000,055,296`** | **`0.94×` avg (~22.7 tok/param)** |

#### Pre-training Optimization & WSD Learning-Rate Curve
- **Optimizer:** Fused `AdamW` (`peak_lr = 3e-4`, `min_lr = 3e-5`, `β = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.1` on 2D weights, gradient clip `1.0`).
- **WSD Schedule (Warmup–Stable–Decay):**
  1. **Warmup:** Linear `0 → 3e-4` over `1,000` steps (`65.5M` tokens).
  2. **Stable Plateau:** Constant `3e-4` from `65.5M → 3.60B` tokens (`90%` of run).
  3. **Cosine Cooldown:** Cosine decay `3e-4 → 3e-5` over final `400M` tokens (`3.60B → 4.00B`), while upweighting OASST1/2 ES + Wikipedia.

#### Pre-training Milestone Learning Curve (Lower BPB is Better)

| Step | Tokens Seen | LR | Web 256 BPB | OASST 256 BPB | Web 1024 BPB | OASST 1024 BPB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `15,259` | `1.00B` | `3.0e-4` | `1.1776` | `0.9112` | `1.1239` | `0.8491` |
| `30,518` | `2.00B` | `3.0e-4` | `1.1373` | `0.8699` | `1.0824` | `0.8078` |
| `54,932` | `3.60B` | `3.0e-4` | `1.1138` | `0.8447` | `1.0577` | `0.7813` |
| **`61,036`** | **`4.00B`** | **`3.0e-5`** | **`1.0701`** | **`0.7594`** | **`1.0143`** | **`0.7024`** |

- **Private WhatsApp Dev Evaluation (326 episodes, zero-shot base):** `1.9864` BPB (`ctx=256`), `1.9021` BPB (`ctx=1,024`).
- **Why Step 8 remained Unpromoted:** On the 4 fixed Spanish prompts, the base checkpoint passed `2/4` with sampling and `0/4` with greedy decoding (gate required `≥ 3/4`), and `2/24` on blinded coherence prompts. Notice why: `99.6%` of the 4.0B tokens were formal web articles / encyclopedias (`FineWeb2-HQ` + `Wikipedia`), and only `0.4%` (`16M` tokens) were formal AI-assistant dialogues (`OASST1/2`). At `22.7 tokens/param`, the base model learned Spanish grammar well (`1.01` web BPB) but still struggles with multi-turn conversational grounding and short casual Mexican dialogue.

---

### 3.3 Why Post-Training Was Not Talking Like Kenji (Root-Cause Diagnosis)

Auditing the Step 9 v1, v2, and `persona-synth-v1` artifacts revealed **five concrete data & optimization bottlenecks**:

1. **Severe WhatsApp Noise & Broken Contexts (even after v2):**
   - `v1` had Japanese WhatsApp locale boilerplate (`画像は含まれていません`, `スタンプは含まれていません`) in ~74% of records.
   - `v2` removed Japanese boilerplate bubbles and JP-script turns, leaving `3,844` train examples — **but our audit of `step9-v2/train_1024.jsonl` showed:**
     - **639 / 3,844 (16.6%)** of train rows still contained `[REDACTED_URL]`, `[REDACTED_PHONE]`, or `[REDACTED_EMAIL]` (e.g., `"[redacted_url]"` was the **#7 most frequent exact reply**!). The model learned to reply with placeholder strings or respond to missing links!
     - **624 / 3,844 (16.2%)** were `≤ 2`-word minimal fillers (`gracias`, `vava`, `órale`, `si we`, `si`, `voy`) and **985 (25.6%)** were `≤ 3` words — teaching the `176M` model that short low-information generic answers minimize cross-entropy.
     - **Broken media triggers:** If a contact sent `"mira"` + `[image omitted]`, `v2` dropped only the `[image omitted]` bubble and left `"mira"` as a broken prompt without its image!
     - **48-hour session bleed:** Grouping messages across `48`-hour windows merged unrelated conversations from different days into a single `<CONTEXT>`, causing topic drift.
2. **RAG Mismatch (`<FACTS>` in `persona-synth-v1` vs. No-RAG Inference):**
   - `persona-synth-v1` only had `155` train scenarios derived from `14` stiffly phrased facts, and injected `<FACTS>\n...` into the prompt. When tested **without** `<FACTS>` (no RAG), the model had never been trained to answer identity/preference questions from its own weights!
3. **Undertrained Post-training Epochs:**
   - Due to a 30–45 minute wall-clock cap and per-sample `torch.mps.empty_cache()` slowdowns on Mac M4, `whatsapp_v2` only ran **113 updates** (`1,808` of `3,844` examples = **0.47 epochs**), and `mixed_v1` only ran **169 updates** (`2,704` of `4,464` examples = **0.61 epochs**).
4. **Data Imbalance in `mixed_v1`:**
   - Even with 4× upsampling of synthetic data (`620` synthetic rows vs `3,844` WhatsApp rows), noisy WhatsApp rows still dominated the gradient updates.
5. **176.2M From-Scratch Base Ceiling:**
   - Pretraining had `0.4%` dialogue and `0%` casual Mexican texting. Without casual dialogue mid-training, SFT has to teach both conversational reasoning *and* Kenji's voice simultaneously.

---

## 4. Roadmap for the Remaining $35 RunPod Budget (Continued Pretraining / Mid-Training)

**Question:** *Can we grab the frozen weights (`outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt`) and continue training or add more data using the $35 remaining RunPod balance?*

**Yes — 100% possible and standard practice (Continued Pretraining / Stage-2 Mid-Training).**
- **Checkpoint Integrity:** `outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt` (`696 MB`) plus `trainer_state.json` (with full optimizer/curriculum resume support in [`scripts/train_runpod_cuda.py`](../scripts/train_runpod_cuda.py)) can be loaded directly to resume pretraining or launch a new **Mid-Training** curriculum.
- **What $35 Buys on RunPod:**
  - At the measured `1× NVIDIA L40S` benchmark rate (`$1.10/hr`, `66,819 tok/s`, **`$4.573 / 1B tokens`**), `$35` buys roughly **~6.0B–7.5B tokens** of additional compute (accounting for pod startup, shard staging, and eval overhead).
- **Recommended Strategy (Do NOT waste RunPod budget on unverified data):**
  1. **Phase A (Local M4, $0 — Done in Step 9 v3):** Fix WhatsApp cleaning (`step9-v3`), build No-RAG `persona-synth-v2` (Codex Astra + Sol + Terra + Luna), and train a full multi-epoch SFT run locally on M4 to separate **data quality gains** from **base model capacity limits**.
  2. **Phase B (RunPod Mid-Training, ~$15–$25 of the $35 budget — Only if base coherence still bottlenecks):**
     - **Privacy Rule:** **NEVER** upload private WhatsApp chats to RunPod. Keep all personal chats strictly on the Mac.
     - Start from the frozen `4B` weights with a fresh lower-LR WSD schedule (`peak_lr = 1.5e-4 → 1.5e-5`, ~`2B–4B` tokens, cost `~$9–$19`).
     - Shift the public data mix heavily away from formal encyclopedias toward **public conversational Spanish, movie/podcast transcripts, casual Mexican/Latin-American Spanish forums, and large-scale public synthetic Mexican dialogues** (e.g., 50% FineWeb2-HQ conversational/blog subset + 30% public Spanish subtitles/transcripts/dialogues + 20% synthetic public Mexican multi-turn chats), plus **replay** of `FineWeb2-HQ` to prevent forgetting.
  3. **Phase C (Local M4 SFT, $0):** Take the upgraded mid-trained RunPod checkpoint back to the Mac and re-run local Step 9 v3 SFT on `WhatsApp v3 + Persona-Synth v2` (No-RAG).

---

## 5. Repository & Artifact Map

| Path | Purpose | Ownership / Notes |
| --- | --- | --- |
| `src/reply_transformer/modern_decoder.py` | `ModernDecoder` (176.2M RoPE + SwiGLU + Pre-RMSNorm + Flash SDPA) | Core model architecture |
| `src/reply_transformer/tokenization.py` | `ByteBPE` loader & exact round-trip encoder/decoder | Core tokenizer |
| `configs/runpod_176m_4b.json` | 176.2M 4B WSD pretraining config | Step 8 RunPod config |
| `configs/tokenizers/byte_bpe_8k_v2.json` | Frozen 8,192-entry Spanish byte-BPE tokenizer | Frozen across Step 8 & 9 |
| `scripts/train_runpod_cuda.py` | CUDA BF16 WSD pretraining & resume script | RunPod Step 8 runner |
| `outputs/models/runpod-176m-4b-es-v1/` | Frozen 4B-token Spanish base weights (`best/model.pt`) | **Frozen baseline — never overwrite** |
| `outputs/reports/runpod-176m-4b-es-v1/` | Step 8 `results.json`, `benchmark.json`, blind coherence | Public Step 8 metrics |
| `scripts/preprocess_step9_pilot_v2.py` | Superseded v2 WhatsApp preprocessor | Kept intact for `step9-v2` |
| `scripts/preprocess_step9_pilot_v3.py` | High-signal v3 WhatsApp preprocessor (sub-sessions, no-redaction, media-clean) | Step 9 v3 clean data |
| `scripts/run_persona_synth_v2_codex.py` | Codex multi-model (`Astra`/`Sol`/`Terra`/`Luna`) No-RAG generator & reviewer | Step 9 v3 synthetic pipeline |
| `scripts/train_step9_v3.py` | Fast batched MPS BF16 SFT trainer (dual WhatsApp+Synth dev selection) | Step 9 v3 local trainer |
| `private/` | Local-only WhatsApp exports, manifests, `step9-v2`, `step9-v3`, `persona-synth-v1/v2` | Git-ignored (`0o700`/`0o600`) |
| `backend/` & `web/` | FastAPI + Pydantic v2 inference API (`GET /api/health`, `POST /api/chat`, `POST /api/compare`) & Next.js 16 TypeScript playground (`/`, `/architecture`) | **UI track — verified Dec 2, do not interfere** |
| `docs/status/2026-12-03-handover.md` | Latest session handover (Step 8 RunPod + Step 9 v3 + next decisions) | [Dec 3 handover](status/2026-12-03-handover.md) |
| `docs/experiments.html` | Interactive HTML ledger of all runs through Step 9 v3 | [Experiments ledger](experiments.html#persona-synth-v2) |
| `docs/Investigation.md` & `docs/Experiment.md` | Full historical Mac ablation log & protocol | Historical record |

---

## 6. Step 9 v3 & Persona-Synth v2 Results (Measured)

### 6.1 WhatsApp v3 Cleaning & Anonymized Voice Profile (`private/reply-pilot/step9-v3/`)

Auditing `step9-v2` (train split only, `holdout_groups_seen = 0`) surfaced four major artifacts: **841** broken partial/full media triggers, **1,866** intra-group gaps `> 3 h` inside 48-hour episodes, **639** train rows containing `[REDACTED_*]` placeholders (`58` inside replies, `66` inside final triggers), and **624** `≤ 2`-word minimal fillers (`16.2%`). Profiling **3,307** clean train replies also revealed Kenji's true casual Mexican texting signature:
- **Laughter:** `hahaha`/`haha` (`576` occurrences) vs. `jajaja`/`jaja` (`1` occurrence).
- **Punctuation & Emoji:** omits opening `¿` (`99.78%`), omits opening `¡` (`91.67%`), omits trailing period `.` (`99.79%`), and uses emojis sparingly (`0.79%` of replies).
- **Bubble & Length Rhythm:** `1` bubble (`47.1%`), `2` bubbles (`33.0%`), `3` bubbles (`13.0%`), `4` bubbles (`4.4%`); median `6` words overall (`8` words among `4+`-word replies).

| Dataset Slice (`step9-v3`) | Examples | Reply Tokens | Substantive (`4+` words) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`train_1024.jsonl`** | **3,518** | **47,250** | **2,736** | `>3h` sub-sessions, zero broken media triggers, zero `[REDACTED_*]` in replies/triggers, `≤2`-word fillers capped at `12.0%` |
| **`dev_common_256_1024.jsonl`** | **507** | **7,252** | **372** | Uncapped clean dev split (`holdout_groups_seen = 0`, `0` JP, `0` placeholders) |

---

### 6.2 Codex Multi-Agent NO-RAG Synthetic Pipeline (`persona-synth-v2`)

Using **Astra (`gpt-6.2-astra`)** on Kenji's Obsidian vault (`Personal info/`, `02_InsideMyHead/`, `04_Projects/`, `07_Gym/`, `08_Books/`, `12_Notion/`) + anonymized `voice_profile_v3.json` extracted **46 grounded personal facts** and calibrated voice rules. **500 NO-RAG scenarios** (`include_facts = False` on 100%, `include_intent = False` on 85%) were divided across:
- **Sol (`gpt-6.2-sol`):** `225` nuanced persona/mindset dialogues (`identity_and_life_qa`, `opinions_values_mindset`).
- **Luna (`gpt-6-luna`):** `275` everyday/cold-start/uncertainty dialogues (`everyday_mexican_chat`, `cold_start_short`, `uncertainty_honesty`).
- **Terra (`gpt-6.1-terra`):** `100%` independent strict review → **`227` approve + `241` revise = `468 / 500` (`93.6%` yield)**, `32` rejected; deduplicated prompt/reply collisions → **`396` train (`6,387` reply tokens) / `37` dev / `35` sealed test**.
- **Astra (`gpt-6.2-astra`) 25-row spot-audit:** `1.68 / 2.0` naturalness, `1.64 / 2.0` persona consistency, zero credential/PII leaks.
- **Mixed Training Set (`mixed_v2_train_1024.jsonl`):** `5,894` examples = `3,518` WhatsApp v3 + `6 × 396` Persona-Synth v2 (`44.78%` synthetic reply-token share).

---

### 6.3 `pilot-mixed-v2` Training & 4-Way Blinded Evaluation

- **Training Run (`scripts/train_step9_v3.py`, Apple M4 MPS BF16 + grad checkpointing):** `micro_batch = 4`, `grad_accum = 4` (effective batch `16`), `lr = 3e-5`, `weight_decay = 0.05`, `2` full epochs (`738` updates, `11,788` examples, `171,144` reply tokens in `4,618.4 s`, peak MPS `3,649.9 MiB`, frozen base SHA-256 unchanged).
- **Best Checkpoint Selection (`step = 123`):** `combined_bpb = 1.4119` (`synth_v2_bpb = 1.0498`, `whatsapp_v3_bpb = 1.7740`). Notably, at `step = 369` (`1.0` epoch), `whatsapp_v3_bpb` reached **`1.6771` BPB** before `6×` synthetic upsampling began mildly overfitting `synth_v2_bpb` in epoch 2.
- **Public Retention (`best` checkpoint):** `web_1024 = 1.0244` (`+0.0101` vs. frozen base `1.0143`), `oasst_1024 = 0.7277` (`+0.0253` vs. frozen base `0.7024`) — both well within the `< 0.15` BPB gate.

| Model | WA v3 Dev BPB ↓ | Synth v2 Dev BPB ↓ | EOS Stop Rate ↑ | Mean Tokens | `sense` (0–2) ↑ | Total (/12) ↑ | **Astra Blind Wins (/37)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_base` (4B) | `2.1334` | `1.3862` | `18.92%` | `116.89` | `0.0270` | `0.8919` | `0` (`0.0%`) |
| `whatsapp_v2` (old) | **`1.7403`** | `1.2384` | `97.30%` | `18.38` | `0.3514` | **`6.5676`** | `9` (`24.3%`) |
| `mixed_v1` (old) | `1.7426` | `1.1729` | **`100.00%`** | `27.24` | `0.5676` | `5.2703` | `8` (`21.6%`) |
| **`mixed_v2` (new)** | `1.7740` *(1.6771 @ ep 1)* | **`1.0498`** | `97.30%` | `23.16` | **`0.7568`** | `6.2703` | **`20` (`54.1%`)** |

**Key Takeaway:** `mixed_v2` won **20/37 (54.1%)** of 4-way blinded Astra comparisons and doubled conversational `sense` (`0.351 → 0.757`) while learning Kenji's true punctuation and `hahaha` habits without RAG. At the same time, `sense = 0.757 / 2.0` confirms the **pretraining domain ceiling**: a 176.2M model trained 99.6% on formal web prose needs **conversational Spanish mid-training** (ideal use of the remaining **$35 RunPod budget** from the frozen 4B weights) to unlock consistent multi-turn reasoning.

