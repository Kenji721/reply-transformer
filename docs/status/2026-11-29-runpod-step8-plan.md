# Revised Step 8 Plan: RunPod Spanish Scratch Pretraining · 29 November 2026

**Decision.** Stop further long scratch pretraining sweeps on the local Apple M4 and move Step 8 production pretraining to **RunPod**. Train a modernized **176,198,400-parameter** Spanish decoder (`24L · d768 · 12H · SwiGLU ff2048 · RoPE · pre-RMSNorm · ctx1024`) with the frozen **`byte_bpe_8k_v2`** tokenizer on **4.0B high-quality Spanish tokens** (`epfml/FineWeb2-HQ` + Wikipedia ES + OASST1/2 ES) under a **Warmup–Stable–Decay (WSD)** schedule. Keep all private WhatsApp data, post-training (Step 9), and blinded evaluation strictly local on the Mac. Keep `Qwen2.5-1.5B` LoRA as the final pretrained comparison experiment.

---

## 1. Why the Mac Scratch Screen Justifies Moving to RunPod

All three local 100M-token screens ran on identical ordered batches from the expanded 1.12B-token pool (`byte_bpe_8k_v2`, `19/11/1/1`, `ctx=256`, `B=32`):

| Run | Shape (`L·d·H`) | Params | Tokens | Tok/Param | Wall time | Tok/s | Web bpb ↓ | OASST1 bpb ↓ | Composite ↓ | WhatsApp bpb ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scratch-reference-100m` (A) | `10L·d384·6H` | 20.99M | 100M | 4.76× | 1.72 h | 16,667 | 1.4295 | 1.1893 | 1.3094 | 2.3379 |
| `scratch-depth-100m` (B) | `16L·d384·6H` | 31.64M | 100M | 3.16× | 2.58 h | 11,068 | 1.4138 | 1.1696 | 1.2917 | 2.3196 |
| **`scratch-width-100m` (C)** | **`16L·d512·8H`** | **54.76M** | **100M** | **1.83×** | **3.99 h** | **7,165** | **1.3809** | **1.1296** | **1.2553** | **2.2944** |
| `overnight-10l-21m-450m` | `10L·d384·6H` | 20.99M | 450M | 21.44× | 7.62 h | 16,806 | 1.2879 | 1.0206 | 1.1543 | 2.2496 |

- `scratch-width-100m` won the 100M screen on all four held-out metrics while severely undertrained (**1.83 tokens/param**).
- All four local runs remain **0/4** on fixed-prompt Spanish coherence.
- The M4 GPU is already **99% saturated** during training; pushing `54.8M` to 1.0B–1.1B tokens locally would take **~39–44 hours**, whereas RunPod can train a **3.2× larger, modern 176.2M model on 40× more tokens (4.0B)** in **~3–9 hours**.

---

## 2. Target Architecture & Tokenizer Decision

- **Config file:** [`configs/runpod_176m_4b.json`](../../configs/runpod_176m_4b.json)
- **Module:** [`src/reply_transformer/modern_decoder.py`](../../src/reply_transformer/modern_decoder.py)
- **Architecture:**
  - **Blocks (`layers`):** `24`
  - **Width (`d_model`):** `768`
  - **Attention (`heads`):** `12` ordinary MHA (`head_dim = 64`), bias-free fused QKV, causal Flash SDPA
  - **Positional encoding:** RoPE (`theta = 10,000`), native **context length `1,024`**
  - **Norm & MLP:** Pre-RMSNorm (`eps = 1e-6`) + bias-free SwiGLU (`ff_width = 2,048`)
  - **Embeddings:** Tied input/output (`8,192 × 768`, `6,291,456` params)
  - **Exact parameter count:** **176,198,400** (`6,291,456` tied embeddings + `24 × 7,079,424` blocks + `768` final norm)

### Why Keep Frozen `byte_bpe_8k_v2` and Upgrade Context `256 → 1,024`
Measured locally on all **8,872** private WhatsApp examples (+24-token intent allowance; temporary 16k/32k BPEs fitted in memory on public Spanish train docs only):

| Vocabulary | Tied emb params (`d=768`) | Web bytes/tok | WhatsApp bytes/tok | Fit @ 256 | Fit @ 512 | Fit @ 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen `byte_bpe_8k_v2`** | **6.29M** | 3.820 | 2.409 | 60.13% | 77.84% | **88.45%** |
| 16,384 BPE | 12.58M | 4.227 | 2.580 | 62.22% | 79.15% | 89.10% |
| 32,768 BPE | 25.17M | 4.559 | 2.840 | 64.21% | 80.70% | 90.06% |

Extending context to **1,024** with the frozen 8k tokenizer captures **+28.32 pp** of WhatsApp coverage (`60.13% → 88.45%`) while keeping embedding/logit overhead compact and maintaining strict apples-to-apples continuity with earlier ablations.

---

## 3. Public Spanish Corpus & Two-Stage WSD Curriculum (4.0B Targets)

- **Primary prose source:** `epfml/FineWeb2-HQ` (`spa_Latn`, top-10% classifier-filtered Spanish FineWeb2, ~40.06M docs, ODC-By / Common Crawl).
- **Secondary sources:** Spanish Wikipedia (`511.8M` existing tokens) + OASST1 ES (`3.81M`) + OASST2 ES (`5.18M`), capping OASST1/2 at **≤ 2 total passes** (preventing the 32.8× chat over-repetition that would occur under the old `19/11/1/1` ratio).

| Stage | FineWeb2-HQ ES | Wikipedia ES | OASST1 + OASST2 ES | Total target tokens |
| --- | ---: | ---: | ---: | ---: |
| **Stage 1:** Warmup + Stable LR (90%) | 3,420M | 176M | 4M | **3,600M** |
| **Stage 2:** Cosine Cooldown (10%) | 320M | 68M | 12M | **400M** |
| **Total** | **3,740M** | **244M** | **16M** | **4,000M** |

- **Leakage & privacy rules:** Pin upstream revisions; deduplicate normalized text across sources; exclude all frozen **800 FineWeb2 web dev** IDs and normalized hashes; exclude OASST dev **and test** trees and duplicate threads; keep **zero** private WhatsApp text on cloud infrastructure.

---

## 4. RunPod GPU Requirements, Schedule & Budget Guard

Total `6ND` compute for `176,198,400 × 4.0B`: **`4.229 × 10¹⁸` FLOPs** (`22.7 tokens/param`).

| GPU (VRAM) | Dense BF16 (FP32 acc.) | Est. RunPod rate | Est. @ 35–50% MFU | Downside @ 15% MFU |
| --- | ---: | ---: | ---: | ---: |
| **1× L40S (48 GB)** *(Primary)* | 362 TFLOP/s | ~$0.79–$1.40/h | **6.5–9.3 h / $5–$13** | 21.6 h / $30.29 |
| **1× H100 SXM (80 GB)** *(Fast backup)* | 989 TFLOP/s | ~$2.49–$4.76/h | **2.4–3.4 h / $6–$16** | 7.9 h / $37.69 |
| 1× A100 SXM (80 GB) | 312 TFLOP/s | ~$1.39–$2.45/h | 7.5–10.8 h / $10–$26 | — |
| 1× RTX 4090 (24 GB) | 165 TFLOP/s | ~$0.34–$0.89/h | 14.2–20.3 h / $5–$14 | — |

- **Pod spec:** `1× L40S 48 GB` (or `1× H100 SXM 80 GB`), ≥ 8 vCPU, ≥ 32 GB RAM, **30 GB pod-local scratch disk** (stage shards locally for fast random reads), **40 GB persistent network volume** (~$2.80–$4.00/mo; holds 8.0 GB `uint16` shards + ~6.35 GB for 3 full FP32/Adam checkpoints + logs/manifests).
- **Budget ceiling:** **$60 max** for Step 8 (**$48** training + **$12** prep/benchmark/eval/storage/recovery), preserving ≥ **$140** of the **$200** project budget.
- **Optimization:** `micro_batch = 8 × 1,024`, `grad_accum = 8` → **65,536 tokens/update** (`61,036` updates for 4.0B). BF16 autocast + FP32 master weights/moments, fused `AdamW(lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1 on 2D weights)`, grad clip `1.0`. WSD schedule: `1,000` warmup updates → `3e-4` stable until `3.6B` → cosine cooldown to `3e-5` over final `400M`.
- **Mandatory 10-minute benchmark gate:** Measure sustained `tokens/s` after `torch.compile` warmup plus 1 checkpoint reload. Require **≥ 38,889 tok/s** on L40S (at $1.40/h) or **≥ 132,223 tok/s** on H100 (at $4.76/h) to clear 4.0B within $48 including a 20% safety buffer. If measured $/B is low and samples at 3.6B still improve, WSD allows extending the stable plateau to **6.0B tokens** (34 tok/param) before cooldown.

---

## 5. Promotion Gate (Deadline: 2026-12-05) & Local Step 9 Handoff

- **Public & private eval:** Score frozen **800 FineWeb2 web dev**, **1,370 OASST1 dev threads**, and (locally on Mac) **326 private WhatsApp dev episodes** using identical byte denominators (`bits/byte`) at both historical `ctx=256` windows and native `ctx=1,024` windows. Inspect blinded generations at **1B, 2B, 3.6B, and 4B**.
- **Pass criteria:** Web `< 1.35`, OASST1 `< 1.30`, WhatsApp `< 2.35` bits/byte, **≥ 3/4** historical fixed prompts coherent, and higher pass count than `overnight-10l-21m-450m` on the frozen 24-prompt set ([`prompts/scratch_coherence_es.txt`](../../prompts/scratch_coherence_es.txt)).
- **Local M4 Step 9 compatibility:** 176.2M weights occupy **0.352 GB** in BF16 (**2.82 GB** FP32 weights + grads + AdamW). Verify local Mac M4 forward/backward/checkpoint/reload at `1 × 1,024` with activation checkpointing *before* booking any cloud GPU.
- **Final comparison:** Preserve `Qwen2.5-1.5B` LoRA as the final pretrained comparison on identical splits and 50 blinded WhatsApp test episodes.
