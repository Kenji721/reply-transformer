# Overnight Pretraining Plan (For Independent Agent Review) · 29 November 2026

**Completed.** See the [final scores, fluency decision and next-session handoff](2026-11-29-handover.md). The sections below document the original plan and preflight.


## Implemented configuration and preflight · 29 November

The active [10-layer configuration](../../configs/mlx_overnight_10l_21m.json) trains 20,989,440 parameters on a target of 450M tokens. Each update contains 32 sequences of 256 tokens, with 19 FineWeb2, 11 Wikipedia, one OASST1 and one OASST2 sequence. The full schedule has 54,932 updates, including 2,746 warmup updates. Every 2,500 updates the runner evaluates both public dev sets, chooses the best checkpoint by their equally weighted mean bits/byte, and publishes a resumable checkpoint. Sections 1–7 below preserve the original proposal.

| Sustained M4 preflight | Measured |
| --- | ---: |
| Updates and targets | 2,600 · 21,299,200 tokens |
| Update time and throughput | 21 min 10 s · 16,768 tokens/s |
| Process wall time including setup, evaluations and writes | 23 min 08 s · 15,347 tokens/s |
| Peak MLX allocation during the training loop | 3.13 GiB |
| Slowest 500-update interval | 16,399 tokens/s |
| Web / OASST1 dev at step 2,600 | 1.83616 / 1.70857 bits/byte |

The projected full run takes **7 h 40 min** at the measured average, or **7 h 50 min** at the slowest 500-update rate. The projection allows 23 scheduled evaluations, scales the remaining training-loop overhead by the update count, and includes startup and final evaluation once. macOS reported no thermal warning during the sample. The 450M-token quality gate is still pending. [Local measurements](../../outputs/reports/preflight-10l-20261129/benchmark-summary.json)

**Recovery.** A fresh process replayed updates 2,501–2,600 from the saved step-2,500 generation. The optimizer step, token count, RNG state and all four source cursors and permutations matched. Web and chat dev differed by 0.000114 and 0.000453 bits/byte. All 32 batches matched in a separate forced-rollover test. A killed writer left the preceding checkpoint readable.

**Numerical reproducibility.** Eight live checkpoint round trips preserved weights and AdamW state exactly. The stricter 0.005 maximum-weight-difference test failed after 100 further GPU updates. The largest difference was 0.01952 in an attention key bias, with a maximum of 0.00260 across the other weights. Two uninterrupted 100-update controls from identical weights also diverged by 0.01775 in key bias. The RMS weight difference was 0.0001061 between those two controls and 0.0001060 between a control and a split run. These measurements support numerical continuation for this experiment. [Replay verification](../../outputs/reports/preflight-replay-20261129/verification.txt) · [Independent controls](../../outputs/reports/preflight-replay-20261129/control.json)

**Local launch.** Use the existing tokenizer runtime documented in [Environment](../Environment.md). The command below starts a fresh production run on this Mac. Append `--resume` to restore the latest production checkpoint with its original configuration.

```sh
PYTHONPATH="$HOME/.cache/uv/archive-v0/vElkNI_k1_3yA3pO" caffeinate -i .venv/bin/python scripts/train_overnight_mlx.py
```

The eight-hour wall budget applies per invocation and is checked between updates. An evaluation already in progress and the final checkpoint write may extend elapsed time. The benchmark and replay use separate run directories.

---

## 1. Objective & Research Context

- **Goal:** Train a scratch decoder-only Spanish language model strong enough to serve as a common base for **Step 9 reply post-training** (teacher-only vs. consented personal WhatsApp replies, evaluated on **50 blinded held-out test episodes**).
- **Constraint:** Keep scratch pretraining as the primary track and `Qwen2.5-1.5B` LoRA as the fallback / final experiment, governed by the hard **2026-12-05** decision gate (`docs/status/2026-11-28-step7-decision-gate.md`).
- **Tonight's window:** ~7–8 hours unattended overnight on local **Apple M4 (16 GB unified memory)** at **$0** cloud spend, before deciding whether any RunPod/Colab spend is still needed.

---

## 2. Measured Baselines Leading Into This Run (Steps 1–6)

| Run | Params | Arch | Tokenizer | Mix | Tokens | Web dev bpb ↓ | OASST1 dev bpb ↓ | WhatsApp dev bpb ↓ |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| Step 0 baseline | 3.72M | `4L·d256·8H·ctx128` | `whole_word_bytes_v1` (2k) | 100% FW2 | 17.4M | 1.9511 | — | — |
| Step 2 upgraded | 3.72M | `4L·d256·8H·ctx128` | `whole_word_bytes_v1` (2k) | 100% FW2 | 17.4M | 1.8914 | — | — |
| Step 4 sweep | 3.72M | `4L·d256·8H·ctx128` | `whole_word_bytes_v1` (2k) | 100% FW2 | 250.0M | 1.6029 | — | — |
| Step 4 pilot | 11.53M | `6L·d384·6H·ctx256` | `whole_word_bytes_v1` (2k) | 100% FW2 | 25.0M | 1.7764 | — | — |
| Step 5 BPE-8k | 5.29M | `4L·d256·8H·ctx128` | `byte_bpe_8k_v2` (8k) | 100% FW2 | 25.0M | 1.7273 | 1.7517 | 2.8444 |
| Step 6 mix | 5.29M | `4L·d256·8H·ctx128` | `byte_bpe_8k_v2` (8k) | 90.6% FW2 / 9.4% OASST1 | 25.0M | **1.7225** | **1.5801** | **2.7079** |

---

## 3. Proposed Model Architecture & Tokenizer

- **Config file:** `configs/mlx_overnight_8l_17_4m.json`
- **Trainer:** `scripts/train_overnight_mlx.py` → `src/reply_transformer/mlx_training.py` (`train_lm`)
- **Tokenizer (frozen):** `configs/tokenizers/byte_bpe_8k_v2.json` (`vocab_size = 8,192`, SHA-256 `247122a1...6da3f`, fitted strictly on public FineWeb2 Spanish — zero private WhatsApp text in vocabulary; **60.1%** of private WhatsApp replies fit within 256 tokens including a 24-token intent margin).
- **Architecture:**
  - **Layers (`L`):** `8` (increased from Step 4's `6L` following MobileLLM's deep-thin principle)
  - **Hidden width (`d_model`):** `384`
  - **Attention heads (`h`):** `6` (`head_dim = 64`, standard MHA, causal SDPA)
  - **Feed-forward width (`d_ff`):** `1,536` (`4 × d_model`, GELU)
  - **Context length (`C`):** `256`
  - **Norm & positional encoding:** Pre-norm `LayerNorm(eps=1e-5)` + learned absolute positional embeddings (`256 × 384`)
  - **Output head:** Tied to `token.weight` (`8,192 × 384`, no bias)
  - **Exact parameter count:** **17,440,512** (17.44M) — embeddings `3,244,032` (18.6%) + 8 blocks `14,195,712` (81.4%) + final norm `768`.

---

## 4. Training Corpus & Batch Mix (4 Public Spanish Sources)

All shards are pre-tokenized with `byte_bpe_8k_v2` as memory-mappable `uint16` `.bin` files with SHA-256 manifests under `configs/data/`.

| Source | License | Docs / Threads | Raw UTF-8 | Unique Tokens | Batch Rows (`B=16`) | Mix % | Tokens Seen in 500M Run | Effective Epochs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FineWeb2 ES** (`fineweb2-es-bpe8k-v2`) | ODC-BY 1.0 | 98,200 | 364.7 MB | 94,511,143 | 10 | 62.50% | 312.50M | **3.31×** |
| **Wikipedia ES** (`wiki-es-v2`, 2/13 shards) | CC-BY-SA-3.0 | 279,894 | 1,781.1 MB | 511,813,198 | 4 | 25.00% | 125.00M | **0.24×** |
| **OASST1 ES** (`oasst1-es-v2`, train split) | Apache-2.0 | 11,138 | 13.9 MB | 3,809,706 | 1 | 6.25% | 31.25M | **8.20×** |
| **OASST2 ES** (`oasst2-es-v2`, deduped) | Apache-2.0 | 13,207 | 18.9 MB | 5,181,123 | 1 | 6.25% | 31.25M | **6.03×** |
| **Total** | — | **402,439** | **2,178.6 MB** | **615,315,170** | **16** | **100%** | **500.00M** | **0.81× overall** |

### Leakage Guards
1. **FineWeb2 Web dev (800 docs):** Fixed from `fineweb2-es-local`; exact + normalized duplicates excluded from `fineweb2-es-bpe8k-v2` and `wiki-es-v2`.
2. **OASST1 Chat dev (391 trees / 1,370 threads):** Held out by `message_tree_id`; all `oasst1` dev/test `tree_id`s and exact normalized thread duplicates (**799** overlaps) excluded from `oasst2-es-v2`.
3. **Private WhatsApp dev (326 episodes, chronological 15%):** Never written to shards or Git; evaluated in-memory only, bpb saved exclusively under `private/reports/`.

---

## 5. Optimization, Compute Budget & Runtime

- **Hardware:** Apple M4, 16 GB unified memory (MLX GPU).
- **Measured benchmark (live on this machine):** **19,405 tok/s**, peak MLX memory **1,647.6 MB** (10.3% of RAM).
- **Token budget:** **500,000,000 tokens** (**28.7 tokens/param**).
- **Micro-batch & steps:** `batch_size = 16`, `context = 256` → **4,096 tokens/update**, **122,071 total updates** → **~7.16 hours** wall clock (run under `caffeinate -i`).
- **Precision:** `bfloat16` forward/backward with `float32` master weights and `float32` logits/loss.
- **Optimizer:** `AdamW(lr=3e-4, weight_decay=0.01)` with **5% linear warmup** (6,103 steps) + **cosine decay to `3e-5`** (`min_lr = 0.1 × peak_lr`) and global gradient norm clipping `1.0`.
- **Checkpointing & eval cadence:** Every **5,000 steps** (~20.48M tokens / ~17.6 min) — saves atomic `checkpoints/latest` (and `checkpoints/best` by Web dev bpb) with weights, AdamW `m`/`v`, RNG, and shard cursors.

---

## 6. Evaluation Protocol & Hard Go/No-Go Gate (2026-12-05)

Evaluate the frozen best checkpoint on all 3 held-out dev sets + 4 fixed prompts (`"Mañana por la tarde"`, `"En la ciudad de"`, `"Hola, ¿cómo estás?"`, `"No sé si mañana"`, nucleus sampling `T=0.8, top_p=0.9`, 64 tokens):

| Criterion | Pass Threshold |
| --- | --- |
| FineWeb2 Web dev (800 docs) | **< 1.35 bits/byte** |
| OASST1 Spanish chat dev (391 trees) | **< 1.30 bits/byte** |
| Private WhatsApp dev (326 episodes) | **< 2.35 bits/byte** |
| Fixed-prompt sampled fluency | **≥ 3 / 4** grammatical, coherent, non-looping Spanish continuations without invented nonsense words |

- **If PASS:** Freeze checkpoint as common base and proceed to **Step 9** (scratch teacher-only vs. personal-only post-training + 50 blind test episodes).
- **If FAIL:** Record scratch results and either run one targeted RunPod/Colab upgrade (if close) or switch Step 9 immediately to **`Qwen2.5-1.5B` LoRA** by **2026-12-05**.

---

## 7. Specific Questions for the Reviewing Agent to Critique

1. **Architecture:** Should we keep `LayerNorm + GELU + learned pos` for tonight's 7.2h run (zero risk, already resume-verified), or is switching to `RoPE + RMSNorm + SwiGLU` before spending 7 hours worth the implementation/verification delay?
2. **Batch size & LR:** Is `4,096 tokens/step` (`B=16, ctx=256`) at `peak_lr = 3e-4` under-batched or under-stepped for 17.44M params? Would gradient accumulation (e.g. to `32,768` or `65,536 tok/step`) + higher `peak_lr` (e.g. `6e-4`–`1e-3`) improve final dev bpb at matched 500M tokens?
3. **Data mix & repetition:** `OASST1` sees **8.20×** epochs and `OASST2` sees **6.03×** epochs over 500M tokens, while `Wikipedia ES` is 25% of batches (formal encyclopedic prose). Does that risk chat memorization or shift style too far away from informal WhatsApp Spanish?
4. **Weight decay & `AdamW` betas:** Standard `betas=(0.9, 0.999)` and `wd=0.01` vs. LLM standard `betas=(0.9, 0.95)`, `wd=0.1` (excluding embeddings/norms).
5. **Eval blind spots:** `checkpoints/best` currently selects on **FineWeb2 Web dev** only, even though the downstream target is conversational WhatsApp Spanish. Should checkpoint selection track a composite (Web + OASST1 dev) instead?
6. **Hardware allocation:** Given the M4 can run 500M tokens overnight for $0, is it better to run this M4 job tonight first and use its exact 500M-token curve to decide whether Step 8 even needs RunPod/Colab?
