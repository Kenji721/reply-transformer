# Step 7 Decision Gate: Scratch Pretraining vs. Pretrained Fallback · 28 November 2026

## Decision

**CONDITIONAL GO — Proceed to Step 8 (RunPod scratch pretraining) with a hard fallback gate on 2026-12-05.**

- **Action now:** Run one budgeted RunPod scratch pretraining run combining all Step 2–6 improvements (**13.89M** `6L · d384 · 6H · ff 1536 · ctx 256` with frozen **`byte_bpe_8k_v2`** + **90.6% FineWeb2 / 9.4% OASST1 Spanish** mix, target **500M–1B tokens**, spend cap **≤ USD 40** of the USD 200 budget).
- **Fixed gate date:** **2026-12-05** (immediately upon completing Step 8).
- **Fallback if Step 8 fails the criteria below:** Keep and report all scratch measurements, then **start the `Qwen2.5-1.5B` LoRA track** for Step 9 so the personal-voice research question (teacher-only vs. personal-only, 50 blind held-out WhatsApp test episodes) is not blocked by a weak base.

---

## Measured Evidence Leading Into This Gate (Steps 1–6)

| Run | Params | Tokenizer | Mix | Tokens | Web dev bpb ↓ | OASST1 dev bpb ↓ | WhatsApp dev bpb ↓ |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Step 0 baseline (`paired-tokenizers`) | 3.72M | `whole_word_bytes_v1` (2k) | 100% FW2 | 17.4M | 1.9511 | — | — |
| Step 2 upgraded (`mlx-upgraded-3_7m`) | 3.72M | `whole_word_bytes_v1` (2k) | 100% FW2 | 17.4M | 1.8914 | — | — |
| Step 4 (`sweep-3_7m-250m`) | 3.72M | `whole_word_bytes_v1` (2k) | 100% FW2 | 250.0M | **1.6029** | — | — |
| Step 4 (`sweep-11_5m-25m`) | 11.53M | `whole_word_bytes_v1` (2k) | 100% FW2 | 25.0M | 1.7764 | — | — |
| Step 5 (`step5-bpe-8k-25m`) | 5.29M | `byte_bpe_8k_v2` (8k) | 100% FW2 | 25.0M | 1.7273 | 1.7517 | 2.8444 |
| **Step 6 (`step6-mix-10pct-oasst-25m`)** | **5.29M** | **`byte_bpe_8k_v2` (8k)** | **90.6% FW2 / 9.4% OASST1** | **25.0M** | **1.7225** | **1.5801** | **2.7079** |

### Fixed-Prompt Sampled Fluency Check (`T=0.8, top_p=0.9`, 64 tokens)

| Prompt | `sweep-3_7m-250m` (`v1`, 250M tok) | `step6-mix-10pct-oasst-25m` (`v2`, 25M tok) | Assessment |
| --- | --- | --- | --- |
| `"Mañana por la tarde"` | `" del sábado 19 de marzo de este miércoles, Net Grande y Cantoria empezó a agradecer el tr"` | `"\nEl Caja Deportivo Angano, que se encontraba en Sieto en el barco..."` | Grammatical fragments, semantic drift |
| `"En la ciudad de"` | `" Rusia, Alberto Barranquillo, ha decidido que se estrenará en un acto de "` | `" San Francisco en la Plaza de la Mujeres, el vocabito de la Mesa de Agosto..."` | Locally grammatical web prose, invented words |
| `"Hola, ¿cómo estás?"` | `" ¿Quién me despedirá la leyenda de la solapa?\nModernidad de Caraca"` | `"\n\nComo estás en tu imagen, nos va a utilizar un sonido en una imagen..."` | Conversational tone emerges in Step 6, still incoherent |
| `"No sé si mañana"` | `" estuvimos a pasar las cosas de que seas más allá de la pandemia..."` | `" se le pareció a pesar de que, para que Marimil se le fue tentada..."` | Ungrammatical / incoherent |

**Current status:** Neither local checkpoint yet writes consistently coherent short Spanish replies. However, the best tokenizer (`byte_bpe_8k_v2`), conversational mix (90/10 FineWeb2+OASST1), wider model (`13.89M`, `ctx 256`), and full token budget (500M–1B tokens) have **not yet been combined** in one run.

---

## Why Conditional GO for Step 8 (Before Triggering Fallback)

1. **Uncombined wins:** Each individual fix delivered large gains — upgraded loop (`-3.06%`), `byte_bpe_8k_v2` (`-0.097 bpb` at matched compute, `+19.7 pp` WhatsApp 256-token fit), and 90/10 OASST1 mix (`-9.80%` OASST1 dev bpb, `-4.80%` WhatsApp dev bpb).
2. **Low cost to test cleanly:** A 13.89M `byte_bpe_8k_v2` run on 500M–1B tokens on one RunPod RTX 4090/A100 fits easily within **≤ USD 40** (leaving ≥ USD 160 of the USD 200 budget for post-training or the fallback track).
3. **Project alignment:** Keeps scratch pretraining as the primary track and pretrained fine-tuning (`Qwen2.5-1.5B` LoRA) as the final / fallback experiment, per `AGENTS.md` and `docs/Experiment.md`.

---

## Hard Go / No-Go Criteria After Step 8 (Gate Date: 2026-12-05)

Evaluate the frozen Step 8 RunPod base checkpoint on the exact same three dev sets and four fixed prompts (`T=0.8, top_p=0.9`):

1. **Quantitative thresholds:**
   - FineWeb2 Web dev **< 1.35 bits/byte**
   - OASST1 Spanish chat dev **< 1.30 bits/byte**
   - Private WhatsApp dev **< 2.35 bits/byte**
2. **Qualitative fluency threshold:**
   - At least **3 of 4** fixed-prompt sampled completions form grammatical, coherent, non-looping short Spanish sentences without fabricated nonsense words.

- **If PASS:** Freeze the Step 8 checkpoint as the common base and proceed to Step 9 (scratch teacher-only vs. personal-only post-training + 50-episode blind writer A/B evaluation).
- **If FAIL:** Do not spend additional RunPod budget scaling scratch further. Record the scratch base results and immediately launch the **`Qwen2.5-1.5B` LoRA** track for Step 9 under the exact same splits, matched reply-token budgets, and 50-episode blind writer evaluation.
