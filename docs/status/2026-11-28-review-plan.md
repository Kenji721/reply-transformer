# Project review and action plan · 28 November 2026

Follow-up to the [handover](2026-11-28-handover.md). Work one step at a time, in order. Each step lists what to do, why, and when it is done. Record results in the [investigation log](../Investigation.md).

## Issues found in the review

| # | Issue | Evidence | Severity |
| --- | --- | --- | --- |
| 1 | Base model is far too small in data and training | 25.08 MB of text, one pass, ~6 min total training. About 20× below the ~20 tokens/parameter rule of thumb. FineWeb2 has 441M Spanish docs; 8,000 are used. | High |
| 2 | Size of the personal dataset is unmeasured | 102 entries in `private/whatsapp`; usable episodes and annotation cost unknown. The research question depends on these. | High |
| 3 | Training recipe is missing standard pieces | Constant LR 3e-4, no warmup/decay, no gradient clipping, dev eval only at end of epoch, ~4k tokens per update. | Medium |
| 4 | Tokenizer comparison didn't match compute | Whole-word ran 2.0× the updates (4,372 vs 2,179) and 2.1× the time. Its tokens are 16.0% words, 22.6% spaces, 61.4% other bytes (~1.44 bytes/token vs ~2.96 for BPE). Chat text is mostly spelled in bytes. | Medium |
| 5 | Repetition judged only with greedy decoding | Greedy decoding makes small models loop, so it overstates the problem. | Low |
| 6 | Pretraining text doesn't match the target domain | FineWeb2 is formal web text; the target is informal WhatsApp Spanish. | Medium |
| 7 | Scaffolding is ahead of the model | Serving, DDP, Colab and RunPod are planned before the base writes coherent sentences. | Low |
| 8 | No date set for the fallback decision | If the base stays weak, blind A/B tests end in ties. | Medium |

## Step-by-step plan

### Step 1 · WhatsApp inventory (counts only)
- **Do:** parse the exports locally. Count messages, outgoing replies, chats, date ranges, and candidate episodes with a time-gap heuristic. Estimate the 70/15/15 chronological split sizes.
- **Why:** this decides whether the personal-only arm and blind evaluation are feasible. It is cheap and needs no GPU.
- **Done when:** a private report with counts only (no message text) exists. Output goes outside Git. Decide whether to target 50 test episodes.

### Step 2 · Upgrade the training loop
- **Do:** add to the MLX trainer:
  - warmup + cosine LR decay
  - gradient clipping (1.0)
  - dev evaluation every N steps
  - resumable checkpoints (weights, optimizer, RNG, data position)
  - sampled generations (temperature/top-p) next to the greedy ones
- **Why:** these are cheap and remove confounds before any scaling run.
- **Done when:** a short run stopped and resumed matches an uninterrupted run. Rerun the current 3.7M setup once and compare against **1.951 bits/byte**.

### Step 3 · Streaming data pipeline
- **Do:** fetch more FineWeb2 Spanish row groups. Pre-tokenize into on-disk token shards and stream them during training instead of loading everything into memory. Keep the 800 dev docs fixed and remove their duplicates from training.
- **Why:** data loading, not compute, is what limits scale. The M4 measured ~77k tokens/s at 3.7M params.
- **Done when:** at least 250M training tokens are on disk with a manifest and SHA-256.

### Step 4 · Scaling sweep on the Mac
- **Do:** with the 3.7M model, train on 25M → 100M → 250M tokens. Then try one wider model (e.g., the 11.5M pilot) at a matching budget. Plot dev bits/byte against tokens (FT style).
- **Why:** shows where gains flatten, and turns model size and the RunPod budget into data-driven decisions.
- **Done when:** a curve plus sampled completions are recorded and a model size is chosen.

### Step 5 · Re-check the tokenizer at matched compute
- **Do:** compare whole-word+bytes against byte-level BPE (2k and 8k) at **equal updates or wall-clock time** on the Step 4 budget. Fit on training text plus training chat episodes. Measure how much chat context fits in 256 tokens.
- **Why:** the current win may come from extra optimizer steps, and the frozen vocab spells chat words in bytes.
- **Done when:** a tokenizer is selected (or reconfirmed) and frozen as `v2`, with the reason logged.

### Step 6 · Domain mix (needs approval)
- **Do:** propose a conversational Spanish source (e.g., subtitles-style dialogue, OASST Spanish) and test a small mix ratio against pure FineWeb2.
- **Why:** narrows the gap between web text and chat.
- **Done when:** dev bits/byte is measured on both the web dev set and a chat-like dev set.

### Step 7 · Decision gate: scratch vs. fallback
- **Do:** set a fixed date. Check fixed-prompt samples for coherent short Spanish.
- **Why:** prevents the research question from being blocked by a weak base.
- **Done when:** a written go/no-go decision exists: continue scratch on RunPod, or start the Qwen2.5 LoRA track.

### Step 8 · RunPod pretraining run
- **Do:** benchmark one GPU, then run the chosen model and token budget within USD 200, using persistent checkpoints.
- **Done when:** the common base checkpoint is frozen.

### Step 9 · Post-training and writer evaluation
- **Do:** teacher-only vs. personal-only with matched reply-token budgets, then blind writer A/B tests on held-out episodes, as in the [experiment guide](../Experiment.md#validation-and-success-criteria).
- **Done when:** wins/ties/losses, intent preservation and send-as-is rate are reported with denominators.

### Deferred until after Step 9
Serving (Vercel/Modal), multi-GPU DDP and the Colab rehearsal.

## Progress

| Step | Status | Date | Result |
| --- | --- | --- | --- |
| 1 WhatsApp inventory | ☑ | 2026-11-28 | 74 writer chats (59 1:1, 15 group); 2,172 usable eps (12h gap), 8,872 replies; 1,519/326/326 split → **50 test eps feasible** |
| 2 Training loop | ☑ | 2026-11-28 | Resume verified (`|Δbpb|=2.32e-05`); 3.7M rerun **1.8914 bpb** vs 1.9511 baseline (-0.0597 / -3.06%, 221.9s) |
| 3 Streaming data | ☑ | 2026-11-28 | **255.1M tokens** (98,200 docs, 26 `uint16` shards) + SHA-256 manifest; streaming resume verified at 77.5k tok/s |
| 4 Scaling sweep | ☑ | 2026-11-28 | 3.7M: **1.8246** (25M) → **1.6707** (100M) → **1.6029** (250M); 11.5M @ 25M: **1.7764** (-0.0482 vs 3.7M) → **11.5M chosen** |
| 5 Tokenizer re-check | ☑ | 2026-11-28 | **BPE-8k wins** at matched compute: **1.7273 bpb** vs BPE-2k 1.7588 vs WW-v1 1.8246; chat ≤256 fit **60.1%** (vs 40.4%); frozen as `byte_bpe_8k_v2` |
| 6 Domain mix | ☑ | 2026-11-28 | 90.6% FW2 + 9.4% OASST1-es (`byte_bpe_8k_v2`) improves all 3 dev sets: Web **1.7225** (-0.0048), OASST1 **1.5801** (-0.1716), WA **2.7079** (-0.1365) |
| 7 Decision gate | ☑ | 2026-11-28 | **Conditional GO** for Step 8 (13.89M + `byte_bpe_8k_v2` + 90/10 mix, ≤USD 40); hard fallback gate **2026-12-05** → `Qwen2.5-1.5B` LoRA if Web ≥1.35 / OASST1 ≥1.30 / WA ≥2.35 bpb or <3/4 coherent prompts |
| 8 RunPod run | ☐ | | |
| 9 Post-training + eval | ☐ | | |
