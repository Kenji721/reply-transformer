# Brief 4 · Step 5 Conversational Mid-Training Readiness & Step 6/7 Roadmap

## 1. The Empirical Evidence for Conversational Mid-Training (Domain Gap Proof)
In **Step 5 (`$0` cloud spend)**, we built three new public Spanish conversational/LatAm corpora and benchmarked the **frozen `4.0B` public base model** (`SHA-256 c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0`) across every register:

| Held-Out Domain Split (`ctx = 1,024`) | Measured Base BPB ↓ | Meaning |
| --- | ---: | --- |
| **`OASST1 ES Dev`** (Public AI Q&A) | **`0.7024`** | Base already models formal Q&A well |
| **`FineWeb2 ES Dev`** (Public Web Spanish) | **`1.0143`** | Base models written Spanish cleanly |
| **`ChatSubs ES Dev`** (**New** `500` held-out film dialogue scenes) | **`1.4331`** (`1.4505` incl. EOS) | **+0.419 BPB gap** vs. web Spanish — casual spoken dialogue is drastically harder for the base |
| **`WhatsApp v3 Dev`** (Local-only reference) | **`2.1334`** | Casual texting syntax is `+1.119 BPB` away from web prose |
| **Composite `selection_conv_1024_bpb`** | **`1.1457`** | `0.50·ChatSubs + 0.25·OASST + 0.25·Web` checkpoint selector for Step 6 |

Look at what the frozen `4.0B` base actually generates greedily on Step 5's four casual Mexican anchor prompts:
- *"Oye, ¿qué planes tienes para hoy en la tarde?"* → `"¡Hola! Soy Oye, un gusto conocerte. ¿En qué puedo ayudarte hoy?"` (Hallucinates an assistant persona and mistakes *"Oye"* for its name!)
- *"No sé si ir al cine o quedarme en casa viendo una serie."* → Repeats the exact input sentence 3 times in a loop.
- *"¿Cuánto crees que cueste arreglar la pantalla?"* → Writes a Wikipedia/blog definition of computer displays.
- *"Jajaja qué onda contigo wey, cuéntame bien qué pasó."* → Responds as *"Jean-Pierre from France"* in formal essay Spanish.

**Mid-training directly repairs this exact prior before a single local SFT gradient is applied.**

---

## 2. Step 5 Public Corpus Build (`1,189,278,429` New Tokens, `5.45B` Total Pool)
All three new datasets were streamed, normalized, leakage-checked (`0` overlap against `800` FineWeb dev docs, `2,772` OASST dev/test hashes, and `500` ChatSubs dev scenes), and tokenized with `byte_bpe_8k_v2`:

1. **`chatsubs_es_v1` (Zenodo `8220853`, CC BY-NC 4.0):**
   - Scanned `204,061` Spanish subtitle files; carved `500` bucket-0 held-out scenes (`187,468` bucket-0 hashes blocked); deduplicated `67,086` duplicate films & `1,665,853` repeated lines.
   - Output: **`9,934,482` clean conversational scenes** across `134,614` films -> **`629,675,642` tokens** (`13` shards).
2. **`madlad_es419_v1` (`Ugiat/madlad-400-es_419-sentences`, 14 parquet files):**
   - Filtered Latin American Spanish prose containing **`182,843` `.mx` domain documents**.
   - Output: **`1,149,722` docs** -> **`539,842,354` tokens** (`11` shards).
3. **`wildchat_latam_es_v1` (`david735/wildchat-latam-conversaciones`):**
   - Natural Latin American multi-turn human-AI chats (`Mexico: 2,363`, `Peru: 2,053`, `Argentina: 1,911`, `Venezuela: 1,733`, `Chile: 784`, `Ecuador: 711`, `Bolivia: 316`, `Cuba: 1`; `32` toxic/redacted + `5` bad char docs dropped).
   - Output: **`9,872` clean dialogues** -> **`19,760,433` tokens** (`1` shard).

Combined with Step 8's four existing shards (`FineWeb2-HQ 3.74B`, `Wiki ES 511.8M`, `OASST2 5.18M`, `OASST1 3.81M`), the verified public training pool now totals **`5,450,082,583` tokens (`5.45B`, `154` shards)**.

---

## 3. Step 6 `2.0B` WSD Mid-Training Recipe & Guarded Cost Plan
- **Config (`configs/runpod_176m_midtrain_conv_2b.json`):** `micro_batch_size = 8`, `grad_accum_steps = 8` (`65,536` tok/update), `peak_lr = 1e-4 → min_lr = 1e-5` (`warmup = 500` steps), `Stage 1 = 1.6B` (`80%`), `Stage 2 Cooldown = 0.4B` (`20%`).
- **Curriculum Shift + Replay Protection:**
  - **Stage 1 (`0 → 1.6B`):** `50%` ChatSubs ES, `15%` MADLAD es-419, `27%` FineWeb2-HQ replay, `5%` Wiki ES, `2%` WildChat LatAm, `1%` OASST1+2.
  - **Stage 2 Cooldown (`1.6B → 2.0B`):** `60%` ChatSubs ES, `12%` MADLAD es-419, `20%` FineWeb2-HQ replay, `3%` Wiki ES, `3%` WildChat LatAm, `2%` OASST1+2.
  - **`max_passes = 2.0` cap** enforced in `StageCurriculumStreamer` so smaller conversational sets never memorize.
- **Trainer & Smoke Verification:** `scripts/train_runpod_cuda.py` now supports `--init-from`, `--save-milestones` (`250M`, `500M`, `1B`, `1.6B`, `2B`), `extra_dev_corpora`, and `selection_conv_1024_bpb`, verified end-to-end locally on MPS (`--init-from` step 2 → `--resume` step 4 with finite losses `2.7856 → 2.8770`).

### RunPod Budget & Staged Gate (`$30.0` Ceiling / `$14.0` Guard)
At L40S historical throughput (`66,819.4` tok/s = `$4.573/B` benchmark, `$4.92/B` elapsed):
- **`250M` Early Gate:** `~1.04h`, **`~$1.23`** — verifies `chatsubs_dev_1024_bpb` improves strictly over Step 0 (`1.4331`) while `web_1024_bpb` drift stays `< +0.10`.
- **`1.0B` Milestone (`milestone_1000m`):** `~4.16h`, **`~$4.92`**.
- **`2.0B` Full Target:** `~8.31h`, **`~$9.84`** (well below the `$14.0` training guard and `$30.0` ceiling).

---

## 4. End-to-End Roadmap After Step 5
1. **Step 6 (RunPod Cloud, `~$9.84`):** Launch `1× L40S`, verify `scripts/runpod_midtrain_bootstrap.sh`, run 10-minute cost benchmark guard, run staged `2.0B` WSD continued pretraining (`250M` gate first), pull public checkpoints (`best`, `milestone_250m`, `milestone_1000m`) to Mac, and terminate pod immediately.
2. **Step 7 (Local Mac M4, `$0`):** Re-run the proven **`mixed_v3_1_2x` SFT** + **`dpo_nll` preference tuning** starting from the new conversational base, and measure whether `Best-of-8 pass@1` breaks well past `19.5%` and collapses the `40%` unreachable ceiling (`semantic_drift`) on `KenjiBench-20`.
3. **Final Deferred Experiment (`Qwen2.5-1.5B` LoRA):** Evaluate pretrained `1.5B` LoRA fine-tuning on identical splits and sealed final test sets (`50` WhatsApp episodes + `35` persona-synth-v2 prompts) to directly quantify scratch vs. pretrained trade-offs.
