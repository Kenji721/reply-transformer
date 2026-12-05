# Brief 3 · Local Post-Training: Data Hygiene, Persona-Synth v2, KenjiBench-20 & DPO+NLL

## 1. Root-Cause Diagnosis: Why Initial SFT (`v1`, `v2`, `mixed_v1`) Disappointed
Auditing early post-training checkpoints uncovered **five concrete bottlenecks** holding back Kenji's reply quality on `Mac M4` before fixing them in Steps 1–4:
1. **Japanese Locale Boilerplate (`v1`):** ~74% of initial exports contained WhatsApp localization placeholders (`[image/sticker omitted]` equivalents in Japanese).
2. **Hidden Artifacts Still in `v2` (`3,844` rows):**
   - `639 / 3,844` (`16.6%`) rows still contained redacted URL/phone/email placeholders—making that placeholder token one of the most frequent replies!
   - `841` broken media triggers (e.g., `"mira"` after its image was stripped) left impossible guessing prompts.
   - `48`-hour window grouping caused `1,866` intra-group gaps `> 3` hours, bleeding unrelated days together.
   - `624 / 3,844` (`16.2%`) `≤ 2`-word minimal fillers taught a `176M` model to spam lazy one-word replies.
3. **RAG Mismatch in `persona-synth-v1`:** Injected `<FACTS>...</FACTS>` during SFT (`155` scenarios from `14` facts), so without `<FACTS>` at test time the model failed identity questions.
4. **Undertrained SFT Epochs:** Early runs stopped at `0.47–0.61` epochs due to MPS cache clearing overhead.
5. **Pretraining Domain Ceiling:** Even after cleaning, a `99.6%` encyclopedia/web base struggled with multi-turn casual reasoning (`semantic_drift`).

---

## 2. Clean Data Pipeline: `WhatsApp v3 / v3.1` + Codex NO-RAG `persona-synth-v2`
### 2.1 `WhatsApp v3` (`private/reply-pilot/step9-v3/`) & Aggregate Voice Signature
- Splitting sessions at `> 3 h` gaps, stripping broken media triggers and any redacted-contact placeholders in replies/triggers, and capping `≤ 2`-word fillers at `12.0%` in train produced **`3,518` clean train examples (`47,250` reply tokens, `2,736` substantive `4+`-word replies)** and **`507` clean dev examples (`7,252` reply tokens)** with **zero dev-group overlap**.
- Profiling `3,307` clean train replies extracted Kenji's exact statistical voice profile (zero raw text shared):
  - **Laughter:** `hahaha` / `haha` **`576` occurrences** vs. `jajaja` / `jaja` **`1` occurrence**.
  - **Punctuation & Emoji:** Omits opening `¿` **`99.78%`**, omits opening `¡` **`91.67%`**, omits trailing `.` **`99.79%`**, and uses emojis in only **`0.79%`** of replies.
  - **Bubble Rhythm:** `1` bubble (`47.1%`), `2` bubbles (`33.0%`), `3` bubbles (`13.0%`), `4` bubbles (`4.4%`); median `6` words (`8` words on `4+`-word turns).

### 2.2 Multi-Agent NO-RAG Synthetic Pipeline (`persona-synth-v2`)
- **Fact & Style Extraction (`gpt-6.2-astra`):** Distilled **`46` grounded personal facts** from Kenji's personal notes (vault + Notion) alongside `voice_profile_v3.json`.
- **Dual Generators:** `gpt-6.2-sol` (`225` persona/opinions dialogues) + `gpt-6-luna` (`275` everyday/cold-start/uncertainty dialogues) generated **`500` strictly NO-RAG examples** (`include_facts = False` on `100%`, `include_intent = False` on `85%`).
- **100% Independent Critique (`gpt-6.1-terra`):** Approved `227` + revised `241` = **`468 / 500` (`93.6%` yield)** (`32` rejected); deduplication yielded **`396` train (`6,387` reply tokens) / `37` dev / `35` sealed test**, later clean-verified for `step9-v3_1`.

---

## 3. KenjiBench-20 + Step 3 SFT Ablation (`mixed_v3_1_2x`)
To prevent blind optimism, we built **`KenjiBench-20`**:
- **Tier 1 (Zero-judge objective checks):** Per-split held-out BPB (`WhatsApp v3 507`, `Synth v2 37`, public `web_1024`, `oasst_1024`), `WA-Dev-40` real contexts (zero PII leaked in summary stats), `KB-20` `20` fictional tasks × `3` seeds (`60` generations), hard failure rates (`cap_hit`, `repetition_loop`, `prompt_echo`, `assistant_leak`, `tag_leak`), and stylometric distance (`JS bubble dist`, `KS word count`, `style MAE`).
- **Tier 2 (`gpt-6.2-astra` blind panel):** Evaluates `Sense` (`0–2`), `Voice Fidelity` (`0–2`), `Persona Honesty` (`0–2`), and blinded win shares with `1,000`-bootstrap task-clustered 95% CIs.

In **Step 3 Matched-Budget Ablation (`256` updates, `lr = 3e-5`, `eff_batch = 16`)**:
- **`mixed_v3_1_2x`** (`2×` clean synthetic upsample) outperformed `mixed_v2` (old baseline), `wa_v3_1_only` (`0×` synthetic), and `mixed_v3_1_3x` (`3×` synthetic):
  - **`wa_v3_dev_1024` BPB:** **`1.6957`** (improved from `1.7740` in `mixed_v2`)
  - **`synth_v2_dev_1024` BPB:** **`1.0490`**
  - **Public retention:** `web_1024 = 1.0272` (`+0.0129`), `oasst_1024 = 0.7268` (`+0.0244`)
  - **Hard failures:** **`0.0%`** on `WA-Dev-40` (vs `90.0%` frozen base!), **`1.67%`** on `KB20-60`
  - **Voice match (`WA-Dev-40`):** JS bubble distance `0.1351`, KS word count `0.1319`, `100%` omitted `¿`, `0%` trailing `.`, `100%` `haha` vs `jaja`!

---

## 4. Step 4 Preference Optimization (`DPO+NLL` vs `SimPO+NLL`) & The `40%` Ceiling
Why run preference tuning after SFT? **Step 3's Best-of-8 Decision Gate** (`25 prompts × 8 seeds = 200 rollouts`) revealed a massive **`+44.5 pp` variance gap**: `mixed_v3_1_2x` had **`pass@1 = 11.5%`** yet **`pass@8 = 56.0%`**! The right reply existed in 8 draws—SFT just ranked weak seeds too high.

Running **`160`-update local preference runs (`lr = 1e-5`, `eff_batch = 16` pairs, guarded at `WA BPB ≤ 1.77`)**:
- **`simpo_nll_tuned` (`alpha = 1.5`)** underperformed (`pass` share `32.5%`, `Persona Honesty` dropped to `0.4167`, `Pref Dev Acc` only ~`35%`).
- **`dpo_nll` (`beta = 2.0`, `alpha_nll = 0.5`) DECISIVELY WON:**
  - **Preference Dev Accuracy:** Surged past `80%` cleanly while respecting `WA BPB = 1.7528` (`< 1.77` guard) and keeping `web_1024 = 1.0274` (`+0.0130`).
  - **`KenjiBench-20` 3-Way Blinded Judge:** **`40.0%` win share (`24/60` sole wins)** vs `SimPO+NLL` (`32.5%`) and `Step 3 SFT` (`27.5%`); **`Sense` jumped `0.5500 → 0.7667`** (`+39.4%`) and **`Persona Honesty` `0.7500 → 0.8333`**.
  - **Best-of-8 Gate Shift (`mixed_v3_1_2x → dpo_nll`):**
    - **`pass@1` acceptable:** **`11.5% → 19.5%`** (`+8.0 pp`, `23 → 39 / 200` rollouts)
    - **`Mean Sense@1`:** **`0.690 → 0.915`**
    - **Repetition loops:** **`26 → 10 / 200`** (**`-61.5%`**)
    - **`Tier-1 Clean@1`:** **`91.0% → 95.0%`** (`100% @8`)
    - **`WA-40` Hard Fail Rate:** Held at **`0.0%`**!

### The Critical Diagnosis That Unlocked Step 5:
Even after `DPO+NLL`, look at Best-of-8 failures:
- **`pass@8` only moved `56.0% → 60.0%`**—leaving **`10 / 25` prompts (`40.0%`) completely unreachable** across all 8 random seeds.
- **`semantic_drift` remained `87 / 200` (`43.5%`)**.
That proved local post-training had squeezed almost everything out of the `99.6%` encyclopedia base. Fixing semantic drift on casual prompts requires **upgrading the base model itself via public conversational Spanish mid-training (Step 5/6)**.
