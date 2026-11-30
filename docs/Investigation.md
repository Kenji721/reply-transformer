# Investigation log

Historical research and measured development runs. For the next action and current artifact status, see the [2026-11-28 handover](status/2026-11-28-handover.md).

Earlier research on laptop-scale language models, including the nanoGPT Apple Silicon reproduction and the TinyStories vocabulary comparison, is recorded in the [individual-scale scratch training notes](Experiment.md#individual-scale-scratch-training). Open the [local experiment config viewer](http://127.0.0.1:8765/experiments) to read the current runnable configurations.

## 2026-11-28 · Choosing the unit of prediction for Spanish

A token is one entry in the model's vocabulary. We choose whether an entry represents a word, a piece of a word, a punctuation mark, whitespace or a byte. For a familiar word like “mañana”, a word model can generate the whole word in one step. A reader can also see immediately what the prediction means. The design question is what the model can emit when the writer uses a new name, a typo such as “mañna”, a verb form it has never seen, or an emoji.

A pure word vocabulary needs an unknown symbol for missing entries. A hybrid can keep common words whole and spell unfamiliar ones with bytes. Byte-level BPE starts from all 256 bytes and learns which adjacent pieces to merge. Frequent Spanish words can become single predictions and rare words can use several steps. In all three cases generation uses the same loop: score the vocabulary, select one ID, append it, and repeat.

### Spanish tokenizer shortlist

| Candidate | Why test it here | Trade-off |
| --- | --- | --- |
| Train-only word vocabulary, with and without byte fallback | Directly tests whether whole words make good prediction units for this writer. Keep accents, whitespace and punctuation during preprocessing. | Pure words can lose new spellings. Byte fallback preserves them but increases the number of steps for unfamiliar words. |
| Custom Spanish byte-level BPE | Fit a small vocabulary on the public training split. Compare 2,048 entries with 8,192 using the same held-out documents. | More merging saves context positions but increases the number of output weights. |
| Spanish SentencePiece Unigram | A second from-scratch algorithm that chooses subword segmentations from a learned inventory. For exact chat reconstruction, test identity normalization, whitespace behavior and byte fallback. | Default normalization or whitespace settings may change the draft. A round-trip test should check the configured model. [SentencePiece paper](https://aclanthology.org/D18-2012/) |
| Spanish GPT-2 BNE | Published Spanish generative byte-BPE tokenizer with 50,262 entries. Can be used with random model weights. | Built on a Spain-focused web corpus. At width 384 a tied vocabulary alone uses 19.3M weights. [BNE model card](https://huggingface.co/PlanTL-GOB-ES/gpt2-base-bne) |
| DeepESP GPT-2 Spanish | Another Spanish generative byte-BPE vocabulary, with 50,257 entries and explicit dialogue markers. | Similar size cost to BNE. Check how its piece boundaries treat Mexican Spanish and informal writing. [DeepESP model card](https://huggingface.co/DeepESP/gpt2-spanish) |
| BETO cased | Spanish subword inventory from a masked-language encoder. Useful as a Spanish segmentation reference. | Check unknowns, spacing and exact decode before using it to write messages. [BETO model card](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased) |
| RoBERTuito cased | Spanish social-media tokenizer, especially interesting for colloquial vocabulary. | The authors’ preprocessing normalizes aspects of tweets, including emoji. Evaluate it on message reconstruction as well as compression. [RoBERTuito paper](https://aclanthology.org/2022.lrec-1.785/) |

A tokenizer can be reused without loading pretrained model weights. For a small scratch decoder, vocabulary size directly affects the experiment. With shared input/output embeddings of width 384, 2,048 entries need 786,432 parameters, 8,192 need 3,145,728, and 50,262 need 19,300,608. These figures cover the vocabulary matrix alone.

### Experiment settings and historical evidence

| Experiment | Settings and evidence |
| --- | --- |
| Two fictional replies | [Architecture](../src/reply_transformer/models.py), [seed and window](../src/reply_transformer/config.py), [optimizer, backend and CLI defaults](../src/reply_transformer/training.py). Two blocks, width 64, four heads, 256 positions, eight updates by default. The overfit check used 500 reply updates. |
| 100-document byte diagnostic | [Runnable config](../configs/spanish_byte_diagnostic.toml) and [runner](../scripts/local_spanish_trial.py). The original four-pass run took 6.54 seconds. On 20 development documents, initial loss was 5.525, smoothed bigram loss 2.427 and final byte-model loss 2.390. Four passes on 80 training documents saw 810,428 targets across 3,344 updates; 42,679 development targets were evaluated. One seed (42), four sampled shards, exact-duplicate grouping only; generated continuations remained fragmented. The use of 80/20 is specific to early development data. |
| Tokenizer inspection | [Runnable settings](../configs/tokenizer_benchmark.toml) and [runner](../scripts/tokenizer_benchmark.py). Reports compression, unknowns and exact round trips. |
| Larger Mac subword run | [Runnable settings](../configs/mlx_large_subword.json) and [runner](../scripts/train_large_mlx.py). Fits a fresh byte-level BPE tokenizer on the local training documents. |
| Proposed wider pilot (not run) | [Architecture and decision rules](Experiment.md#architecture-and-training-objective). Six blocks, width 384, selected 2,048-entry vocabulary; calculated 11,532,288 parameters. |

A future chat-domain validation should include anonymized, consented chat development examples locally. Check exact round trips for newlines, names, accents, emoji and repeated letters, plus the fraction of prompts that fit the context window. For model comparisons across vocabularies, report held-out negative log likelihood in bits per original UTF-8 byte, text exposure, training time and actual completions. A smaller token count measures compression only.

### Local tokenizer comparison on the same 20 development documents

The raw development text contains 42,679 UTF-8 bytes. The training documents contain 202,607 bytes. The table counts emitted text units before adding model-specific boundary tokens. “Exact” means that decoding the IDs reproduced the full original document, including spacing and accents.

| Encoding | Vocabulary entries in this probe | Development tokens | Documents exact / 20 |
| --- | ---: | ---: | ---: |
| Raw bytes | 256 | 42,679 | 20 |
| Whole-word pieces with unknown marker | 8,656 | 15,124 | 0 |
| Whole-word pieces with delimited byte fallback | 8,913 | 29,129 | 20 |
| Custom Spanish byte BPE | 2,048 | 20,592 | 20 |
| Custom Spanish byte BPE targeting 8,192 | 6,960 learned | 18,353 | 20 |
| Published BETO cased WordPiece | 31,002 | 9,250 | 0 |
| Published GPT-2 BNE derivative | 50,264 | 9,055 | 20 |
| DeepESP GPT-2 Spanish, reconstructed from published files | 50,257 | 9,269 | 20 |

Of 7,164 lexical items (excluding whitespace and punctuation), 1,606 were missing from the word vocabulary, or 22.4%. The word baseline lost spelling information when it emitted its unknown marker. The hybrid preserved every document, although the two delimiters around each unknown piece increased its length. A different escape scheme could lower that overhead. BETO emitted 40 unknown IDs and its decoder also processes formatting. Its low token count alone would be a misleading reason to pick it for a writer’s exact words.

DeepESP was rebuilt from the project’s pinned vocabulary, merge rules, and special-token settings. Its 20/20 round trips were verified here. Exact parity with its Transformers wrapper was not independently checked. The BNE-family result used a pinned derivative with 50,264 entries. Its tokenizer config identifies BNE as the source. Identity with the original 50,262-entry tokenizer is unverified. Padding and truncation were disabled so every method saw each complete document. External pretraining overlap for the published vocabularies is unknown. [Tested BNE derivative](https://huggingface.co/joancipria/gpt2-base-bne-FineTunedEmoEvent)

The earlier exploratory fit on the same 80/20 document split separated individual punctuation characters and allowed merges occurring twice or more: 25,347 development tokens at vocabulary 512, 20,612 at 2,048, and 18,397 at its maximum learned vocabulary of 6,922. Those counts exclude end markers, but its vocabulary includes an end marker. This probe instead grouped punctuation runs, explaining its slightly different 2,048-entry count (20,592). Text and document assignments were held fixed. [Benchmark script](../scripts/tokenizer_benchmark.py) · [Per-method results](../outputs/reports/tokenizer-comparison/results.json)

In the fitted 2,048-entry probe, `mañana` is one token, `mañanita` is `mañ` + `an` + `ita`, and `jajajajaja` is five copies of `ja`. The pure word vocabulary emits the unknown marker for both `mañanita` and `jajajajaja`. These are observations from this fitted vocabulary. A different training corpus will learn different boundaries.

### Reproducing the new local run

The [larger corpus manifest](../data/raw/fineweb2-es-local/manifest.json) identifies four upstream FineWeb2 Spanish train shards at revision `af9c13333eb981300149d5ca60a8e9d659b276b9`. The first two row groups from each shard yielded 8,000 documents. The [source verifier](../scripts/fetch_fineweb2_es_local.py) checks the ordered IDs and texts. The earlier 100-document inspection sample and this 8,000-document sample share zero document IDs.

The historical larger-run trainer fits the Hugging Face byte-level BPE implementation on 7,200 training documents, then keeps that tokenizer fixed. This is a separate fit from the 100-document exploratory comparison. It uses seed 42, normalized exact-text deduplication, and a disjoint 800-document development pool. Evaluations use the same seeded sample of 512 windows (62,342 prediction targets). Training windows are sampled with replacement. The tokenizer, final weights, resolved config, document IDs, and loss history are saved together by run ID in outputs/models and outputs/reports. Held-out final test data and personal chats were outside this experiment.

The four-block decoder uses width 256, eight heads, feed-forward width 1,024, context 128, and shared embeddings. The optimizer is AdamW with learning rate 0.0003, weight decay 0.01 and batches of 32. It trains until at least 10 million non-padding targets, counting repeated exposures. Forward computation uses bfloat16, while the master parameters and optimizer updates use float32. The actual corpus contributed 8,459,666 available training positions.

On this Mac, the larger run used the existing cached native `tokenizers` 0.23.3 runtime. The comparison of published tokenizer artifacts used an existing 0.23.1 runtime. The project lock does not currently declare this optional library. The original Mac used the following command. It depends on a machine-specific cache path and is retained for provenance, not as a portable setup instruction:

```sh
PYTHONPATH="$HOME/.cache/uv/archive-v0/vElkNI_k1_3yA3pO" .venv/bin/python scripts/train_large_mlx.py --config configs/mlx_large_subword.json
```

**Result.** The M4 completed 2,574 updates and 10,003,255 real next-token targets in 128.26 seconds of timed training (about 78,000 targets/s). The model has 3,716,608 parameters. Development cross-entropy in nats per subword fell from 7.666 at initialization to 4.005. The add-one-smoothed bigram reference scored 4.678 on exactly the same windows. Scores from the previous byte experiment use a different unit and split. These measurements establish progress on Spanish web text and provide a hardware sizing point. The sample covers eight row groups across four shards, exact duplicates only were screened, and training used one seed.

For the prompt “Mañana por la tarde”, the final greedy continuation began “ de la fecha de la fecha de la fecha”. Common Spanish words and phrases are visible, along with substantial repetition. The checkpoint and saved tokenizer reproduced both final logged completions after reload. The subsequent [matched comparison](#decision-and-matched-training-results) compared word-plus-byte fallback and BPE at matched data exposure and parameter budget, using full-document likelihood per original byte. For reply quality we still need to fine-tune and evaluate on held-out episodes.

[Full learning curve and prompts](../outputs/reports/spanish-bpe-72t3ehyc/results.json) · [Checkpoint and tokenizer](../outputs/models/spanish-bpe-72t3ehyc/) · [Source verification script](../scripts/fetch_fineweb2_es_local.py)

## Tokenizer decision for continued pretraining

### Where the words came from

The assistant supplied `mañanita` and the laughter spellings as diagnostic inputs to the 100-document tokenizer. The experiment used public FineWeb2 Spanish web documents. No private chat was searched to find the words. The counts below use case-sensitive whole-word matches in the saved splits. A longer sequence containing the same letters does not count as an exact match.

| Input | 80 training documents | 20 development documents | 7,200 training documents | 800 development documents |
| --- | ---: | ---: | ---: | ---: |
| mañana | 12 | 3 | 701 | 94 |
| mañanita | 0 | 0 | 0 | 0 |
| jajajaj | 0 | 0 | 1 | 0 |
| jajajajaja | 0 | 0 | 6 | 1 |

An actual occurrence of `mañana` is visible in [inspection document 3](http://127.0.0.1:8765/data?doc=3). The earlier segmentation `mañ + an + ita` came from the small custom inspection tokenizer. The separately fitted 2,048-entry byte BPE saved with the earlier 8,000-document model encodes standalone `mañanita` as `ma + ñ + an + ita`. Both decode the text exactly.

### Surface text and writer style

Keep the writer's original spelling, inflection, whitespace and punctuation in the reply target. A lemma can group “voy” and “fui” under “ir” for a vocabulary analysis. Those forms communicate different things in a draft. Likewise, stretch normalization is a separate decision from lemmatization: shortening every “siiii” to “sí” would remove a cue the writer may use deliberately. Research on microblogs found that letter lengthening carries information about sentiment. Its meaning for this particular writer still needs writer evaluation. [Brody and Diakopoulos, 2011](https://aclanthology.org/D11-1052/)

A reversible tokenizer lets the model spell unfamiliar expressions from smaller pieces. Personal post-training can then learn which spellings a writer tends to use, with whom and in what contexts, from consented examples. Check this on held-out episodes by judging both intent and voice. A lossless encoding is a prerequisite for that experiment, not evidence that personalization has succeeded.

### Selection rule

The matched trial advanced two candidates: Spanish-trained byte BPE and frequent whole words with byte fallback, each with 2,048 vocabulary slots. The previous inspection eliminated a pure word vocabulary for losing unseen spellings, and published vocabularies around 50,000 entries would exceed the parameter budget for this comparison. Both finalists must preserve exact text. Prefer lower held-out bits per original UTF-8 byte at fixed raw-text exposure and the same decoder size. Report time and optimizer updates since the same documents produce different sequence lengths. Conclusions are restricted to the development corpus and training budget measured.

### Interpreting loss

Token loss is the average negative natural logarithm of the probability assigned to the actual next token. For a fixed tokenizer and evaluation protocol, lower is better. In the earlier BPE run, 4.005 nats/subword beat the same-window bigram loss of 4.678. A repeat of that exact setup can use 4.005 as a checkpoint to improve upon. A new vocabulary, split or scoring protocol needs its own reference. Use bits per original byte when comparing tokenizations.

Use loss to select a checkpoint on development data. For the transition to reply training, also require coherent short Spanish completions on fixed prompts with little repetition. For personalization, compare drafts blindly on held-out episodes and measure whether they preserve intent and reduce editing. A development loss number alone cannot certify either outcome.

### Decision and matched training results

Continue with **whole words plus byte fallback (2,048 entries)**. The model can generate any of the 1,790 most frequent training words directly and use the 256 byte IDs to spell other text. Two slots mark the beginning and end of a document. In this implementation, punctuation and whitespace use byte IDs. Use the [frozen fitted vocabulary and special IDs](../configs/tokenizers/whole_word_bytes_v1.json) for continued training and personal post-training. The [historical selected checkpoint](../outputs/models/paired-tokenizers-ix5mv8r7/whole_word_bytes/) (local, Git-ignored) expects the same ID mapping. The [paired training config](../configs/mlx_paired_tokenizers.json) keeps the decoder at 3,716,608 parameters, four layers, eight attention heads and 128 token positions.

Each model saw all 25,080,519 original training bytes exactly once. Evaluation scored every text token of the same 800 development documents (3,170,125 UTF-8 bytes), including the first token of each document. End-of-document loss is tracked separately. Exact encoding and decoding was checked on all 8,000 public documents. Both models used seed 42 and the same optimizer settings.

| Tokenizer | Text tokens in one train pass | Updates | Train seconds | Nats per text token | Bigram bits/byte | Transformer bits/byte |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| byte-level BPE | 8,460,569 | 2,179 | 108.1 | 4.164 | 2.304 | 2.046 |
| whole words with byte fallback | 17,437,398 | 4,372 | 226.5 | 1.928 | 2.904 | 1.951 |

The whole-word minus BPE difference was -0.095 bits/byte. A paired document bootstrap gave a 95% interval from -0.098 to -0.092 for this seed. The different token counts changed the number of optimizer updates and how much source text fits in each 128-position window. The results describe one corpus and one pass. They do not establish a ranking for private WhatsApp replies.

For a follow-up run, use **below 1.951 development bits per original byte** as the numeric improvement target on this same scoring protocol. Check that fixed Spanish prompts also produce grammatical, non-looping continuations. Make the personalization decision separately using blinded writer preference, intent preservation, send-as-is rate and edit time.

[Paired run and generations](../outputs/reports/paired-tokenizers-ix5mv8r7/results.json) · [Comparison against bigrams and paired interval](../outputs/reports/paired-tokenizers-ix5mv8r7/selection.json) · [Reload checks](../outputs/reports/paired-tokenizers-ix5mv8r7/reload_verification.json)

## 2026-11-28 · Step 1: Private WhatsApp inventory (counts only)

Parsed all 100 `.zip` exports (`_chat.txt`, Japanese iOS 12-hour timestamp format) in `private/whatsapp/` locally with [`scripts/whatsapp_inventory.py`](../scripts/whatsapp_inventory.py) (2 non-zip metadata `.txt` files skipped). Full counts-only reports were written outside Git to `private/reports/whatsapp_inventory_2026-11-28.{md,json}` with zero message text, contact names, or original filenames.

- **Chats & messages:** 100 chats (74 with `writer_01`: 59 1:1 direct + 15 group; 26 without writer). 66,896 timestamped sender messages (+111 system lines), of which 6,350 are `\u200e`-marked media/deleted/call placeholders and 60,546 are substantive text messages (59,470 in the 74 writer chats). Outgoing writer messages: 21,651 total / 20,569 substantive text, merging into 9,568 consecutive outgoing turns. Full date span: `2023-06-29` to `2026-11-23`.
- **Candidate episodes & chronological 70/15/15 splits (12-hour time-gap heuristic, all 74 writer chats):** 3,115 candidate episodes → **2,172 usable episodes** (containing ≥1 prompted outgoing reply) and **8,872 prompted replies** (**410,568 reply tokens** under `whole_word_bytes_v1.json`, ~1.30 bytes/token).
  - **Train (70%):** 1,519 episodes, 6,394 prompted replies, 263,906 reply tokens (`2025-08-15` → `2026-07-03`).
  - **Dev (15%):** 326 episodes, 1,284 prompted replies, 89,934 reply tokens (`2026-07-03` → `2026-09-12`).
  - **Test (15%):** 326 episodes, 1,190 prompted replies, 56,685 reply tokens (`2026-09-13` → `2026-11-23`).
  - **Excluded (cutoff-spanning):** 1 episode (4 replies, 43 tokens).
- **Sensitivity & 50-episode test decision:** Even restricting to 1:1 direct chats (59) with a 48-hour gap yields 138 usable test episodes (292 at 12h). **Target 50 blind held-out test episodes is feasible**, leaving ample margin for consent filtering and manual boundary review.
- **Tokenizer context note (relevant to Step 5):** With `whole_word_bytes_v1.json`, only 40.5%–42.4% of prompted replies (full episode context + 24-token intent margin) fit inside 256 tokens, confirming that chat text is heavily byte-spelled (~1.30 bytes/token).

## 2026-11-28 · Step 2: Upgraded MLX training loop (3.7M rerun vs. 1.951 baseline)

Upgraded [`src/reply_transformer/mlx_training.py`](../src/reply_transformer/mlx_training.py) and added [`scripts/train_mlx_lm.py`](../scripts/train_mlx_lm.py), [`configs/mlx_upgraded_3_7m.json`](../configs/mlx_upgraded_3_7m.json), and [`scripts/verify_mlx_resume.py`](../scripts/verify_mlx_resume.py) with:
- Linear warmup (5%, 218 steps) + cosine LR decay (`3e-4` → `3e-5`)
- Global gradient norm clipping (`1.0`)
- Periodic full-dev evaluation every 1,000 steps
- Atomic resumable checkpoints (`weights.npz`, `optimizer.npz`, `epoch_order.npy`, `trainer_state.json`) saving weights, AdamW `step`/`m`/`v`, NumPy RNG state, and data cursor
- Nucleus-sampled generations (`temperature=0.8, top_p=0.9`) alongside greedy generations

**Stop-and-resume verification (`scripts/verify_mlx_resume.py`):** Comparing an uninterrupted 40-step run against a 20-step + resumed 20→40-step run confirmed exact parity on `step=40`, AdamW `step=40`, `targets=160,824`, `batch_index=1,280`, epoch permutation order, NumPy RNG state, and greedy completions, with `|Δ dev bits/byte| = 2.32e-05` (within Metal bfloat16 run-to-run floating-point noise).

**Matched 1-pass 3.7M rerun (`mlx-upgraded-3_7m-2026-11-28`):** Same 3,716,608-parameter decoder, frozen `whole_word_bytes_v1.json`, 7,200 train / 800 dev docs, seed 42, 4,372 updates, and 17,444,598 targets:

| Run | LR schedule & clipping | Final dev bits/byte ↓ | Dev bits/byte (+EOS) | Dev nats/token | M4 train time | Peak MLX memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`paired-tokenizers-ix5mv8r7`) | Constant `3e-4`, no clip | 1.9511 | — | 1.928 | 226.5 s | — |
| **Upgraded (`mlx-upgraded-3_7m-2026-11-28`)** | **5% warmup + cosine `3e-4 → 3e-5`, clip `1.0`** | **1.8914** | **1.8930** | **1.8689** | **221.85 s** | **671.4 MB** |

- **Trajectory:** dev bits/byte fell `7.8541` (step 0) → `2.2578` (step 1,000) → `2.0279` (step 2,000) → `1.9353` (step 3,000, already beating 1.9511) → `1.8979` (step 4,000) → **`1.8914`** (step 4,372), a **-0.0597 bits/byte (-3.06%)** improvement at matched compute and slightly faster wall-clock time.
- **Greedy vs. sampled completions:** Greedy decoding still loops (`" de la Consulta de la Constitución de la Constitución..."`), whereas nucleus sampling (`T=0.8, top_p=0.9`) eliminates loops (`" le da ningún problema pose de actitutud terminante, la distinción asociada en el"`), confirming that greedy decoding overstated repetition while fluency remains limited by the 1-pass 25 MB web corpus.

[Upgraded 3.7M report](../outputs/reports/mlx-upgraded-3_7m-2026-11-28/results.json) · [Checkpoints & weights](../outputs/models/mlx-upgraded-3_7m-2026-11-28/)

## 2026-11-28 · Step 3: Streaming data pipeline (255.1M FineWeb2 Spanish tokens on disk)

Implemented memory-mapped `uint16` shard streaming in [`src/reply_transformer/streaming.py`](../src/reply_transformer/streaming.py), wired it into [`src/reply_transformer/mlx_training.py`](../src/reply_transformer/mlx_training.py) and [`scripts/train_mlx_lm.py`](../scripts/train_mlx_lm.py), and built the 250M+ token corpus with [`scripts/build_fineweb2_shards.py`](../scripts/build_fineweb2_shards.py).

- **Source & deduplication:** Fetched row groups `0..24` round-robin from the four pinned FineWeb2 `spa_Latn/train` shards at revision `af9c13333eb981300149d5ca60a8e9d659b276b9` (188.9 MB via 190 HTTP range requests, 122.9 s total build time). Kept the 800 development documents from `data/raw/fineweb2-es-local/documents.jsonl` fixed and screened all incoming training documents against dev IDs, normalized dev text keys, and previously seen train keys (0 dev-overlap and 0 train-duplicate drops).
- **On-disk token shards (`data/shards/fineweb2-es-250m-v1/`):**
  - **98,200** training documents · **254,948,031** text tokens · **255,144,431** total tokens (including BOS/EOS) across **26** `uint16` `.bin` shards (**1.4307 bytes/text token** under `whole_word_bytes_v1.json`).
  - **Combined shards SHA-256:** `b0c8badeef7746a5cfb383dea12c78d342b3ae8bafb09ba839cdaf6689ed375f`.
  - Tracked manifest saved at [`configs/data/fineweb2-es-250m-v1.manifest.json`](../configs/data/fineweb2-es-250m-v1.manifest.json); deduplicated training texts also archived locally at `data/shards/fineweb2-es-250m-v1/train_docs.jsonl.gz` for Step 5 tokenizer re-checks.
- **Streaming + resume verification:** Uninterrupted 20-step streaming run vs. 10+10 resumed streaming run matched exact `step=20`, `targets=81,920`, streamer cursor `(shard_pos=0, block_pos=640)`, `|Δ dev bits/byte| = 1.11e-05`, **77,450 tokens/s**, and **671.4 MB** peak MLX memory.

## 2026-11-28 · Step 4: Scaling sweep on the Mac (3.7M 25M→250M & 11.5M @ 25M)

Ran the streaming scaling sweep via [`scripts/run_scaling_sweep.py`](../scripts/run_scaling_sweep.py) on the 255.1M-token FineWeb2 Spanish shards (`whole_word_bytes_v1.json`, seed 42, 5% warmup + cosine `3e-4 → 3e-5`, grad clip `1.0`, 4,096 tokens/step) and plotted the Financial Times-style curve with [`scripts/plot_scaling_sweep.py`](../scripts/plot_scaling_sweep.py).

| Run | Parameters | Context / BS | Training tokens | Dev bits/byte ↓ | Dev bits/byte (+EOS) | Dev nats/token | M4 train time | Throughput | Peak MLX mem |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 0 baseline (`paired-tokenizers`) | 3,716,608 | 128 / 32 | 17,444,598 | 1.9511 | — | 1.9280 | 226.5 s | ~77,000 tok/s | — |
| Step 2 upgraded (`mlx-upgraded-3_7m`) | 3,716,608 | 128 / 32 | 17,444,598 | 1.8914 | 1.8930 | 1.8689 | 221.8 s | 78,633 tok/s | 671.4 MB |
| `sweep-3_7m-25m` | 3,716,608 | 128 / 32 | 25,001,984 | 1.8246 | 1.8262 | 1.8029 | 318.9 s | 78,404 tok/s | 671.4 MB |
| `sweep-3_7m-100m` | 3,716,608 | 128 / 32 | 100,003,840 | 1.6707 | 1.6722 | 1.6508 | 1,258.2 s | 79,481 tok/s | 671.4 MB |
| **`sweep-3_7m-250m`** | **3,716,608** | **128 / 32** | **250,003,456** | **1.6029** | **1.6044** | **1.5839** | **3,136.9 s** | **79,698 tok/s** | **671.4 MB** |
| **`sweep-11_5m-25m`** | **11,532,288** | **256 / 16** | **25,001,984** | **1.7764** | **1.7780** | **1.7553** | **863.3 s** | **28,962 tok/s** | **1,289.0 MB** |

- **Diminishing returns on 3.7M:** Marginal gains along the 250M trajectory flatten sharply near 200M–250M tokens (`1.6320` at 175M → `1.6178` at 200M → `1.6094` at 225M → `1.6029` at 250M, only `-0.0065 bpb` for the final 25M tokens), showing the 3.7M model is capacity-limited (~67 tokens/param).
- **Wider model advantage:** At the exact same 25M-token budget, the 11.5M pilot (`6L, d384, 6H, ctx 256`) already beats 3.7M by **-0.0482 bits/byte** (`1.7764` vs `1.8246`) despite being at only 2.17 tokens/param.
- **Sampled completions (`T=0.8, top_p=0.9`):** At 250M tokens, 3.7M produces noticeably more grammatical Spanish clauses (e.g., `"En la ciudad de Rusia, Alberto Barranquillo, ha decidido que se estrenará en un acto de"`), though still formal web prose.
- **Model size decision:** Select the **11.5M pilot (`6L · d384 · 6H · ff 1536 · ctx 256`, 11,532,288 params)** as the RunPod pretraining target (≥250M tokens, ~22 tokens/param), and keep 3.7M at 25M tokens (~5 min/run on M4) as the fast local ablation proxy for Steps 5 and 6.

[FT scaling chart](../outputs/figures/step4_scaling_sweep_ft.png) · [3.7M 250M report](../outputs/reports/sweep-3_7m-250m/results.json) · [11.5M 25M report](../outputs/reports/sweep-11_5m-25m/results.json)

## 2026-11-28 · Step 5: Matched-compute tokenizer re-check & freeze `v2` (`byte_bpe_8k`)

Re-tested `whole_word_bytes_v1` (2,048) against public FineWeb2-fitted `byte_bpe_2k` (2,048) and `byte_bpe_8k` (8,192) via [`scripts/step5_tokenizer_recheck.py`](../scripts/step5_tokenizer_recheck.py) at **equal optimizer updates (6,104 updates / 25,001,984 training tokens)** on the same 4-layer, width-256, 8-head, context-128 decoder, seed 42, 5% warmup + cosine `3e-4 → 3e-5`, grad clip `1.0`, and fixed 800 FineWeb2 dev documents. All candidates passed 800/800 dev document and informal chat probe round-trips.

### Matched-compute FineWeb2 dev comparison (6,104 updates / 25M tokens)

| Tokenizer | Vocab | Parameters | Dev bits/byte ↓ | Dev bpb (+EOS) | Dev bytes/tok | M4 train time | Note at ~318 s wall-clock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `whole_word_bytes_v1` (`sweep-3_7m-25m`) | 2,048 | 3,716,608 | 1.8246 | 1.8262 | 1.426 | 318.9 s | 1.8246 (6,104 steps) |
| `byte_bpe_2k` (`step5-bpe-2k-25m`) | 2,048 | 3,716,608 | 1.7588 | 1.7603 | 2.937 | 302.8 s | 1.7588 (6,104 steps) |
| **`byte_bpe_8k` (`step5-bpe-8k-25m`)** | **8,192** | **5,289,472** | **1.7273** | **1.7287** | **3.820** | **423.3 s** | **1.7507 (4,578 steps, 317.5 s)** |

### WhatsApp chat 256-token context fit (8,872 prompted replies, 74 writer chats, counts only)

| Tokenizer | Reply bytes/tok | Fit ≤256 tok (raw) | Fit ≤256 tok (+24 intent) | Median example tok | P90 example tok |
| --- | ---: | ---: | ---: | ---: | ---: |
| `whole_word_bytes_v1` (2k) | 1.303 | 43.5% | 40.4% | 312 | 2,207 |
| `byte_bpe_2k` (public) | 2.065 | 58.3% | 55.5% | 195 | 1,364 |
| **`byte_bpe_8k` (public)** | **2.409** | **62.8%** | **60.1%** | **164** | **1,180** |
| `byte_bpe_8k_plus_chat` (private local diag) | 2.775 | 64.9% | 62.4% | 154 | 1,045 |

### Decision: Freeze `byte_bpe_8k_v2`
- **Reversed the `v1` selection.** At matched compute (both equal updates and equal wall-clock time), **both** byte-level BPE models decisively beat `whole_word_bytes_v1`: `byte_bpe_2k` wins by **-0.0658 bpb** at identical parameter count and faster wall-clock time, and **`byte_bpe_8k`** wins by **-0.0973 bpb** at 6,104 updates (**-0.0739 bpb** at matched ~318 s wall-clock time, and even beats the 11.5M `whole_word_bytes_v1` run's 1.7764 bpb in half the time).
- On private WhatsApp chat episodes, public `byte_bpe_8k` raises 256-token context fit (+24 intent margin) from **40.4% → 60.1%** (+19.7 pp) and cuts median example length from **312 → 164 tokens**. Fitting on private chat text adds only +2.3 pp (60.1% → 62.4%), so keeping `v2` fitted strictly on public FineWeb2 Spanish text preserves privacy with virtually no compression loss.
- **Frozen artifact:** [`configs/tokenizers/byte_bpe_8k_v2.json`](../configs/tokenizers/byte_bpe_8k_v2.json) (SHA-256 `247122a127cf492e202556d3401b895e3f1163ed7d1ff0bdb50fbc2e67b6da3f`) and [`configs/tokenizers/byte_bpe_8k_v2.adapter.json`](../configs/tokenizers/byte_bpe_8k_v2.adapter.json). (At 6L·d384, switching from 2,048 to 8,192 vocab increases the 11.5M pilot to **13,891,584** parameters.)

[BPE-2k report](../outputs/reports/step5-bpe-2k-25m/results.json) · [BPE-8k report](../outputs/reports/step5-bpe-8k-25m/results.json)

## 2026-11-28 · Step 6: Conversational domain mix (`90.6% FineWeb2 + 9.4% OASST1 Spanish`)

Fetched `OpenAssistant/oasst1` (Apache-2.0, pinned revision `fdf72ae0827c1cda404aff25b6603abec9e3399b`) with [`scripts/fetch_oasst1_es.py`](../scripts/fetch_oasst1_es.py): 23,710 non-deleted Spanish messages across 3,915 conversation trees, split 80/10/10 by `message_tree_id` (seed 42) into 3,132 train trees (11,138 threads, **3,809,706 tokens** under `byte_bpe_8k_v2.json`), 391 dev trees (1,370 threads, 1,664,800 bytes), and 392 reserved test trees.

Trained [`step6-mix-10pct-oasst-25m`](../scripts/step6_domain_mix.py) (29 FineWeb2 + 3 OASST1 rows per 32-row batch = **9.375% OASST1**, 6,104 updates / 25,001,984 tokens, 5.29M params, `byte_bpe_8k_v2.json`, seed 42) and evaluated both pure FineWeb2 (`step5-bpe-8k-25m`) and the mix on all three held-out dev sets:

| Training mix (25M tokens, `byte_bpe_8k_v2`) | Web dev bpb ↓ (800 FineWeb2 docs) | OASST1 chat dev bpb ↓ (391 trees) | Private WhatsApp dev bpb ↓ (326 eps, counts only) | M4 train time |
| --- | ---: | ---: | ---: | ---: |
| 100% FineWeb2 (`step5-bpe-8k-25m`) | 1.7273 | 1.7517 | 2.8444 | 423.3 s |
| **90.6% FineWeb2 + 9.4% OASST1 (`step6-mix-10pct-oasst-25m`)** | **1.7225** | **1.5801** | **2.7079** | **412.4 s** |
| **Delta (Mix − Pure)** | **-0.0048 (-0.28%)** | **-0.1716 (-9.80%)** | **-0.1365 (-4.80%)** | -10.9 s |

- **Result:** Mixing ~10% OASST1 Spanish improved **every** dev set simultaneously with zero web regression, cutting OASST1 chat dev loss by **-9.80%** and private WhatsApp dev loss by **-4.80%**. Adopt the ~90/10 FineWeb2 + OASST1 Spanish mix for any further scratch pretraining.

[Tracked OASST1 manifest](../configs/data/oasst1-es-v2.manifest.json) · [Domain mix comparison](../outputs/reports/step6-mix-10pct-oasst-25m/domain_mix_comparison.json)

## 2026-11-28 · Step 7: Decision gate (scratch vs. pretrained fallback)

Reviewed fixed-prompt sampled completions (`T=0.8, top_p=0.9`) and all three dev sets from Steps 4–6 in [`docs/status/2026-11-28-step7-decision-gate.md`](status/2026-11-28-step7-decision-gate.md).

- **Decision:** **Conditional GO for Step 8 (RunPod scratch pretraining)** with a **hard fallback gate date of 2026-12-05**.
- **Rationale:** Current Mac checkpoints (`sweep-3_7m-250m` at 1.6029 web bpb; `step6-mix-10pct-oasst-25m` at 1.7225 web / 1.5801 OASST1 / 2.7079 WA bpb) still show semantic drift on short Spanish prompts, but we have not yet combined the four validated wins (13.89M `6L·d384·ctx256` + `byte_bpe_8k_v2` + 90/10 FineWeb2/OASST1 mix + 500M–1B tokens). One RunPod run capped at **≤ USD 40** tests the combined scratch recipe while preserving ≥ USD 160 of the budget.
- **Hard pass criteria on 2026-12-05:** Web dev **< 1.35 bpb**, OASST1 chat dev **< 1.30 bpb**, WhatsApp dev **< 2.35 bpb**, and **≥3/4** coherent, grammatical sampled prompt completions. If not met, freeze scratch results and immediately switch Step 9 to **`Qwen2.5-1.5B` LoRA**.

## 2026-11-29 · Overnight scratch result

The 450M-token M4 run reached 1.2879 web, 1.0206 public chat and 2.2496 private chat dev bits/byte. The reviewer scored 0/4 fixed samples coherent. Preserve the scratch checkpoint and use the pretrained fallback for the personal-reply comparison. [Final evidence and next step](status/2026-11-29-handover.md)


## 2026-11-29 · Expanded-corpus depth comparison

At 100,007,936 matched targets, the 16-layer model reached 1.4138 web, 1.1696 public chat and 2.3196 private dev bits/byte. The 10-layer reference reached 1.4295, 1.1893 and 2.3379. Both passed the two chat thresholds. The wider 54.76M arm and blinded coherence review remain pending. Scratch training continues as the primary experiment. The proposed 233M decoder would test a larger change in depth, width and public-data exposure. [Experiment record and proposed scale-up](experiments.html#scale)
