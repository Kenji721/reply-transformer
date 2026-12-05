# Step 9 Local Reply Fine-Tuning Pilot

**December 1, 2026 · Plan based on the Gemini 4 Neon (High) review**

Run one diagnostic pilot to find out whether training on the writer’s actual replies improves the 176.2M Spanish scratch model. Use the Mac’s M4 and keep the chats, manifests, predictions, and tuned weights local. The 4B-token checkpoint remains unpromoted under the Step 8 gate. The pilot uses no cloud compute. Reserve Qwen2.5-1.5B LoRA for the final comparison.

## Starting point

The selected checkpoint completed 4B training tokens. On 326 chronological WhatsApp development episodes, it scored 1.986 bits per byte (BPB) at 256 tokens and 1.902 at 1,024 tokens. Both scores cover the whole episode. The reply-only baseline is pending. The model passed 2 of 4 fixed Spanish continuation prompts with sampling and 0 of 4 with greedy decoding. The Step 8 threshold was 3 of 4.

- [Frozen model weights](../../outputs/models/runpod-176m-4b-es-v1/checkpoints/best/model.pt) and [trainer state](../../outputs/models/runpod-176m-4b-es-v1/checkpoints/best/trainer_state.json)
- [Public training report](../../outputs/reports/runpod-176m-4b-es-v1/results.json) and local private evaluation
- [Data contract](../DataContract.md) and [Step 8 decision criteria](2026-11-29-runpod-step8-plan.md)

## 1. Audit and freeze the splits

Group complete episodes per writer. Target a chronological 70% train, 15% development, and 15% final test split by episode count. Keep quoted messages, replies, and exchanges that resume on later days together. Combine consecutive outgoing bubbles that form one answer. Derive intent only from what was available before the writer replied. Set aside episodes that cross a cutoff or lack a reliably attributable target.

Check exact and near-duplicate replies across splits before freezing assignments. Run the overlap audit locally and exclude matching train or development items when needed to protect the final test. Keep test text out of tuning and manual review.

Save private, versioned manifests with pseudonymous group IDs, source revision, assignment rules, and SHA-256 hashes. Record realized counts per writer, date ranges, and exclusions by reason. Verify chronological order, zero shared episode IDs or source message IDs, and no unresolved cross-split near copies. The audit is complete when the manifest hashes and counts can be reproduced independently.

Use per-writer chronological cutoffs as specified in the data contract. Record the first and last source timestamps of every group. Resolve shared source messages and quote links before assignment. If earlier train or development data has already been used, keep it out of the new final test. Record what the export format can establish about cross-day links and what remains uncertain.

Define the overlap rule before comparing splits. Repeated acknowledgments such as “sí” or “👍” are expected in independent exchanges. A shared source message, a copied context/reply pair, or a distinctive near-copy requires investigation. Record normalization, matching thresholds, exclusion granularity and residual overlaps in the audit. Record the target-bubble merge rule, join delimiter, treatment of missing media and the provenance of intent. Report eligible replies and reply tokens alongside episodes, with unavailable counts identified explicitly.

## 2. Validate preprocessing and score the frozen base

Use the frozen 8K byte BPE, the same tagged context and intent format for base and pilot, and the original reply text, including emoji, punctuation, and informal spelling. Check tokenizer round trips and target alignment on fictional fixtures covering accents, multiple bubbles, quoted replies, and emoji. Mask context, intent, and padding. Include the reply end token (EOS) in the training loss.

Trim the oldest context turns first. Preserve the intent, essential quoted text, and the complete reply plus EOS. Set aside examples that still exceed the context limit or lose essential context. Record counts and reasons at 256 and 1,024 tokens. Use the same eligible replies for the primary cross-context comparison and record any additional 1,024-token coverage separately.

Before training, score the frozen base on reply tokens at both contexts and record development counts, raw UTF-8 reply bytes, and the checkpoint and tokenizer hashes. Compute reply-text BPB as the sum of negative log probabilities in bits for reply text divided by its UTF-8 byte count. Record EOS loss separately. Establish comparable FineWeb and OASST development BPB for the public regression check.

Use the development replies eligible at both context lengths for the primary 1,024-token advancement check. Use the frozen membership for both checkpoints. Report the extra 1,024-only replies separately and break down BPB by writer and reply length where counts permit.

## 3. Train one bounded pilot on the M4

Start from the frozen checkpoint and use the audited training split. Gemini’s proposed settings are BF16, AdamW with learning rate `2e-5` and weight decay `0.01`, a cosine schedule with 5% warm-up, gradient clipping at 1.0, micro-batch 1, 16 accumulation steps, and context 1,024. Use activation checkpointing if memory pressure warrants it. Verify a short train, save, and resume cycle before committing to the run.

Start with one epoch and cap training at four wall-clock hours. Check projected runtime early and allow a second epoch only if development reply BPB improves and it fits the cap. Save the best development checkpoint and a resumable checkpoint at epoch boundaries. Set any intermediate save interval from the realized updates per epoch and measured runtime. A 200-update interval could exceed the whole run. Preserve the optimizer, scheduler, data order, and RNG state. Log the actual updates, reply tokens, epochs, runtime, and peak memory.

## 4. Blind-review development replies

Compare the frozen base with the best pilot checkpoint on at least 40 paired development prompts, stratified by writer when the data supports it. Freeze the prompt set, decoding settings, seeds, and rubric before generation. Gemini proposed temperature 0.7, top-p 0.9, a 128-token generation cap, and an EOS stop. Use the same settings and per-example seeds for both models.

Randomize A/B order and hide model identities until each pair has been scored for preference, standalone acceptability, repetition, and topic drift. Define invalid prompts before unblinding and keep at least 40 valid pairs. Require at least 20 non-tied pairs to make a preference decision. Treat a review below either minimum as inconclusive. Compute the win rate over non-tied pairs and acceptability and failure rates over all valid pilot replies.

Report wins, losses, ties and denominators. Count a reply with both repetition and topic drift once in the combined failure rate. At the minimum sample size, 13 wins among 20 non-tied pairs reaches the preference threshold, and six failures among 40 valid replies misses the failure threshold. Interpret these as pilot decisions. Report EOS loss, generated reply lengths and generation-cap hits alongside the blinded scores to help explain early stops or runaway replies. Learning the input format can improve BPB and preference even when few replies are usable.

## 5. Decide whether to advance

| Development check | Required result |
| --- | --- |
| Reply-text BPB at 1,024 tokens | Improves by at least 0.15 versus the frozen base |
| Blinded preference | Pilot wins at least 65% of non-tied pairs |
| Standalone reply acceptability | At least 50% of valid pilot replies are acceptable |
| Repetition or topic drift | Affects fewer than 15% of valid pilot replies |
| Public regression on FineWeb and OASST | Each BPB increase is below 0.15 on the matched evaluation |

Advance only if every threshold passes. Freeze the pilot as the scratch candidate and use the untouched final test for the later Qwen comparison. If the pilot fails, archive the scores and failure modes and retain the frozen scratch checkpoint. Keep the final test sealed for the planned comparison.

## Optional follow-up experiment with Luna

Luna can supply candidate responses to fictional Spanish conversations with an explicit writer intent. Start with situations that admit several reasonable answers, such as an invitation the writer wants to decline, a request needing clarification, or a message needing only an acknowledgment. Ask for one natural reply per context and intent. Have the writer accept, edit or reject each candidate for tone and factual commitments. Preserve the original candidate, the reviewed version, the decision, and the model and prompt version. Use only accepted or edited replies as targets.

For a text-to-questions workflow, give Luna a fictional source such as “El taller empieza el sábado a las diez. Hay que llevar una libreta.” It can generate both a grounded question (“¿Qué llevo?”) and one the text leaves open (“¿Cuánto cuesta?”). For the latter, an appropriate candidate is “No sé cuánto cuesta, déjame preguntar.” The writer should approve the offer to ask, or edit it to “No sé cuánto cuesta.” Give Luna the intended action when it matters. Keep the source, question and intent available to the student at inference if the target depends on them.

Use the data contract’s scenario-level 80/10/10 split with seed 42 before generating paraphrases. Keep each scenario and all its variants together. Use invented situations and details for the teacher request. Keep WhatsApp messages, derived prompts, and real development and test examples local. Report fictional-scenario scores separately from personal-reply scores.

After the real-only pilot, run the teacher-only comparison from the same frozen checkpoint, as specified in the [experiment design](../Experiment.md). Match supervised reply-token budgets, keep the update schedule comparable, and record unique targets, repetitions and actual updates in each arm. Score both arms on the same real development prompts, blind the writer to the source of each prediction, and record invented commitments and edits needed. This tests whether reviewed fictional examples alone can teach the model to draft replies the writer would send. A later mixed-data arm could test their incremental value. Reserve the 50 blinded final episodes for the planned comparison including Qwen, subject to qualifying fresh held-out data.

## Step 1 audit status · December 1, 2026

The local audit processed 100 exports for one inferred target writer. The table counts candidate replies before consent filtering, redaction, intent annotation and context-length checks. Token counts use the frozen 8K tokenizer and exclude EOS.

| Provisional partition | 48-hour groups | Candidate replies | Reply-text tokens |
| --- | ---: | ---: | ---: |
| Train | 678 | 5,786 | 134,801 |
| Development | 147 | 951 | 15,669 |
| Retrospective holdout | 150 | 843 | 22,568 |

Of 1,020 groups containing candidate replies, the audit excluded 9 that crossed a cutoff, 30 with timestamp inversions and 6 for overlap. A further 326 runs lacked an attributable target under the provisional rule. The 48-hour rule kept 2,353 adjacent cross-day message pairs together. Those are timing-based links. The parser recovered no verified quote references. Of 1,195 short exact cross-split reply pairs, five also had matching full preceding episode context. Three longer exact reply pairs qualified for exclusion. No longer near copies were found by the implemented candidate search. Cross-split source-message intersection was empty.

The historical tokenizer-extension fit used 36,892 message IDs, and historical model development scoring used 8,922. Neither set overlaps the retrospective holdout by source ID. Earlier aggregate tokenizer and context-fit measurements did include held-out material and informed the context-window decision. Reserve newly collected consented episodes after a prospectively recorded cutoff if the final Qwen comparison requires a genuinely untouched test.

[Audit script](../../scripts/audit_step9_provisional.py) · Private group and target manifest · Private counts, exact dates, matching rules and source hashes

## Luna calibration workflow · implemented

The [six fictional calibration scenarios](../../examples/luna_tone_pilot.jsonl) each contain two drafts generated by gpt-5.6-luna. They are demonstrations for eliciting tone. The writer can choose either draft, edit one, or reject both. The initial review sheet contains one pending decision per scenario. Edit its decision field to `accept`, `edit` or `reject`. For accept/edit, copy the candidate’s variant name and enter the actual wording in `edited_reply` for an edit. Use `tone_note` for a preference the writer wants reused. The candidate hash ties each decision to the wording that was reviewed.

Use the [review CLI](../../scripts/luna_reply_review.py) from the repository root. This command exports accepted and edited calibration examples with any writer notes for the next Luna session. With zero approvals it reports zero exports.

```sh
python3 scripts/luna_reply_review.py brief [local input files] [local output file]
```

Give the [teacher instructions](../../prompts/luna_reply_teacher.md) and approved brief to Luna, then try new fictional exchanges with comparable intents. Have the writer judge whether each is sendable and edit where needed. Use separate examples for friends, coworkers and unfamiliar recipients before inferring a general preference. A correction to a scheduling promise changes meaning and should be recorded separately from a choice about punctuation or warmth.

For a training batch, author new fictional originating scenarios with stable scenario_id, context and intent fields. Run the CLI’s `split` command on those inputs before Luna generates drafts. Use the resulting manifest with `prepare --manifest` and `train-rows --manifest`. Only accepted or edited training-partition rows export to context/intent/reply JSONL. Calibration examples and held-out scenarios are reserved. The resulting JSONL is an input for the planned 8K BPE preprocessing and reply-only trainer.

## Private data readiness

A [readiness audit](../../scripts/qa_step9_readiness.py) found 108 of 975 active groups in group chats with potentially ambiguous recipients and 655 containing a parser-marked placeholder. These indicators can overlap. It sampled 50 between-group and 50 within-group cross-day boundaries from training/development for local semantic review. The counts report, quarantine list and review sample contain metadata only. The audit could verify consent and redaction for zero groups. The fictional teacher workflow can proceed while the writer identifies the eligible private scope.

## Tone calibration from actual replies

Start with the writer’s observed replies in local direct conversations. The private paired examples show eight exchanges from eight different chats in the provisional training partition. Each shows the immediately preceding incoming bubble and the subsequent outgoing reply. The initial scan included 4,250 such pairs across 42 direct chats, with a maximum two-hour response gap; no language filter was applied. Median reply length was six whitespace-delimited words, 1,195 replies had at most three words, and 2,272 used multiple outgoing bubbles. These measurements describe this slice only.

Use the real exchanges as the reference for tone and bubble structure, keeping private text local. The existing replies already supply the writer’s wording. Select Spanish exchanges and verify conversational context, redaction and consented scope before using individual pairs as training targets. Luna’s fictional drafts remain optional comparison data. Generic calibration questions are unnecessary to begin this review.

## Multiturn preprocessing and grounded teacher pilot

The [multiturn preprocessor](../../scripts/prepare_step9_multiturn.py) reconstructs ordered contact and writer turns from the pinned provisional training manifest. It keeps bubble boundaries, withholds the target from context-only annotation, and stores historical replies in a separate private file. The annotation view uses a fixed 768-token budget independent of the answer. Supervised coverage is measured separately at 256 and 1,024 tokens with empty intent. The private preprocessing report records the split, source and tokenizer hashes, counts, exclusions and limits. Keep private WhatsApp text local. The current step produced material for review; the consent/redaction and boundary decisions still apply.

Treat event/topic, writer preferences and writer style as separate inputs. For a retrospective topic supplied by the writer, attach an explicitly labeled annotation to the review, and keep it out of historical prompt reconstruction and held-out scoring. An earlier mention in the same chat can help a reviewer locate context. It establishes a connection only when the text or the writer supports it. For actual drafting, allow the writer to supply the missing topic or preference in the current request.

The [personal packet builder](../../scripts/build_luna_persona_packets.py) selects explicit fact IDs from Obsidian and a Notion snapshot for each invented incoming conversation. Use contemporaneous references for historical questions. The current identity, goals and values snapshot is for present-day fictional prompts. Refresh named sources when personal information changes. No live Notion or vault access is needed by the teacher.

The [multiturn teacher prompt](../../prompts/luna_multiturn_reply.md) and [fictional fixtures](../../examples/luna_multiturn_fictional.jsonl) specify reply, private clarification and skip decisions. The pilot review displays five first-person drafts and one private clarification from gpt-6-luna. The batch directory includes source references, input scenarios, grounded packets, generated candidates and model/prompt provenance. The [review utility](../../scripts/review_luna_persona_batch.py) checks input identity, the decision schema and cited fact IDs. Writer review assesses factual entailment, tone and whether the writer would send the message. Kenji subsequently accepted all five outgoing calibration drafts. These six cases are calibration examples. Future training and evaluation scenarios need originating-scenario splits before generation. Train on the reviewed reply plus EOS, with the same accessible facts and earlier conversation in the student input. Keep private clarification requests outside the outgoing-reply target set.

## Approved synthetic examples and first gradient update

Kenji accepted the five outgoing replies in the first personal teacher batch. The writer decision log records those decisions and excludes the private artist clarification. The [exporter](../../scripts/export_luna_reply_targets.py) preserves the available conversation and personal facts as input. Its training mode checks each packet against the frozen training manifest. Its calibration mode supports a disposable pipeline check.

The [supervised smoke script](../../scripts/smoke_step9_supervised.py) started from the 4B-token checkpoint and took one local MPS AdamW update using all five approved examples. It masked 376 prompt tokens and supervised 121 reply tokens plus 5 EOS tokens. Token-weighted loss before the step was 1.035363 nats. The base file's SHA-256 was identical before and after. The saved model is a separate calibration artifact; restart substantive experiments from the original base. Optimizer state and held-out quality were outside this check. Run report

For batch 2, twenty new originating scenarios were frozen with seed 42 into 16 train, 2 development and 2 test. Luna 6 received only the training packets and the five approved examples as guidance. The batch 2 review contains twelve outgoing candidates and four private clarification requests. None of those candidates were part of the first update. Keep the development and test origins reserved. Check whether a proposed answer generalizes a learning habit into advice for someone else before accepting it as the writer's own choice.

## Next session

Continue Step 1. Identify the consented source scope, then check the parser’s placeholder handling, writer and addressee attribution, bubble merging and a local sample of pre-holdout episode boundaries. Document how ambiguous long-gap and quote continuations are handled, apply local redaction, and regenerate the eligible split counts and overlap checks. Record which dates qualify for a prospective final test. Keep the present manifest provisional. Stop after reporting the freeze decision and wait for **next** before baseline scoring or training.


## Steps 2–4 execution status · December 1, 2026

Preprocessing and the frozen-base reply baseline are complete for the provisional diagnostic pilot. [Preprocessing script](../../scripts/preprocess_step9_pilot.py) · aggregate preprocessing report · [baseline script](../../scripts/eval_step9_baseline.py) · baseline report. No holdout groups were seen. Consent and redaction review remain pending.

The bounded M4 [pilot training](../../scripts/train_step9_pilot.py) completed 96 updates; its training report and evaluation record the measurements. The base checkpoint hash remained unchanged.

[Blind generation](../../scripts/generate_step9_blind_review.py) produced 40 pairs; generation statistics are available. The [renderer](../../scripts/render_step9_blind_review.py) produced the private HTML review sheet. Writer scoring and the advancement decision remain pending.


## Step 9 v2 cleaning, re-training, LLM judge & annotation UI · December 2, 2026

v1 was superseded after an audit found Japanese locale boilerplate in approximately 74.1% of train/dev records, 3.6% non-boilerplate Japanese replies and Japanese in 2/40 blind outputs. The [preprocessor](../../scripts/preprocess_step9_pilot_v2.py) removed 2,068 train / 384 dev boilerplate bubbles, excluded 1,437 / 209 Japanese-script examples, 116 / 28 unseen-media triggers and 6 empty train replies. The v2 aggregate report records 3,844 clean train examples (54,678 reply tokens), 587 common dev replies (9,579 tokens), 2 1,024-only dev replies, zero remaining Japanese or placeholders and zero holdout groups seen.

The [training script](../../scripts/train_step9_pilot.py) ran the M4 pilot for 113 updates and 1,902.65 seconds, with 1,808 examples and 24,914 reply tokens plus 1,808 EOS tokens. BF16 autocast and gradient checkpointing were used; peak MPS was 3,218.19 MiB and RSS 1,691.59 MiB. The base hash was unchanged. See the training report, frozen baseline, and pilot evaluation. Common reply BPB at 1,024 improved by 0.314559; public web and OASST increases were 0.006133 and 0.010301.

The [blind generator](../../scripts/generate_step9_blind_review.py) produced 40 pairs with zero contaminated prompts or Japanese candidates. Base versus pilot EOS stops were 2/40 versus 40/40; see generation statistics. Independent blinded `gpt-6.2-astra` judging favored the pilot in 40/40 valid pairs; composite means were 1.525 versus 8.200, acceptability 0% versus 15%, and combined failure 100% versus 52.5% (aggregate judge summary). These are automated diagnostic results; human writer scoring is partial. The upgraded chat-bubble [annotation renderer](../../scripts/render_step9_blind_review.py) produces the private review UI.


## Step 9 · persona-synth-v1 provisional diagnostic

Partial 40-row human blind review: 15 pilot wins, 1 base win, 8 ties, 11 invalid or unclear prompt pairs and 19 ideal-reply rewrites. The counts identify gaps in explicit grounding of variable pacing (1–4 incoming, 1–5 outgoing bubbles) and personal profile facts in noisy chat logs. Pretrained Qwen2.5-1.5B fine-tuning remains out of scope; all arms originate from the frozen 176.2M from-scratch Spanish checkpoint SHA-256 c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0.

persona-synth-v1: 200 scenarios planned across 5 relationships and 3 categories, split 160 train / 20 dev / 20 sealed test; 14 profile facts, optional <FACTS> / <INTENT> framing, 1–4 incoming and 1–5 outgoing bubbles, 2–6 turns. gpt-6-luna generated using run_persona_synth_codex.py; gpt-6.1-terra reviewed 100%: 141 approved, 52 revised, 7 rejected; 193 kept (155 train / 18 dev / 20 sealed test), zero holdout leakage and zero 1024-only dev rows. Mean review scores (0–2): grounding 1.85, naturalness 1.69, context_fit 1.82, intent_fit 1.905, bubble_quality 1.825. Mixed training: 4,464 rows = 3,844 clean WhatsApp v2 + 4 × 155 synthetic. A private spot-check viewer, rendered by scripts/render_persona_synth_spotcheck.py, covers 25 train rows only.

Bubble histograms (count: frequency): incoming 1: 41, 2: 41, 3: 60, 4: 51; outgoing 1: 36, 2: 39, 3: 42, 4: 39, 5: 37; turns 2: 36, 3: 32, 4: 36, 5: 55, 6: 34. SHA-256: train_1024.jsonl 233195f7599fe2951374b54ac506d7621ef196755a40a622e0fb82fab2448751; dev_common_256_1024.jsonl 16d2aa38133715d9956e842a8150c8e1f39106f31674a35dbda98a07d708c967; dev_1024_only.jsonl e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855; test_1024.jsonl e835725135209942d761da397008210b3d5109bf5e0079540f74082209273da3; mixed_train_1024.jsonl 365428440151815043dc966bb834fc4faffc17b9dea1790edb76d6241272be57.

Provisional diagnostic: frozen base runpod-176m-4b-es-v1; WhatsApp v2 pilot-run-v2 uses 3,844 real examples; synth-only uses 155 examples, 4 epochs, 80 updates, 328.6 s MPS, best update 45; mixed v1 uses 4,464 examples, 169 updates and 2,704 examples processed in 2,847.2 s MPS under a 45-minute cap, best update 169 on WhatsApp v2 dev.

Synthetic dev evaluation: frozen base used CPU FP32, WhatsApp v2 CPU BF16 autocast because Seatbelt restricted MPS; synth-only and mixed used MPS BF16 autocast. Comparisons have hardware and precision differences. Generation used seed 42, temperature 0.7, top-p 0.9 and max 128 new tokens.

Blinded gpt-6.2-astra judged 18 examples with 0 errors. Mixed won 10/18 and leads sense (0.722/2) and WhatsApp 1024 BPB (1.7287 rounded). WhatsApp v2 has higher mean total and fact grounding; absolute sense and fact grounding indicate limitations consistent with the capacity of this 176.2M from-scratch checkpoint. These results are diagnostic, not a final test.

### Clean WhatsApp v2 dev · 587 common + 2 1024-only

| Metric | Frozen base | WhatsApp v2 | Synth-only | Mixed v1 |
|---|---|---|---|---|
| dev_common_256_1024_at_256 · reply_text_bpb | 2.0816307085065495 | 1.7414076039117377 | 2.1297105363854416 | 1.7416435214914867 |
| dev_common_256_1024_at_256 · mean_eos_nll_nats | 5.063031887073939 | 1.4715959495234936 | 3.6949746570021573 | 1.3228517476424855 |
| dev_common_256_1024_at_256 · short_1_3 BPB | 2.834792961055188 | 2.1156076186248285 | 2.843151157259596 | 2.084008094968625 |
| dev_common_256_1024_at_256 · medium_4_15 BPB | 2.2090164149403826 | 1.7860734133845864 | 2.245581624279176 | 1.7848883567003668 |
| dev_common_256_1024_at_256 · long_16_plus BPB | 1.863369952798338 | 1.653145858169583 | 1.9281574076830403 | 1.6583131778629545 |
| dev_common_256_1024_at_1024 · reply_text_bpb | 2.0441762056735797 | 1.7296175348103853 | 2.093693224769257 | 1.7286920212854182 |
| dev_common_256_1024_at_1024 · mean_eos_nll_nats | 5.230485200881958 | 1.5083240847875963 | 3.828867954482821 | 1.3125205392706536 |
| dev_common_256_1024_at_1024 · short_1_3 BPB | 2.7857825572286643 | 2.1090879957852184 | 2.8203033154225516 | 2.0781254214805163 |
| dev_common_256_1024_at_1024 · medium_4_15 BPB | 2.177319159727115 | 1.7785928984868846 | 2.2166819523052785 | 1.7774033719486975 |
| dev_common_256_1024_at_1024 · long_16_plus BPB | 1.8209089318900253 | 1.6361250532406528 | 1.8830253416394163 | 1.6386858219305196 |
| dev_1024_only_at_1024 · reply_text_bpb | 1.7446348720375475 | 1.6403821811329145 | 1.864243321354222 | 1.6476964397402865 |
| dev_1024_only_at_1024 · mean_eos_nll_nats | 5.436564922332764 | 2.6402783393859863 | 2.9962580502033234 | 1.8375470489263535 |

### Synthetic persona dev · 18 common

| Metric | Frozen base | WhatsApp v2 | Synth-only | Mixed v1 |
|---|---|---|---|---|
| dev_common_256_1024_at_256 · reply_text_bpb | 1.1769341577781574 | 1.1891126863096184 | 1.0567658509750992 | 1.073321692162508 |
| dev_common_256_1024_at_256 · mean_eos_nll_nats | 3.630888753467136 | 1.0183871504333284 | 1.3344894275069237 | 1.4671261492702696 |
| dev_common_256_1024_at_1024 · reply_text_bpb | 1.1729783637608207 | 1.1874194565095237 | 1.0531897847968028 | 1.0702032174410052 |
| dev_common_256_1024_at_1024 · mean_eos_nll_nats | 3.699548602104187 | 1.0265327940384548 | 1.3393401859535112 | 1.4795132362180285 |

### Public retention · text BPB

| Metric | Frozen base | WhatsApp v2 | Synth-only | Mixed v1 |
|---|---|---|---|---|
| web_256 | 1.07005074096007 | 1.0759294358727882 | 1.0747773311489783 | 1.0773024791180312 |
| web_1024 | 1.0143183110147358 | 1.0204517327539009 | 1.0192363826166035 | 1.0215990633563967 |
| oasst_256 | 0.7593114888827235 | 0.7702882747806863 | 0.7729425255006709 | 0.7753013885649417 |
| oasst_1024 | 0.7023897831675748 | 0.7126907379812413 | 0.717659580875805 | 0.7190873975638494 |

### Generation statistics · 18 examples

| Metric | Frozen base | WhatsApp v2 | Synth-only | Mixed v1 |
|---|---|---|---|---|
| mean_tokens | 113.27777777777777 | 19.444444444444443 | 47.888888888888886 | 38.22222222222222 |
| median_tokens | 128.0 | 13.5 | 47.0 | 32.0 |
| eos_stop_rate | 0.16666666666666666 | 1.0 | 1.0 | 1.0 |
| cap_hit_rate | 0.8333333333333334 | 0.0 | 0.0 | 0.0 |
| newline_multi_bubble_rate | 1.0 | 0.7222222222222222 | 1.0 | 1.0 |
| avg_bubbles_generated | 11.833333333333334 | 2.2777777777777777 | 3.5555555555555554 | 3.4444444444444446 |
| exact_bytes_generated_mean | 319.94444444444446 | 69.16666666666667 | 179.38888888888889 | 135.44444444444446 |

### Blinded judge · mean scores

| Metric | Frozen base | WhatsApp v2 | Synth-only | Mixed v1 |
|---|---|---|---|---|
| wins / 18 | 0 | 2 | 6 | 10 |
| sense | 0.0 | 0.3333333333333333 | 0.6666666666666666 | 0.7222222222222222 |
| grammar | 0.8333333333333334 | 1.8888888888888888 | 1.4444444444444444 | 1.6111111111111112 |
| voice_tone | 0.0 | 0.8888888888888888 | 0.6111111111111112 | 0.8888888888888888 |
| naturalness | 0.0 | 0.9444444444444444 | 0.4444444444444444 | 0.6666666666666666 |
| fact_grounding | 0.9444444444444444 | 1.2777777777777777 | 0.9444444444444444 | 1.1666666666666667 |
| multi_bubble_fit | 0.0 | 1.1111111111111112 | 0.9444444444444444 | 1.1111111111111112 |
| total_out_of_12 | 1.7777777777777777 | 6.444444444444445 | 5.055555555555555 | 6.166666666666667 |


## Step 9 · Web Playground & FastAPI Inference Stack · December 2, 2026

- **Backend:** `backend/` and `scripts/serve_reply_api.py` provide FastAPI, Pydantic v2 and Uvicorn, with `GET /api/health`, `POST /api/chat`, `POST /api/compare`, `/docs` and `/openapi.json`. A `threading.Lock` guards lazy single-model loading on MPS, CUDA or CPU. Prompts use strict `<CONTEXT>/<FACTS>/<INTENT>/<REPLY>` formatting; request logs are privacy-safe and local facts require `--allow-local-facts`. Standalone `backend/requirements.txt` and a `python:3.12-slim` Dockerfile support deployment.
- **Frontend:** `web/` uses Next.js 16 App Router, React, TypeScript and Tailwind CSS. `/` provides multi-bubble chat and four-model comparison; `/architecture` explains the 176.2M architecture, 4.0B Spanish corpus, Step 9 v2 cleaning, persona-synth-v1 curation and four-way benchmark. `web/README_DEPLOY.md` describes Vercel with root directory `web` and an HTTPS backend.
- **Development renderer:** `scripts/render_persona_synth_dev_outputs.py` renders 18 comparison cards with `0o600` permissions, kept in local restricted storage.
- **Recorded checks:** `npx tsc --noEmit` and `npm run build` exited 0; both pages were prerendered. FastAPI TestClient returned 200 for health and OpenAPI, 422 for validation and 404 for an unknown model. Live checks returned 200 for health on MPS with `mixed_v1` preloaded, API docs, and both frontend pages. A live chat returned 200, multi-bubble Spanish and EOS in 1,005.75 ms.
- **Observation and next milestone:** Live testing found natural casual multi-bubble Spanish and clean EOS stopping with `mixed_v1`, but open-ended identity and goal questions without `<FACTS>` still elicited generic hallucinations. The next modeling step is `persona-synth-v2`: expanded unprompted identity Q&A and multi-epoch full training.


## Step 9 v3 · WhatsApp Cleaning, NO-RAG `persona-synth-v2` & `pilot-mixed-v2` · December 3, 2026

### 1. WhatsApp v3 cleaning & anonymized voice profile
An audit of `step9-v2` (`scripts/analyze_whatsapp_voice_v3.py`, train split only, `holdout_groups_seen = 0`) found `841` candidates with dropped media triggers, `1,866` intra-group time gaps `> 3 h` inside 48-hour episodes, `639` train rows containing `[REDACTED_*]` (`58` in replies, `66` in final triggers), and `624` (`16.2%`) `≤ 2`-word minimal fillers. Profiling `3,307` clean train replies established Kenji's texting baseline (`voice_profile_v3.json`): `hahaha`/`haha` (`576`) vs. `jajaja`/`jaja` (`1`), omitted opening `¿` (`99.78%`), omitted opening `¡` (`91.67%`), omitted trailing `.` (`99.79%`), and sparse emoji (`0.79%`).

[preprocess_step9_pilot_v3.py](../../scripts/preprocess_step9_pilot_v3.py) split 48h groups on `> 3 h` gaps, excluded broken media triggers and `[REDACTED_*]` replies/triggers, excluded JP/English/non-alphabetic/extreme (`>5` bubbles or `>100` words) replies, and capped `≤ 2`-word fillers at `12.0%` on train only:
- `train_1024.jsonl`: **3,518** examples, `47,250` reply tokens, `142,594` UTF-8 bytes, `2,736` substantive `4+`-word replies (`SHA-256 af7787fb7f752e247060ed651b3c45723eeb9b3a1af3fb5b2072f504a28ef9ba`).
- `dev_common_256_1024.jsonl`: **507** examples, `7,252` reply tokens, `21,851` UTF-8 bytes, `372` substantive `4+`-word replies (`SHA-256 dc2be7792cf3b59566e9fa8b2f6faabe40c4777ce37cb700f620fc1be9911e02`).
- `dev_1024_only.jsonl`: `0` examples; `holdout_groups_seen = 0`, `remaining_jp_in_outputs = 0`, `remaining_placeholder_in_outputs = 0`, `remaining_redacted_in_replies = 0`.

### 2. NO-RAG `persona-synth-v2` (Codex Astra, Sol, Luna, Terra)
- `gpt-6.2-astra` ([extract_persona_astra_v2.py](../../scripts/extract_persona_astra_v2.py)) extracted **46 grounded facts** + voice rules from Kenji's Obsidian vault (including `12_Notion/`) and `notion-facts.json` (live Notion MCP in Codex CLI was unauthenticated at run time).
- [build_persona_synth_v2_blueprint.py](../../scripts/build_persona_synth_v2_blueprint.py) froze **500 NO-RAG scenarios** (`420 train / 40 dev / 40 test`, `include_facts = False` on `100%`, `include_intent = False` on `85%`, `65` single-turn `cold_start_short` openings).
- [run_persona_synth_v2_codex.py](../../scripts/run_persona_synth_v2_codex.py): `gpt-6.2-sol` generated `225` persona/mindset scenarios; `gpt-6-luna` generated `275` everyday/cold-start/uncertainty scenarios; `gpt-6.1-terra` reviewed `100%` (`227 approve`, `241 revise`, `32 reject` = **93.6% yield**; mean scores: `grounding 1.65`, `naturalness 1.656`, `context_fit 1.552`, `intent_fit 1.608`, `bubble_quality 1.812`). Deduplication resolved prompt/reply collisions, exporting **396 train** (`6,387` tokens), **37 dev** (`611` tokens), and **35 sealed test** (`564` tokens).
- `gpt-6.2-astra` 25-row spot-audit: `1.68 / 2.0` naturalness, `1.64 / 2.0` persona consistency, zero credential/PII leaks.
- `mixed_v2_train_1024.jsonl`: **5,894** examples = `3,518` WhatsApp v3 + `6 × 396` Persona-Synth v2 (`47,250` + `38,322` reply tokens, **44.78%** synthetic token share; `SHA-256 ed95a0706c963ae20dfbb34dbd8c333c901ae7ed14bf6248010269b13acb13fc`).

### 3. `pilot-mixed-v2` training & 4-way Astra blinded evaluation
[train_step9_v3.py](../../scripts/train_step9_v3.py) trained `2` full epochs from the frozen 4B checkpoint (`micro_batch = 4`, `grad_accum = 4`, `lr = 3e-5`, `weight_decay = 0.05`, `738` updates, `11,788` examples, `171,144` reply tokens in `4,618.41 s` on Apple M4 MPS BF16 + gradient checkpointing; peak MPS `3,649.86 MiB`, RSS `1,658.81 MiB`; base SHA-256 unchanged). Best combined dev checkpoint was `step = 123` (`combined_bpb = 1.4119`, `synth_v2_1024_bpb = 1.0498`, `whatsapp_v3_bpb = 1.7740`); at `step = 369` (`1.0` epoch), `whatsapp_v3_bpb` reached `1.6771`. Public retention at best: `web_1024 = 1.0244` (`+0.0101` vs. frozen base `1.0143`), `oasst_1024 = 0.7277` (`+0.0253` vs. frozen base `0.7024`).

[eval_step9_v3_blind.py](../../scripts/eval_step9_v3_blind.py) evaluated `frozen_base`, `whatsapp_v2`, `mixed_v1`, and `mixed_v2` on `507` WhatsApp v3 dev rows and `37` NO-RAG `persona-synth-v2` dev prompts (`seed = 4200 + idx`, `temp = 0.7`, `top_p = 0.9`, `max_new_tokens = 128`), judged blindly by `gpt-6.2-astra`:

| Model | WA v3 1024 BPB ↓ | Synth v2 1024 BPB ↓ | EOS Stop ↑ | Mean Tokens | `sense` ↑ | Total (/12) ↑ | Astra Wins (/37) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_base` | `2.1334` | `1.3862` | `18.92%` | `116.89` | `0.0270` | `0.8919` | `0` (`0.0%`) |
| `whatsapp_v2` | **`1.7403`** | `1.2384` | `97.30%` | `18.38` | `0.3514` | **`6.5676`** | `9` (`24.3%`) |
| `mixed_v1` | `1.7426` | `1.1729` | **`100.00%`** | `27.24` | `0.5676` | `5.2703` | `8` (`21.6%`) |
| **`mixed_v2`** | `1.7740` | **`1.0498`** | `97.30%` | `23.16` | **`0.7568`** | `6.2703` | **`20` (`54.1%`)** |
