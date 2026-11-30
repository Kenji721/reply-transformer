# Next local scratch experiment · 29 November 2026

**Decision.** Test whether a deeper Spanish decoder can sustain a coherent continuation, then give the strongest shape more fresh Spanish text. Run locally on the Apple M4. The previous overnight limit was a scheduling choice. Use resumable invocations for the longer run. Pretrained Qwen2.5-1.5B LoRA comes last as an additional comparison.

## What the completed run tells us

The 10-block decoder trained for 450,002,944 targets. Web, chat and private dev reached 1.2879, 1.0206 and 2.2496 bits/byte. All passed the existing thresholds, but the reviewer accepted 0/4 continuations. The last update had the best public composite, which makes additional training worth testing. Four samples give weak evidence about which intervention will help. The recorded full-run MLX peak was 3,327,104,142 bytes (3.10 GiB) on a machine with 16 GiB unified memory. Whole-system peak and swap growth during that run are unknown. [Run evidence](2026-11-29-handover.md)

## Compare depth, then width

| Arm | Blocks | Width | Heads | FF width | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · reference | 10 | 384 | 6 | 1,536 | 20,989,440 |
| B · depth only | 16 | 384 | 6 | 1,536 | 31,636,224 |
| C · wider blocks | 16 | 512 | 8 | 2,048 | 54,764,544 |

B adds six sequential attention and feed-forward blocks. C increases channels at the same depth and retains 64 channels per head. Parameter counts follow the existing tied-output decoder with 8,192 vocabulary entries and 256 learned positions. MobileLLM found benefits from deep, narrow designs at larger sizes. B tests whether this transfers to our Spanish decoder. [MobileLLM](https://arxiv.org/abs/2402.14905)

1. **Feasibility first.** Run each shape alone for 100 warmup and 500 timed updates at 32 × 256. Measure sustained targets/s, peak MLX bytes, peak process RSS, macOS memory pressure and swap delta. Include an evaluation, checkpoint write, fresh-process reload and 100-step continuation. Check finite loss, optimizer step and source cursors. If pressure stays elevated or swap grows continuously, test two 16-row accumulated microbatches per update, preserving the combined source counts and clipping only after accumulation. This requires a runner change and a matched-update check.
2. **Matched quality screen.** Train A, B and each feasible C from scratch to 100,007,936 targets (12,208 updates) on identical ordered batches from the original manifests. Freeze seed 42, tokenizer, 19/11/1/1 source rows, context 256, effective batch 8,192 targets, AdamW, peak LR 0.0003, floor 0.00003 and the same 5%-warmup cosine schedule across arms. Evaluate every 2,500 updates and at the end. A fresh A gives the correct schedule control. Rank by blinded coherence on the development prompts below, breaking ties by lower mean public bits/byte. If a larger shape loses on both measures, retain A as a production candidate.
3. **Full comparison.** Train the selected shape from scratch on expanded data to a proposed 1 billion targets (122,071 updates). Run A on the same expanded corpus and schedule if a larger shape wins. Save matched evaluations around 100M, 450M and 1B. To isolate fresh data, also compare the selected shape on original versus expanded shards at 450M with the same schedule and mix. Use the 450M intermediate checkpoint of the expanded run and stop the original-shard control at that same update using the 1B schedule. The historical 450M checkpoint remains the practical benchmark. Forecast runtime from the winning pilot's measured end-to-end rate, including eval and writes.

## Where additional data should come from

The manifests contain 94.51M FineWeb2, 511.81M Wikipedia, 3.81M OASST1 and 5.18M OASST2 stored tokens. At 19/11/1/1 the completed run drew approximately 267.19M, 154.69M, 14.06M and 14.06M targets respectively. That is about 2.83, 0.30, 3.69 and 2.71 passes. Another billion targets with that mixture would draw 593.75M web targets and 31.25M from each chat source. Merely raising the budget would give OASST1 about 8.2 passes.

First expand FineWeb2 Spanish to at least 600M stored training tokens (about 506M additional), enough for approximately one web pass in the proposed run. Keep the source revision, tokenizer hash, document IDs, filtering and shard checksums in the manifest. Deduplicate against existing and incoming training documents and exclude exact and normalized held-out matches before encoding. Preserve OASST tree splits and cross-release exclusions. Measure accepted docs, bytes, tokens and per-source exposure before launch. Keep the fixed chat fractions for the controlled comparisons. If chat loss improves while coherence stalls, test lower chat exposure as a separate mixture experiment. Public work on repeated data motivates tracking exposure per source. [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)

## Optimization audit

The active trainer already uses compiled updates, causal fast attention, tied embeddings, BF16 forward weights, FP32 master weights and logits, AdamW and global gradient clipping. It explicitly synchronizes and reads two scalars every update. Each source streamer also copies windows in a Python loop before concatenation. The existing training timer starts after batch assembly. [MLX trainer](../../src/reply_transformer/mlx_training.py) · [Shard reader](../../src/reply_transformer/streaming.py)

Profile batch preparation, synchronized GPU update, scalar reads, evaluation and checkpoint writes separately on the winning shape. Time the full loop as well. Benchmark a vectorized shard gather only if input preparation is material. Compare identical batch hashes across shard rollover and restart. If profiling implicates synchronization, benchmark bounded groups of updates with deferred metric reads and verify the same targets, finite losses, comparable dev scores and replay. Adopt a change only after three matched timing windows show a repeatable end-to-end improvement without memory pressure. If loss spikes or gradients frequently exceed the clip threshold, compare peak LR 0.00015 against 0.0003 on the same quality-screen batches before scaling. Keep architectural and optimizer trials separate.

## What earns promotion

Freeze 24 additional public Spanish development prompts before training, split equally between conversation and prose. Generate with identical sampling seeds and decoding settings across arms. Shuffle and hide model names. Count a pass when the continuation preserves meaning, remains grammatical and avoids looping. Record passes out of 24, paired wins/losses/ties against A, and example failure categories. Use the original four prompts, temperature 0.8, top-p 0.9 and 64 generated tokens for the historical gate.

Promote a scratch checkpoint to reply post-training when it clears the existing web <1.35, OASST1 <1.30 and private WhatsApp <2.35 bits/byte gates, earns at least 3/4 on the original prompts and improves the 24-prompt pass count over the historical checkpoint evaluated under the same protocol. If no candidate clears these gates, report the best scratch result and its remaining failure modes. For a passing scratch model, compare teacher-only and consented personal-only reply training under the existing chronological 70/15/15 split and matched reply-token budgets. Reserve the 50 blinded test episodes for the final comparison, including pretrained fine-tuning last. [Project data contract](../DataContract.md)

## Execution update

The 16-block depth pilot uses the original four manifests for comparison to the recorded M4 run. To start training on the enlarged dataset immediately after preparation, all three 100M quality screens will use the same expanded FineWeb2 manifest. This changes the corpus for the screen in item 2 above. The pilot uses a pre-expansion snapshot of the config. The 1B run remains a separate training schedule. The depth configuration for that run is prepared pending comparison. The 24 public development prompts are frozen in [scratch_coherence_es.txt](../../prompts/scratch_coherence_es.txt).

Use the existing Python environment from [Environment](../Environment.md). From the repository root, the corpus builder publishes the expanded manifest after its token count and shard checksums pass. The training command below starts the depth screen. Use the reference or width config for the matched comparisons. Add `--resume` to an interrupted screen with a latest checkpoint.

```sh
export PYTHONPATH="$HOME/.cache/uv/archive-v0/vElkNI_k1_3yA3pO"
RAYON_NUM_THREADS=4 .venv/bin/python scripts/expand_fineweb2_bpe.py
caffeinate -i .venv/bin/python scripts/train_overnight_mlx.py --config configs/mlx_scratch_depth_100m.json --max-seconds 172800 --cache-limit-mib 512
```

After all screens finish, generate the reviewer sheet with the historical baseline and three matched arms. Score each shuffled continuation before opening the separate key.

```sh
.venv/bin/python scripts/blind_scratch_samples.py overnight-10l-21m-450m scratch-reference-100m scratch-depth-100m scratch-width-100m --out outputs/reports/scratch-blind-review
```

**Corpus verified.** FineWeb2 grew by 622,712 documents and 505,512,649 stored tokens. Its 720,912 documents now occupy 61 checksummed uint16 shards with 600,023,792 tokens including BOS/EOS. In the expansion pass 213 candidate rows matched held-out IDs or normalized text, and 24,787 matched existing or already-added training documents. A separate set comparison found zero overlaps between accepted IDs and the 800 fixed web dev IDs. The four-source pool now contains 1,120,827,819 stored tokens. The three screen configurations produced the same first 32 batches. The four-source cursor rollover and interrupted checkpoint publication tests both passed. [Pinned source and checksums](../../configs/data/fineweb2-es-bpe8k-600m.manifest.json)

**Depth pilot and launch.** The 31,636,224-parameter model completed 600 updates on the original corpus, then resumed for 100 more in a fresh process. At update 700 the AdamW counter, 5,734,400 targets, four source cursors and concatenated permutation agreed with the expected stream. The step-600 checkpoint round trip preserved all 196 parameter tensors. The 100 resumed updates used 70.34 seconds in synchronized updates, 0.047 seconds fetching batches and 0.00049 seconds reading loss and gradient scalars. GPU update time dominates this sample. The resumed invocation recorded 4.08 GiB peak MLX allocation and 4.77 GiB peak process footprint with a 512 MiB free-cache cap. The first invocation peaked at 6.48 GiB process footprint and overlapped corpus preparation, so the memory difference cannot be attributed solely to the cap. A small trial of gradient accumulation exceeded the 0.001 one-update weight difference tolerance (maximum 0.00183). The screen uses the existing full 32-row update.

The depth screen launched on the expanded corpus as `scratch-depth-100m`. Its target is 100,007,936 predictions across 12,208 updates. The restart command uses the same depth config and `--resume`; reports and checkpoints are local. Review the [live training log](../../outputs/reports/scratch-depth-100m/training.log) and [depth pilot measurements](../../outputs/reports/scratch-depth-preflight/results.json). The reference and wider screens are prepared for separate runs. The 1B production phase follows the blinded model comparison.
