# Reply Transformer

Can a small transformer learn to write a Spanish WhatsApp reply that its author would actually send? Given the conversation so far and what the writer wants to say, the model should express that intent in the writer’s own voice.

We plan to pretrain a causal transformer from scratch on public Spanish text, then fine-tune it on each writer’s own WhatsApp replies using conversations shared with consent. If the scratch model struggles to produce coherent Spanish within the course budget, we’ll try the same personalization experiment with a pretrained base, starting with Qwen2.5-1.5B.

## Current status

The repository includes a two-layer, byte-level prototype and fictional examples for both training stages. The [experiment guide](docs/Experiment.md#run-the-first-experiment) shows how to run them locally. The larger Spanish pretraining run and the evaluation with real writers are planned.

## Next Steps

1. Sample Spanish documents from FineWeb2, reserve validation documents, and train an 8,192-token BPE vocabulary on the training split.
2. Build the proposed 14M-parameter decoder with six layers, width 384, six attention heads, and a 256-token context. Add batching and resumable checkpoints.
3. Run a 10M-token pilot on one NVIDIA L4. Measure throughput and cost, track validation loss, and compare completions on fixed Spanish prompts before deciding whether to extend training to 50M or 100M tokens.
4. Fine-tune on each writer’s redacted replies. On held-out conversations, show the writer drafts from before and after fine-tuning in random order. Record which sounds more like them, whether it conveys their intent, and whether they would send it as written.

[Environment](docs/Environment.md) · [Experiment guide](docs/Experiment.md) · [Data contract](docs/DataContract.md) · [Data contract spreadsheet](docs/Data%20Contract.xlsx)
