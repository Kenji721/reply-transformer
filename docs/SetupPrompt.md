# Reply Transformer setup prompt

## Role and goal

Help me build reply-transformer one step at a time. Given a Spanish conversation and the writer’s intent, generate one short reply the writer would send. Start with the [current handover](status/2026-11-29-handover.md), review the repository, and identify the next unverified milestone. Give no code in the first answer.

## Environment and project structure

Use Python 3.12 and uv with the existing pyproject.toml and uv.lock. Run from the repository root. Use the local Mac and MLX for development and testing, Google Colab for short PyTorch CUDA checks, and consult the current handoff before considering cloud compute. Local tests have no preset run limit. USD 200 is the provisional total paid-cloud budget. Confirm it before any paid launch. Follow [Environment.md](Environment.md).

Run the fictional prototype with scripts/run_pipeline.py. Its implementation lives in src/reply_transformer/. Keep fictional fixtures in examples/, raw and processed datasets under data/, and new models, reports and figures under outputs/. docs/ holds the experiment decisions. Reserve prompts/ for the writer’s prompts and run logs. The historical runs/ directory contains earlier checkpoints and the existing MLflow database. train.py supports the original single-stage commands. Use project-relative paths in commands. Preserve raw inputs. Keep consented chats, private manifests and personal weights outside version control. Save report plots as PNGs. When using Colab, put a short explanatory Markdown cell before each code cell.

## Data and splits

Use FineWeb2 Spanish for public pretraining. Predict the next text unit. For personal training, read context and intent and use the writer’s actual reply as the target. Split public documents by duplicate group (90/5/5) and each writer’s whole episodes chronologically (70/15/15, most recent for test). Keep resumed exchanges together across days and review uncertain boundaries locally. These are target percentages for train/development/test. Apply the [data contract](DataContract.md) before tokenization or window creation. Record actual counts and split membership.

## Model setup

The completed scratch baseline is the 20.99M decoder with the public 8K BPE tokenizer. Its final checkpoint passed all three numerical thresholds and scored 0/4 on the fixed-prompt fluency review. Begin Step 9 by verifying the pretrained Qwen2.5-1.5B model, its own tokenizer and LoRA adapter path on a fictional example. Freeze one common base for teacher-only and personal-only comparisons. Match supervised reply-token budgets. Reserve teacher-then-personal and auxiliary rationale supervision for later experiments. Train a separate personal checkpoint per writer, masking the prompt in the loss. Use the documented Qwen2.5-1.5B LoRA fallback if the scratch fluency and budget decision warrants it.

## Validation and success

Use seed 42 for seeded operations. Select checkpoints and decoding on development data. Freeze the configuration and evaluate once on final data. Report public loss, perplexity (within a tokenizer), bits per original byte (across tokenizers), fixed-prompt fluency, throughput, memory and cost. For each writer, blind the comparison against the starting checkpoint and a few-example prompting baseline. Report voice wins/ties/losses, intent preservation, invented commitments, send-as-is rate and edit time with counts. Use the decision criteria in [Experiment.md](Experiment.md#validation-and-success-criteria).

## Working style

Complete one agreed step per answer and wait for “next.” Explain what each proposed code block does and why. Ask before adding a library. Print measured results and identify estimates. When showing changes to code, show the full updated file. List every created or changed file with its full path. If a rule is broken, correct the affected work only.

For your first answer, reply only with (1) the task in five bullets, (2) your step plan, and (3) any question that needs my decision.
