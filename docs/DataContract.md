# Training data contract

**Byte prototype pretraining.** Each nonblank line of UTF-8 Spanish text is an independent sequence. For a line such as `La biblioteca cierra a las siete.`, the target at each position is the next byte (0–255), followed by the end-of-sequence token (256) at the end of the line.

**Reply training.** Each UTF-8 JSONL line contains three required strings. The inputs are `context` (the conversation so far) and `intent` (what the writer wants to communicate). The target is `reply`, one nonempty Spanish message. The byte prototype accepts up to 256 bytes for the formatted prompt and reply combined. It computes loss on the reply bytes and end token.

```json
{"context":"¿Vienes?","intent":"Confirmar.","reply":"Sí, ahí estaré."}
```

## Implemented local public-data trial

The reproducible FineWeb2 sample is UTF-8 JSONL at `data/raw/fineweb2-es-local/documents.jsonl`: each line is a source document with `id` and `text` strings, preserved from the pinned source. Its manifest pins revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, four `spa_Latn/train` shards and row groups 0 and 1. It records 8,000 nonempty documents with 8,000 unique IDs and SHA-256 `eadef648308a55bf8d971a92214e1296f14bf7cf325d615608afb76cd5b40b60`. `scripts/fetch_fineweb2_es_local.py` verifies or reconstructs this sample; see its manifest for shard paths and attribution. This is a local sample, not the full dataset.

The paired tokenizer trial shuffles documents with seed 42, removes normalized exact-text duplicates (NFC, case-folding and whitespace normalization), and takes 90% for train and 10% for development. For this sample it retains 8,000 documents: 7,200 train and 800 development. It does not construct a final test set, inspect near duplicates, or implement the proposed pilot split below. Its report records the assigned IDs. Both tokenizers fit on the same training documents only: byte-level BPE and whole-word plus UTF-8 byte fallback, each with a 2,048-entry vocabulary. The latter was selected for continued work; the paired trial uses BOS 0, EOS 1, byte IDs 2–257 and word IDs from 258. It creates 128-token context windows within each document and masks padding. The trial's saved tokenizer and checkpoint belong together. This experimental contract is separate from the byte smoke prototype above.

## Dataset sources

| Source | Spanish source size | Intended use |
| --- | --- | --- |
| [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | 441,287,261 web documents | Primary candidate for pretraining on Spanish web text. |
| [FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) | 25,629,014 PDF documents | Alternative source of longer Spanish prose. |
| [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) | 43,061 Spanish messages across the full release | Use parent messages as context and assistant messages as replies. Writer intent needs a separate annotation. |
| [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) | 19,521 utterances per language, per publisher | Optional reference for intent labels. Paired replies would need to be written. |
| Teacher-written replies | To be determined | Fictional context and explicit intent paired with a model-generated reply. |
| Writer’s WhatsApp replies | To be determined | Consented, redacted context paired with the writer’s actual reply and a separately annotated intent. |

[Spreadsheet version](Data%20Contract.xlsx)

## Split contract for the planned experiments

These are proposed rules, not claims about the local trial above. Freeze and validate a new manifest before using them.

Percentages below are proposed targets by group count. Freeze the assignments before training the tokenizer, building windows, or selecting few-shot examples. The fictional fixtures are for smoke tests only.

| Dataset | Unit kept together | Train / development / final test | Assignment |
| --- | --- | --- | --- |
| FineWeb2 Spanish | Source document and its duplicate group | 90% / 5% / 5% | Preserve the upstream test partition for final testing. Draw training and development groups from upstream train across shards with seed 42. Target the stated proportions in the capped sample. Remove train-side duplicates of held-out documents. |
| Personal WhatsApp, separately per writer | Whole conversation episode, including all messages and derived prompts | 70% / 15% / 15% | Order episodes by time. Use the earliest for training, the next for development and the most recent for final testing. |
| Optional OpenAssistant or fictional teacher data | Whole conversation tree or originating fictional scenario | 80% / 10% / 10% | Assign groups with seed 42 before extracting turns or generating variants. |

For WhatsApp, an episode follows one exchange through its resolution, even if the writer returns days later. For example, a Friday invitation and a Monday answer to that invitation belong together. Use reply references, quoted messages and manual topic review to link continuations within a chat. A long gap flags a possible boundary for review. Merge uncertain continuations and keep every source message used in a prompt in the same split as its target. Choose chronological cutoffs by writer. Set aside groups that span a cutoff and report how many were excluded. Audit a sample of boundaries locally before freezing the manifest.

Keep the actual words and verb forms as generation targets. A lemmatized copy may be used to count related forms during analysis. Fit and evaluate the generative tokenizer on surface text, retaining laughter length, emoji and intentional spacing.

Combine consecutive outgoing bubbles that form one answer into one target. Use incoming turns as context and annotate intent from the information available before the writer replied. Preserve accents, emoji and informal spelling through redaction. On training examples, measure the fraction whose formatted context, intent, reply and end token fit in 256 tokens. For long examples, drop oldest context turns first. Flag examples that lose essential context or still cannot fit and report their count.

Save a versioned manifest with source revision, group ID, split and assignment rule. Use pseudonymous IDs in private manifests. Record realized group, example and token counts, plus date ranges for each writer. Check group intersections and repeated content across splits. If a writer has too few episodes to support three meaningful sets, report the counts and treat that writer’s results as exploratory. The pilot’s 10M-token budget counts training tokens only.

## Handover

See the [current handover](status/2026-11-28-handover.md) for status, evidence and next steps.
