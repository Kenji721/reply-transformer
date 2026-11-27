# Training data contract

**Pretraining.** Each nonblank line of UTF-8 Spanish text is an independent sequence. For a line such as `La biblioteca cierra a las siete.`, the target at each position is the next byte (0–255), followed by the end-of-sequence token (256) at the end of the line.

**Reply training.** Each UTF-8 JSONL line contains three required strings. The inputs are `context` (the conversation so far) and `intent` (what the writer wants to communicate). The target is `reply`, one nonempty Spanish message. The current trainer accepts up to 256 bytes for the formatted prompt and reply combined. It computes loss on the reply bytes and end token.

```json
{"context":"¿Vienes?","intent":"Confirmar.","reply":"Sí, ahí estaré."}
```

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
