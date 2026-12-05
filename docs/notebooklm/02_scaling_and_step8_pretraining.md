# Brief 2 · Pretraining Journey: From Mac M4 Sweeps to RunPod 4.0B Tokens

## 1. Local Apple M4 Scaling & Architecture Screening (`$0` Hardware Sweeps)
Before spending a dollar on cloud GPUs, systematic scaling and architecture ablations were run locally on the Apple M4 using MLX / MPS:

| Prototype Run | Params | Context & Token Budget | FineWeb2 Dev BPB ↓ | OASST1 Dev BPB ↓ | Key Lesson Learned |
| --- | ---: | --- | ---: | ---: | --- |
| Baseline `4L·d256` (`sweep-3_7m`) | `3.7M` | `ctx 128`, `250M` tok (tok v1) | `1.6029` | — | Cosine decay beats constant LR (`1.951 → 1.891 @ 17.4M`) |
| `10L·d384` Reference (`100M`) | `20,989,440` | `ctx 256`, `100M` tok (`v2` tok) | `1.4295` | `1.1893` | `ByteBPE-8k v2` fixed round-trip & Spanish efficiency |
| `16L·d384` Depth-First (`100M`) | `31,636,224` | `ctx 256`, `100M` tok (`v2` tok) | `1.4138` | `1.1696` | Deeper helps moderately (`-0.0157` web BPB) |
| **`16L·d512` Width+Depth (`100M`)** | **`54,764,544`** | `ctx 256`, `100M` tok (`v2` tok) | **`1.3809`** | **`1.1296`** | Scaling width + depth together beat every smaller shape (`-0.0487` web BPB) |
| Overnight `10L·d384` (`450M`) | `20,989,440` | `ctx 256`, `450M` tok (`7.6h` Mac) | `1.2879` | `1.0206` | `450M` tok already beats `54.8M @ 100M`, proving data-compute scaling works cleanly |

These runs directly motivated promoting the production scratch shape to **`24L · d768` (`176.2M` parameters)** with **`1,024`-token context** and training on `4.0B` Spanish tokens in the cloud.

---

## 2. Step 8 RunPod Execution (`runpod-176m-4b-es-v1`)

### 2.1 Throughput, Cost Gate & Exact Runtime
- **GPU:** `1× NVIDIA L40S` (48 GB VRAM), PyTorch `torch.compile`, `BF16` autocast + FP32 master weights.
- **10-Minute Preflight Cost Guard (`benchmark.json`):** Sustained **`66,819.4` tokens/s** at `9,572.2 MiB` VRAM, `$1.10/hr` = **`$4.573` per billion tokens** (gate required `≥ 34,108.5` tok/s and buffered cost `≤ $43.0`; passed at `$21.95` buffered projection).
- **Full `4.0B`-Token Run (`61,036` updates × `65,536` tokens/update):**
  - Active GPU compute time: **`63,061.14 s` (`17.52` hours)**.
  - Total wall time (including evals & checkpoint saves): **`64,373.83 s` (`17.88` hours)**.
  - Actual compute spend at `$1.10/hr`: **`~$19.67`**, leaving **`~$35`** RunPod balance for later experiments.

### 2.2 Public Pretraining Corpus & Exact Passes ("Epochs")
Step 8 used a **WSD two-stage stream** across `4,260,804,154` unique tokens:

| Public Corpus | Unique Tokens | Stage 1 (`3.6B`) | Stage 2 (`0.4B`) | Actual Drawn | Passes (Epochs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`fineweb2_hq_es`** (Top-10% Spanish web) | `3,740,000,127` | `3,420,000,000` (`95%`) | `320,000,000` (`80%`) | `3,740,170,240` | **`1.0000×`** |
| **`wiki_es`** (Spanish Wikipedia) | `511,813,198` | `176,000,000` (`4.9%`) | `68,000,000` (`17%`) | `243,827,712` | **`0.4764×`** |
| **`oasst1_es`** (OpenAssistant 1 ES) | `3,809,706` | `1,694,952` | `5,084,856` | `6,867,968` | **`1.8028×`** (cap `2.0`) |
| **`oasst2_es`** (OpenAssistant 2 ES) | `5,181,123` | `2,305,048` | `6,915,144` | `9,189,376` | **`1.7736×`** (cap `2.0`) |
| **Total Step 8** | **`4,260,804,154`** | **`3,600,000,000`** | **`400,000,000`** | **`4,000,055,296`** | **`0.94×` avg (~22.7 tok/param)** |

### 2.3 Pretraining Learning Curve (`WSD: peak_lr = 3e-4 → 3e-5`)
| Step | Tokens Seen | LR | Web 256 BPB ↓ | OASST 256 BPB ↓ | Web 1024 BPB ↓ | OASST 1024 BPB ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `15,259` | `1.00B` | `3.0e-4` | `1.1776` | `0.9112` | `1.1239` | `0.8491` |
| `30,518` | `2.00B` | `3.0e-4` | `1.1373` | `0.8699` | `1.0824` | `0.8078` |
| `54,932` | `3.60B` | `3.0e-4` | `1.1138` | `0.8447` | `1.0577` | `0.7813` |
| **`61,036`** | **`4.00B`** | **`3.0e-5`** | **`1.0701`** | **`0.7594`** | **`1.0143`** | **`0.7024`** |

Notice how cleanly the final `400M`-token Stage 2 cosine cooldown dropped `Web 1024 BPB` by `-0.0434` and `OASST 1024 BPB` by **`-0.0789`** in just the final `10%` of training.

---

## 3. Why the Frozen `4.0B` Base Was Strong on Web Spanish — Yet Brittle in Casual Chat
- On `FineWeb2 ES 1024`, the frozen checkpoint (`SHA-256 c36a07219caf6808dbfc232f07f21b56afc0cd03a6e9261354370bd38cbac2a0`) achieved **`1.0143` BPB** (strong formal Spanish grammar and factual fluency) and **`0.7024` BPB** on OpenAssistant QA.
- However, look closely at the corpus proportions: **`99.6%` (`3.984B / 4.000B`)** of pretraining tokens were **formal web articles and encyclopedias**, while only **`0.4%` (`16.06M`)** were dialogue—and even those were stiff AI-assistant Q&A trees, **with 0% casual Mexican dialogue, movies, podcasts, or everyday banter**.
- Consequently, on private WhatsApp dev episodes zero-shot (`326` episodes originally), BPB stood at `1.9021` (and **`2.1334` BPB** on the cleaned `507` Step 9 v3 dev split), passing only `0/4` greedy conversational prompts (`2/4` sampled) and scoring **`90.0%` hard failures** on real WhatsApp prompts (`KenjiBench-20 v1`). That set the stage for Steps 9, 3, and 4 on Mac—and ultimately Step 5/6 conversational mid-training.
