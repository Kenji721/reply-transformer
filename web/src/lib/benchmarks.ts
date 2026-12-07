export type PretrainPoint = {
  step: string;
  tokens: string;
  lr: string;
  web: string;
  oasst: string;
  final?: boolean;
};

export type MidtrainDelta = {
  split: string;
  before: string;
  after: string;
  delta: string;
  note: string;
};

export type SftRunRow = {
  run: string;
  updates: string;
  wa: string;
  synth: string;
  highlight: boolean;
};

export type BpbRow = {
  model: string;
  family: "scratch" | "external";
  wa: string;
  waNum: number;
  synth: string;
  synthNum: number;
  sealed: string;
  sealedNum: number;
  bestWa: boolean;
  bestSealed: boolean;
};

export type ScalingRow = {
  stage: string;
  ctxVocab: string;
  web: string;
  oasst: string;
  chatsubs: string;
  wa: string;
  synth: string;
  sealed: string;
  highlight?: boolean;
};

export type Kb20RankingRow = {
  name: string;
  family: "scratch" | "external";
  share: number;
  sense: string;
  voice: string;
  persona: string;
  mae: string;
  wa40Fail: string;
  note?: string;
  accent: boolean;
};

export type SealedRankingRow = {
  name: string;
  family: "scratch" | "external";
  share: number;
  sense: string;
  voice: string;
  persona: string;
  mae: string;
  note: string;
  accent: boolean;
};

export type BestOf8Row = {
  label: string;
  family: "scratch" | "external";
  pass1: number;
  pass8: number;
  fraction: string;
  sense: string;
  failures: string;
  highlight: boolean;
};

export type EvalProtocol = {
  id: string;
  name: string;
  sample: string;
  direction: string;
  purpose: string;
  headline: string;
};

export type ModelComparator = {
  name: string;
  params: string;
  recipe: string;
  role:
    | "Delivered Default (Deployed)"
    | "Own Checkpoint (Comparable in Playground)"
    | "External Pretrained Reference (Not Deployed)";
  summary: string;
  isDefault?: boolean;
  isExternal?: boolean;
};

export type LiveCheckMetric = {
  label: string;
  value: string;
  detail: string;
};

export const PRETRAIN_CURVE: PretrainPoint[] = [
  { step: "15,259", tokens: "1.00B", lr: "3.0e−4", web: "1.1239", oasst: "0.8491" },
  { step: "30,518", tokens: "2.00B", lr: "3.0e−4", web: "1.0824", oasst: "0.8078" },
  { step: "54,932", tokens: "3.60B", lr: "3.0e−4", web: "1.0577", oasst: "0.7813" },
  {
    step: "61,036",
    tokens: "4.00B",
    lr: "3.0e−5",
    web: "1.0143",
    oasst: "0.7024",
    final: true,
  },
];

export const MIDTRAIN_DELTAS: MidtrainDelta[] = [
  {
    split: "ChatSubs ES Dev",
    before: "1.4330",
    after: "1.1378",
    delta: "−0.2952 BPB",
    note: "Major spoken-turn gain",
  },
  {
    split: "Web Spanish Dev",
    before: "1.0143",
    after: "1.0039",
    delta: "−0.0104 BPB",
    note: "Replay preserved fluency",
  },
  {
    split: "OASST1 ES Dev",
    before: "0.7024",
    after: "0.7099",
    delta: "+0.0075 BPB",
    note: "Held within noise",
  },
  {
    split: "WhatsApp v3 Dev",
    before: "2.1334",
    after: "2.1398",
    delta: "+0.0064 BPB",
    note: "Needs SFT for speaker voice",
  },
];

export const SFT_COMPARISON: SftRunRow[] = [
  {
    run: "Scratch 4.0B → v3.1 2× SFT",
    updates: "256 (1 ep)",
    wa: "1.6957",
    synth: "1.0490",
    highlight: false,
  },
  {
    run: "Scratch 8.4B → Epoch 1 (selected)",
    updates: "256 (1 ep)",
    wa: "1.6038",
    synth: "0.9508",
    highlight: true,
  },
  {
    run: "Scratch 8.4B → Epoch 2 (overfit check)",
    updates: "512 (2 ep)",
    wa: "1.6509",
    synth: "1.0559",
    highlight: false,
  },
  {
    run: "Qwen2.5-1.5B → LoRA (scale = 2.0)",
    updates: "256 (1 ep)",
    wa: "1.6376",
    synth: "0.9473",
    highlight: false,
  },
];

export const BPB_COMPARISON: BpbRow[] = [
  {
    model: "Frozen base (4.0B · 176.2M)",
    family: "scratch",
    wa: "2.1334",
    waNum: 2.1334,
    synth: "1.3862",
    synthNum: 1.3862,
    sealed: "1.4080",
    sealedNum: 1.408,
    bestWa: false,
    bestSealed: false,
  },
  {
    model: "Mid-train base (8.4B · 176.2M)",
    family: "scratch",
    wa: "2.1398",
    waNum: 2.1398,
    synth: "1.3703",
    synthNum: 1.3703,
    sealed: "1.3806",
    sealedNum: 1.3806,
    bestWa: false,
    bestSealed: false,
  },
  {
    model: "Mid-train SFT (8.4B · 176.2M)",
    family: "scratch",
    wa: "1.6038",
    waNum: 1.6038,
    synth: "0.9508",
    synthNum: 0.9508,
    sealed: "0.9828",
    sealedNum: 0.9828,
    bestWa: true,
    bestSealed: false,
  },
  {
    model: "Final scratch DPO (8.4B · 176.2M)",
    family: "scratch",
    wa: "1.6909",
    waNum: 1.6909,
    synth: "1.0653",
    synthNum: 1.0653,
    sealed: "1.0748",
    sealedNum: 1.0748,
    bestWa: false,
    bestSealed: false,
  },
  {
    model: "Qwen2.5-1.5B Base (0-shot · 1.54B)",
    family: "external",
    wa: "1.9362",
    waNum: 1.9362,
    synth: "1.2120",
    synthNum: 1.212,
    sealed: "1.2089",
    sealedNum: 1.2089,
    bestWa: false,
    bestSealed: false,
  },
  {
    model: "Qwen2.5-1.5B LoRA (256u · 1.54B)",
    family: "external",
    wa: "1.6376",
    waNum: 1.6376,
    synth: "0.9473",
    synthNum: 0.9473,
    sealed: "0.9223",
    sealedNum: 0.9223,
    bestWa: false,
    bestSealed: true,
  },
];

export const SCALING_PROGRESSION: ScalingRow[] = [
  {
    stage: "20.99M · 100M",
    ctxVocab: "256 / 8K",
    web: "1.4295",
    oasst: "1.1893",
    chatsubs: "—",
    wa: "—",
    synth: "—",
    sealed: "—",
  },
  {
    stage: "31.64M · 100M",
    ctxVocab: "256 / 8K",
    web: "1.4138",
    oasst: "1.1696",
    chatsubs: "—",
    wa: "—",
    synth: "—",
    sealed: "—",
  },
  {
    stage: "54.76M · 100M",
    ctxVocab: "256 / 8K",
    web: "1.3809",
    oasst: "1.1296",
    chatsubs: "—",
    wa: "—",
    synth: "—",
    sealed: "—",
  },
  {
    stage: "20.99M · 450M",
    ctxVocab: "256 / 8K",
    web: "1.2879",
    oasst: "1.0206",
    chatsubs: "—",
    wa: "—",
    synth: "—",
    sealed: "—",
  },
  {
    stage: "176.2M · 4.0B",
    ctxVocab: "1,024 / 8K",
    web: "1.0143",
    oasst: "0.7024",
    chatsubs: "1.4330",
    wa: "2.1334",
    synth: "1.3862",
    sealed: "1.4080",
  },
  {
    stage: "176.2M · +4.4B",
    ctxVocab: "1,024 / 8K",
    web: "1.0039",
    oasst: "0.7099",
    chatsubs: "1.1378",
    wa: "2.1398",
    synth: "1.3703",
    sealed: "1.3806",
  },
  {
    stage: "176.2M · SFT",
    ctxVocab: "1,024 / 8K",
    web: "—",
    oasst: "—",
    chatsubs: "—",
    wa: "1.6038",
    synth: "0.9508",
    sealed: "0.9828",
  },
  {
    stage: "176.2M · DPO final",
    ctxVocab: "1,024 / 8K",
    web: "—",
    oasst: "—",
    chatsubs: "—",
    wa: "1.6909",
    synth: "1.0653",
    sealed: "1.0748",
    highlight: true,
  },
];

export const KB20_RANKINGS: Kb20RankingRow[] = [
  {
    name: "Final Scratch DPO (176.2M)",
    family: "scratch",
    share: 35.83,
    sense: "0.917",
    voice: "1.333",
    persona: "0.750",
    mae: "0.0094",
    wa40Fail: "0.0%",
    note: "21 solo wins + 1 shared tie · 95% CI 23.31%–48.33%",
    accent: true,
  },
  {
    name: "Qwen2.5-1.5B LoRA (1.54B)",
    family: "external",
    share: 35.83,
    sense: "0.950",
    voice: "1.367",
    persona: "1.250",
    mae: "0.0415",
    wa40Fail: "0.0%",
    note: "External 8.8× pretrained reference · tied 1st place",
    accent: true,
  },
  {
    name: "Mid-Train SFT (176.2M)",
    family: "scratch",
    share: 28.33,
    sense: "0.850",
    voice: "1.467",
    persona: "0.750",
    mae: "0.0363",
    wa40Fail: "2.5%",
    note: "1/40 WA-40 hard failure before DPO alignment",
    accent: false,
  },
  {
    name: "Qwen2.5-1.5B Base (0-shot)",
    family: "external",
    share: 0.0,
    sense: "0.300",
    voice: "0.000",
    persona: "0.333",
    mae: "0.2717",
    wa40Fail: "75.0%",
    note: "Unadapted external base model",
    accent: false,
  },
];

export const SEALED_RANKINGS: SealedRankingRow[] = [
  {
    name: "Qwen2.5-1.5B LoRA (1.54B)",
    family: "external",
    share: 45.71,
    sense: "1.086",
    voice: "1.429",
    persona: "1.000",
    mae: "0.0171",
    note: "51.43% pairwise vs. scratch",
    accent: false,
  },
  {
    name: "Final Scratch DPO (176.2M)",
    family: "scratch",
    share: 34.29,
    sense: "0.886",
    voice: "1.314",
    persona: "1.053",
    mae: "0.0100",
    note: "48.57% pairwise · lowest MAE · highest persona",
    accent: true,
  },
  {
    name: "Mid-Train SFT (176.2M)",
    family: "scratch",
    share: 20.0,
    sense: "0.571",
    voice: "1.229",
    persona: "0.842",
    mae: "0.0171",
    note: "0.0% sealed hard failures",
    accent: false,
  },
  {
    name: "Qwen2.5-1.5B Base (0-shot)",
    family: "external",
    share: 0.0,
    sense: "0.171",
    voice: "0.029",
    persona: "0.579",
    mae: "0.2602",
    note: "80.0% sealed hard failures",
    accent: false,
  },
];

export const BEST_OF_8_ROWS: BestOf8Row[] = [
  {
    label: "Final Scratch DPO (8.4B · 176.2M)",
    family: "scratch",
    pass1: 27.5,
    pass8: 68.0,
    fraction: "17 / 25",
    sense: "1.070 → 1.84",
    failures: "71 drift · 26 hallucination",
    highlight: true,
  },
  {
    label: "Previous Scratch DPO (4.0B · 176.2M)",
    family: "scratch",
    pass1: 19.5,
    pass8: 60.0,
    fraction: "15 / 25",
    sense: "0.915 → 1.72",
    failures: "87 drift · 23 hallucination",
    highlight: false,
  },
  {
    label: "Qwen2.5-1.5B LoRA (1.54B)",
    family: "external",
    pass1: 16.0,
    pass8: 48.0,
    fraction: "12 / 25",
    sense: "0.950 → 1.64",
    failures: "88 drift · 34 hallucination",
    highlight: false,
  },
];

export const EVAL_PROTOCOLS: EvalProtocol[] = [
  {
    id: "bpb",
    name: "Tokenizer-Agnostic BPB",
    sample: "507 WA v3 · 37 Synth · 35 Sealed",
    direction: "Lower BPB ↓",
    purpose:
      "Normalizes reply negative log-likelihood by exact UTF-8 byte length so an 8K Byte-BPE model and a 151K Qwen2.5 tokenizer are directly comparable.",
    headline: "1.6038 WA v3 (SFT) · 0.9223 vs. 1.0748 Sealed (LoRA vs. DPO)",
  },
  {
    id: "wa40",
    name: "WA-40 Hard-Failure Gate",
    sample: "40 WhatsApp-style prompts",
    direction: "0.0% failure ↓",
    purpose:
      "Detects severe generation breakdowns (empty bursts, language switches, loops, or off-topic collapse) across casual Mexican Spanish turns.",
    headline: "0/40 (0.0%) on Final DPO vs. 1/40 (2.5%) on SFT & 75.0% on Qwen Base",
  },
  {
    id: "kb20",
    name: "KenjiBench-20 Blind 4-Way",
    sample: "20 tasks × 3 seeds = 60 items",
    direction: "Higher win % ↑",
    purpose:
      "Anonymized 4-candidate ranking scoring logical coherence (Sense), texting register (Voice), Persona fidelity, and bubble-length MAE.",
    headline: "35.83% tie: Final Scratch DPO = Qwen2.5-1.5B LoRA (95% CI 23.31%–48.33%)",
  },
  {
    id: "sealed",
    name: "Single-Use Sealed Test (35)",
    sample: "35 untouched synthetic cases",
    direction: "Win % & 1v1 ↑",
    purpose:
      "One-shot synthetic benchmark withheld during all checkpoint selection and prompt iteration to check overfitting.",
    headline: "45.71% LoRA vs. 34.29% Scratch DPO (51.43% vs. 48.57% pairwise)",
  },
  {
    id: "bo8",
    name: "Best-of-8 Sampling Diagnostic",
    sample: "25 prompts × 8 draws = 200 each",
    direction: "pass@1 & pass@8 ↑",
    purpose:
      "Separates weight capacity from single-sample decoding variance by counting solved prompts and semantic-drift / hallucination rates across 8 seeds.",
    headline: "27.5% pass@1 (55/200; 95% CI 15.0%–41.0%) · 68.0% pass@8 (17/25)",
  },
];

export const MODEL_COMPARATORS: ModelComparator[] = [
  {
    name: "Final Scratch DPO (8.4B)",
    params: "176,198,400 (100% scratch)",
    recipe: "4.0B pretrain + 4.4B mid-train + v3.1 SFT (256u) + 1,445 DPO+NLL pairs",
    role: "Delivered Default (Deployed)",
    summary:
      "Selected Modal L4 production model; 0/40 WA-40 failures, tied 1st on KB-20 (35.83%), #1 in Best-of-8 (68.0% vs. 48.0%).",
    isDefault: true,
  },
  {
    name: "Mid-Train SFT (8.4B)",
    params: "176,198,400 (100% scratch)",
    recipe: "4.0B pretrain + 4.4B mid-train + 1 epoch v3.1 SFT (4,096 examples)",
    role: "Own Checkpoint (Comparable in Playground)",
    summary:
      "Lowest WhatsApp v3 dev BPB overall (1.6038, beating Qwen LoRA's 1.6376); retained 1/40 (2.5%) WA-40 hard failures.",
  },
  {
    name: "Mid-Train Base (8.4B)",
    params: "176,198,400 (100% scratch)",
    recipe: "61,036 Web updates (L40S) + 67,139 conversational updates (H100)",
    role: "Own Checkpoint (Comparable in Playground)",
    summary:
      "Cut ChatSubs spoken-dialogue BPB by −0.2952 (1.4330 → 1.1378) prior to any WhatsApp fine-tuning.",
  },
  {
    name: "Frozen Pretrain Base (4.0B)",
    params: "176,198,400 (100% scratch)",
    recipe: "61,036 updates on 4.0B formal public Spanish tokens (1× L40S)",
    role: "Own Checkpoint (Comparable in Playground)",
    summary:
      "Fluent prose baseline (1.0143 Web BPB) that suffered 90.0% WA-40 hard failures before conversational mid-training.",
  },
  {
    name: "Qwen2.5-1.5B LoRA",
    params: "1.54B total · 10.55M LoRA (8.8× larger)",
    recipe: "Pretrained Qwen2.5-1.5B + matched 256-update v3.1 SFT (MLX)",
    role: "External Pretrained Reference (Not Deployed)",
    summary:
      "Diagnoses scale gap: led sealed BPB (0.9223) and sealed 4-way (45.71%), tied KB-20 (35.83%), trailed Best-of-8 (48.0%).",
    isExternal: true,
  },
  {
    name: "Qwen2.5-1.5B Base",
    params: "1.54B total (0-shot)",
    recipe: "Off-the-shelf pretrained weights with no WhatsApp adaptation",
    role: "External Pretrained Reference (Not Deployed)",
    summary:
      "0.00% blind judge wins across KB-20 and Sealed; 75.0%–80.0% hard failures without multi-bubble persona training.",
    isExternal: true,
  },
];

export const LIVE_DEPLOYMENT_CHECKS: LiveCheckMetric[] = [
  {
    label: "Active Health & Hardware",
    value: "266.3 ms CUDA",
    detail:
      "Verified 6/12/2026 on Modal serverless NVIDIA L4 with final checkpoint fingerprint 513ebfeb921a and public unauthenticated access.",
  },
  {
    label: "Turn 1 Generation",
    value: "1,337.56 ms Modal",
    detail:
      "1,646.9 ms browser end-to-end (89 input tokens → 7 output tokens across 1 WhatsApp bubble).",
  },
  {
    label: "Turn 2 Warm KV Cache",
    value: "259.19 ms Modal",
    detail:
      "550.7 ms browser end-to-end with active container (125 input tokens → 9 output tokens across 2 bubbles).",
  },
  {
    label: "Input & Cold-Start Guards",
    value: "HTTP 422 · 180 s idle",
    detail:
      "Blank messages disable submit, seed -1 preserves draft with alert, max 2,000 chars/bubble · 12 bubbles · 40 turns · 65,536 bytes; scales to zero after 180 s.",
  },
];
