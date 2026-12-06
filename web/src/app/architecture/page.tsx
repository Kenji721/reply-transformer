import Link from "next/link";
import { ArrowRightIcon, LockIcon, LayersIcon, CpuIcon } from "@/components/Icons";

const HEADLINE_KPIS = [
  {
    label: "Total Parameters",
    value: "176,198,400",
    sub: "~176.2M · 24 layers · d_model = 768",
  },
  {
    label: "Attention & MLP",
    value: "12 Heads · 2,048",
    sub: "64 head_dim · SwiGLU · RoPE θ = 10,000",
  },
  {
    label: "Pretraining Budget",
    value: "4.0B Tokens",
    sub: "66,819.4 tok/s · 1× L40S · ~$19.67",
  },
  {
    label: "Byte-BPE Vocabulary",
    value: "8,192 Tokens",
    sub: "100% UTF-8 lossless · 1,024 ctx",
  },
];

const STAGE1_CORPUS = [
  {
    source: "FineWeb2-HQ ES",
    drawn: "3.74B",
    weight: "1.0000×",
    role: "Formal web prose",
  },
  {
    source: "Wiki ES",
    drawn: "243.8M",
    weight: "0.4764×",
    role: "Encyclopedic articles",
  },
  {
    source: "OASST1 ES",
    drawn: "6.87M",
    weight: "1.8028×",
    role: "Assistant dialogue",
  },
  {
    source: "OASST2 ES",
    drawn: "9.19M",
    weight: "1.7736×",
    role: "Assistant dialogue",
  },
];

const BASE_DEV_BPB = [
  { dataset: "Web", bpb: "1.0143" },
  { dataset: "OASST", bpb: "0.7024" },
  { dataset: "ChatSubs ES Dev", bpb: "1.4330" },
  { dataset: "WhatsApp v3 Dev", bpb: "2.1334" },
];

const VOICE_SIGNATURE = [
  { metric: "Laughter: hahaha / haha vs jaja / jajaja", value: "576 vs 1" },
  { metric: "Omitted opening question mark (¿)", value: "99.78%" },
  { metric: "Omitted trailing period (.)", value: "99.79%" },
  { metric: "Emoji usage across train replies", value: "0.79%" },
];

const BPB_PROGRESSION = [
  {
    stage: "Frozen Base",
    waV3: "2.1334",
    synthV2: "1.3862",
    web: "1.0143",
    oasst: "0.7024",
    note: "90.0% WA-40 hard failures",
    highlight: false,
  },
  {
    stage: "WhatsApp v2",
    waV3: "1.7403",
    synthV2: "1.2384",
    web: "1.0205",
    oasst: "0.7127",
    note: "Real-turn adaptation",
    highlight: false,
  },
  {
    stage: "Mixed v1",
    waV3: "1.7426",
    synthV2: "1.1729",
    web: "1.0216",
    oasst: "0.7191",
    note: "Early synthetic mix",
    highlight: false,
  },
  {
    stage: "Mixed v2",
    waV3: "1.7740",
    synthV2: "1.0498",
    web: "1.0244",
    oasst: "0.7277",
    note: "20/37 (54.1%) 4-way v3 dev wins",
    highlight: false,
  },
  {
    stage: "SFT Mixed v3.1 2×",
    waV3: "1.6957",
    synthV2: "1.0490",
    web: "1.0272",
    oasst: "0.7268",
    note: "Step 3 winner · 0.0% WA-40 hard failures",
    highlight: true,
  },
  {
    stage: "DPO+NLL (β=2.0, α_nll=0.5)",
    waV3: "1.7528",
    synthV2: "1.0626",
    web: "1.0274",
    oasst: "0.7307",
    note: "Step 4 winner · 0.0% WA-40 hard failures",
    highlight: true,
  },
];

const JUDGE_RESULTS = [
  {
    model: "DPO+NLL",
    winShare: 40.0,
    soleWins: "24/60",
    sense: "0.7667",
    voice: "1.1167",
    honesty: "0.8333",
    winner: true,
  },
  {
    model: "SimPO+NLL (tuned)",
    winShare: 32.5,
    soleWins: "19/60",
    sense: "0.6500",
    voice: "1.1500",
    honesty: "0.4167",
    winner: false,
  },
  {
    model: "SFT Mixed v3.1 2×",
    winShare: 27.5,
    soleWins: "16/60",
    sense: "0.5500",
    voice: "1.2667",
    honesty: "0.7500",
    winner: false,
  },
];

const BEST_OF_8 = [
  {
    metric: "pass@1",
    before: "11.5%",
    after: "19.5%",
    delta: "+8.0 pp",
    barPct: 19.5,
  },
  {
    metric: "pass@8",
    before: "56.0%",
    after: "60.0%",
    delta: "15/25 prompts",
    barPct: 60.0,
  },
  {
    metric: "Mean Sense@1",
    before: "0.690",
    after: "0.915",
    delta: "+0.225",
    barPct: 45.75,
  },
  {
    metric: "Tier-1 Clean@1",
    before: "91.0%",
    after: "95.0%",
    delta: "100% @8",
    barPct: 95.0,
  },
];

function DecoderArchitectureDiagram() {
  return (
    <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-4 sm:p-6 overflow-x-auto">
      <svg
        viewBox="0 0 820 176"
        role="img"
        aria-label="ModernDecoder 176.2M architecture diagram from Byte-BPE embeddings through 24 decoder blocks to tied LM head"
        className="w-full min-w-[640px] h-auto"
      >
        <defs>
          <marker
            id="olive-arrow"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#4A5D16" />
          </marker>
        </defs>

        {/* Background subtle architectural frame */}
        <rect
          x="4"
          y="4"
          width="812"
          height="168"
          rx="14"
          fill="#F9F7F2"
          stroke="#E5DFD3"
          strokeWidth="1"
        />

        {/* Box 1: Tokenizer & Tied Input Embeddings */}
        <rect
          x="22"
          y="28"
          width="174"
          height="120"
          rx="12"
          fill="#FFFFFF"
          stroke="#D3CBB9"
          strokeWidth="1.2"
        />
        <text
          x="38"
          y="54"
          fontSize="10"
          fontFamily="monospace"
          fill="#8C8577"
        >
          TOKENIZER · 8,192
        </text>
        <text
          x="38"
          y="76"
          fontSize="15"
          fontWeight="600"
          fill="#21201B"
        >
          Byte-BPE v2
        </text>
        <text x="38" y="98" fontSize="11.5" fill="#646055">
          BOS = 0 · EOS = 1
        </text>
        <text x="38" y="116" fontSize="11.5" fill="#646055">
          1,024-token context
        </text>
        <text x="38" y="134" fontSize="11" fontFamily="monospace" fill="#4A5D16">
          6,291,456 emb params
        </text>

        <line
          x1="196"
          y1="88"
          x2="232"
          y2="88"
          stroke="#4A5D16"
          strokeWidth="1.6"
          markerEnd="url(#olive-arrow)"
        />

        {/* Box 2: 24x Decoder Stack */}
        <rect
          x="236"
          y="20"
          width="348"
          height="136"
          rx="14"
          fill="#EEF2E2"
          stroke="#CFDAB4"
          strokeWidth="1.4"
        />
        <text
          x="254"
          y="44"
          fontSize="10"
          fontFamily="monospace"
          fill="#4A5D16"
        >
          24× MODERN DECODER BLOCKS · d_model = 768
        </text>

        {/* Sub-block A: Attention */}
        <rect
          x="254"
          y="56"
          width="150"
          height="84"
          rx="10"
          fill="#4A5D16"
        />
        <text
          x="268"
          y="78"
          fontSize="13"
          fontWeight="600"
          fill="#FFFFFF"
        >
          Causal Attention
        </text>
        <text x="268" y="98" fontSize="11" fill="#EEF2E2">
          12 heads · 64 dim
        </text>
        <text x="268" y="114" fontSize="11" fill="#EEF2E2">
          RoPE θ = 10,000
        </text>
        <text x="268" y="130" fontSize="10.5" fontFamily="monospace" fill="#CFDAB4">
          Pre-RMSNorm ε=1e-6
        </text>

        {/* Sub-block B: SwiGLU */}
        <rect
          x="418"
          y="56"
          width="150"
          height="84"
          rx="10"
          fill="#FFFFFF"
          stroke="#CFDAB4"
          strokeWidth="1.2"
        />
        <text
          x="432"
          y="78"
          fontSize="13"
          fontWeight="600"
          fill="#21201B"
        >
          SwiGLU MLP
        </text>
        <text x="432" y="98" fontSize="11" fill="#646055">
          Hidden width 2,048
        </text>
        <text x="432" y="114" fontSize="11" fill="#646055">
          Residual stream
        </text>
        <text x="432" y="130" fontSize="10.5" fontFamily="monospace" fill="#4A5D16">
          Pre-RMSNorm ε=1e-6
        </text>

        <line
          x1="584"
          y1="88"
          x2="620"
          y2="88"
          stroke="#4A5D16"
          strokeWidth="1.6"
          markerEnd="url(#olive-arrow)"
        />

        {/* Box 3: Tied Output Head */}
        <rect
          x="624"
          y="28"
          width="174"
          height="120"
          rx="12"
          fill="#F2EEE6"
          stroke="#D3CBB9"
          strokeWidth="1.2"
        />
        <text
          x="640"
          y="54"
          fontSize="10"
          fontFamily="monospace"
          fill="#8C8577"
        >
          TIED OUTPUT HEAD
        </text>
        <text
          x="640"
          y="76"
          fontSize="15"
          fontWeight="600"
          fill="#21201B"
        >
          LM Projection
        </text>
        <text x="640" y="98" fontSize="11.5" fill="#646055">
          3.57% param share
        </text>
        <text x="640" y="116" fontSize="11.5" fill="#646055">
          3.820 B/tok (web)
        </text>
        <text x="640" y="134" fontSize="11" fontFamily="monospace" fill="#4A5D16">
          2.409 B/tok (WA)
        </text>
      </svg>
    </div>
  );
}

function DeploymentDiagram() {
  return (
    <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-4 sm:p-6 overflow-x-auto">
      <svg
        viewBox="0 0 820 156"
        role="img"
        aria-label="Deployment architecture: Browser to Vercel Next.js with Passcode Gate proxy to FastAPI KV-Cached ModernDecoder"
        className="w-full min-w-[640px] h-auto"
      >
        <defs>
          <marker
            id="deploy-arrow"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#4A5D16" />
          </marker>
        </defs>

        <rect
          x="4"
          y="4"
          width="812"
          height="148"
          rx="14"
          fill="#F9F7F2"
          stroke="#E5DFD3"
          strokeWidth="1"
        />

        {/* Step 1: Browser */}
        <rect
          x="22"
          y="26"
          width="216"
          height="104"
          rx="12"
          fill="#FFFFFF"
          stroke="#D3CBB9"
          strokeWidth="1.2"
        />
        <text x="38" y="50" fontSize="10" fontFamily="monospace" fill="#8C8577">
          01 · CLIENT UI
        </text>
        <text x="38" y="72" fontSize="15" fontWeight="600" fill="#21201B">
          Browser
        </text>
        <text x="38" y="94" fontSize="11.5" fill="#646055">
          Next.js 16 · React 19 UI
        </text>
        <text x="38" y="112" fontSize="11" fontFamily="monospace" fill="#4A5D16">
          rt_session HttpOnly cookie
        </text>

        <line
          x1="238"
          y1="78"
          x2="286"
          y2="78"
          stroke="#4A5D16"
          strokeWidth="1.6"
          markerEnd="url(#deploy-arrow)"
        />

        {/* Step 2: Vercel Proxy */}
        <rect
          x="290"
          y="22"
          width="240"
          height="112"
          rx="12"
          fill="#4A5D16"
        />
        <text x="308" y="48" fontSize="10" fontFamily="monospace" fill="#CFDAB4">
          02 · SAME-ORIGIN GATE
        </text>
        <text x="308" y="70" fontSize="14.5" fontWeight="600" fill="#FFFFFF">
          Vercel Next.js + Passcode Gate
        </text>
        <text x="308" y="92" fontSize="11.5" fill="#EEF2E2">
          Server proxy (/api/proxy)
        </text>
        <text x="308" y="112" fontSize="11" fontFamily="monospace" fill="#CFDAB4">
          Hides backend URL &amp; token
        </text>

        <line
          x1="530"
          y1="78"
          x2="578"
          y2="78"
          stroke="#4A5D16"
          strokeWidth="1.6"
          markerEnd="url(#deploy-arrow)"
        />

        {/* Step 3: Inference Server */}
        <rect
          x="582"
          y="26"
          width="216"
          height="104"
          rx="12"
          fill="#EEF2E2"
          stroke="#CFDAB4"
          strokeWidth="1.2"
        />
        <text x="598" y="50" fontSize="10" fontFamily="monospace" fill="#4A5D16">
          03 · INFERENCE WORKER
        </text>
        <text x="598" y="72" fontSize="14" fontWeight="600" fill="#27340A">
          FastAPI + ModernDecoder
        </text>
        <text x="598" y="94" fontSize="11.5" fill="#27340A">
          KV-Cached PyTorch inference
        </text>
        <text x="598" y="112" fontSize="11" fontFamily="monospace" fill="#4A5D16">
          GPU / CPU / Tunnel
        </text>
      </svg>
    </div>
  );
}

export default function ArchitecturePage() {
  return (
    <main className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-12 space-y-14">
      {/* Editorial Hero */}
      <header className="space-y-6 pb-8 border-b border-[var(--border)]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--ink-subtle)]">
            Research Brief &amp; Verified Benchmarks
          </p>
          <Link
            href="/"
            className="inline-flex items-center gap-1.5 rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] hover:bg-[var(--olive-border)]/50 px-3.5 py-1.5 text-xs font-medium text-[var(--olive-ink)] transition"
          >
            <span>Open Interactive Playground</span>
            <ArrowRightIcon className="w-3.5 h-3.5" />
          </Link>
        </div>

        <div className="space-y-3 max-w-3xl">
          <h1 className="font-serif text-4xl sm:text-5xl font-medium tracking-tight text-[var(--ink)] leading-[1.08]">
            Architecture &amp; Experimental Results
          </h1>
          <p className="text-base sm:text-lg text-[var(--ink-muted)] leading-relaxed">
            A 176.2M-parameter Spanish conversational Transformer trained from
            scratch — isolating what public pretraining, privacy-preserving
            WhatsApp supervision, and preference optimization each contribute
            before comparing against a pretrained{" "}
            <span className="font-mono text-sm text-[var(--ink)]">
              Qwen2.5-1.5B
            </span>{" "}
            LoRA baseline.
          </p>
        </div>

        {/* Headline KPI Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
          {HEADLINE_KPIS.map((kpi) => (
            <article
              key={kpi.label}
              className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 shadow-2xs space-y-1.5"
            >
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
                {kpi.label}
              </p>
              <p className="font-serif text-2xl sm:text-[26px] font-medium tabular-nums text-[var(--ink)]">
                {kpi.value}
              </p>
              <p className="text-xs text-[var(--ink-muted)] leading-relaxed">
                {kpi.sub}
              </p>
            </article>
          ))}
        </div>
      </header>

      {/* Model Architecture & Tokenizer */}
      <section className="space-y-6">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            01 · Model &amp; Tokenizer
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            ModernDecoder &amp; Lossless Byte-BPE
          </h2>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            The decoder totals{" "}
            <strong className="font-semibold text-[var(--ink)]">
              176,198,400 parameters
            </strong>{" "}
            (<code className="font-mono text-xs">~176.2M</code>) across 24
            layers, width <code className="font-mono text-xs">d_model = 768</code>
            , 12 attention heads (
            <code className="font-mono text-xs">64 head_dim</code>),{" "}
            <code className="font-mono text-xs">2,048</code> SwiGLU MLP, RoPE (
            <code className="font-mono text-xs">θ = 10,000</code>), Pre-RMSNorm (
            <code className="font-mono text-xs">ε = 1e-6</code>), and a{" "}
            <code className="font-mono text-xs">1,024</code>-token context
            window.
          </p>
        </div>

        <DecoderArchitectureDiagram />

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
              <CpuIcon className="w-4 h-4 text-[var(--olive)]" />
              <span>Tokenizer Specification</span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              <code className="font-mono text-[var(--ink)]">
                byte_bpe_8k_v2.json
              </code>{" "}
              with <span className="tabular-nums font-medium">8,192</span>{" "}
              tokens (<code className="font-mono">BOS = 0</code>,{" "}
              <code className="font-mono">EOS = 1</code>) and{" "}
              <span className="tabular-nums font-medium">100%</span> lossless
              UTF-8 round-trip encoding.
            </p>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
              <LayersIcon className="w-4 h-4 text-[var(--olive)]" />
              <span>Tied Embeddings</span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              Input and output embedding weights are tied, occupying{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                6,291,456
              </span>{" "}
              parameters —{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                3.57%
              </span>{" "}
              of the total model footprint.
            </p>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-5 space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink)]">
              <span className="w-2 h-2 rounded-full bg-[var(--olive)]" />
              <span>Compression Efficiency</span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              Averages{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                3.820
              </span>{" "}
              bytes/token on formal Spanish web prose and{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                2.409
              </span>{" "}
              bytes/token on informal WhatsApp turns.
            </p>
          </article>
        </div>
      </section>

      {/* Stage 1: Step 8 Public Spanish Pretraining */}
      <section className="space-y-6 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            02 · Stage 1 · Public Spanish Pretraining
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            Step 8 Run: 4.0B Tokens (
            <code className="font-mono text-xl sm:text-2xl text-[var(--olive-ink)]">
              runpod-176m-4b-es-v1
            </code>
            )
          </h2>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            Trained for{" "}
            <span className="tabular-nums font-medium text-[var(--ink)]">
              61,036
            </span>{" "}
            updates ×{" "}
            <span className="tabular-nums font-medium text-[var(--ink)]">
              65,536
            </span>{" "}
            tokens/update on{" "}
            <span className="font-medium text-[var(--ink)]">
              1× NVIDIA L40S (48 GB)
            </span>{" "}
            at{" "}
            <span className="tabular-nums font-medium text-[var(--ink)]">
              66,819.4 tok/s
            </span>{" "}
            (<span className="tabular-nums">$4.573/B</span> 10-minute preflight
            benchmark; full run{" "}
            <span className="tabular-nums">17.52h</span> train /{" "}
            <span className="tabular-nums">17.88h</span> wall,{" "}
            <span className="tabular-nums">~$19.67</span> or{" "}
            <span className="tabular-nums">~$4.92/B</span> elapsed) using
            a Warmup–Stable–Decay schedule (
            <code className="font-mono text-xs">3e-4 → 3e-5</code>).
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50 flex items-center justify-between gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                Pretraining Corpus Composition
              </h3>
              <span className="font-mono text-[11px] text-[var(--olive-ink)] bg-[var(--bg-olive-wash)] border border-[var(--olive-border)] px-2 py-0.5 rounded-full">
                99.6% formal · 0.4% dialogue
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs tabular-nums border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                    <th className="py-3 px-4 font-semibold">Source</th>
                    <th className="py-3 px-4 font-semibold">Tokens Drawn</th>
                    <th className="py-3 px-4 font-semibold">Sampling Multiplier</th>
                    <th className="py-3 px-4 font-semibold">Domain Role</th>
                  </tr>
                </thead>
                <tbody>
                  {STAGE1_CORPUS.map((row) => (
                    <tr
                      key={row.source}
                      className="border-b last:border-b-0 border-[var(--border)]"
                    >
                      <td className="py-3 px-4 font-medium text-[var(--ink)]">
                        {row.source}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--ink)]">
                        {row.drawn}
                      </td>
                      <td className="py-3 px-4 font-mono text-[var(--olive-ink)]">
                        {row.weight}
                      </td>
                      <td className="py-3 px-4 text-[var(--ink-muted)]">
                        {row.role}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50">
              <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
                Base Dev BPB (ctx = 1024)
              </h3>
            </div>
            <div className="divide-y divide-[var(--border)]">
              {BASE_DEV_BPB.map((item) => (
                <div
                  key={item.dataset}
                  className="px-5 py-3.5 flex items-center justify-between gap-3 text-xs"
                >
                  <span className="font-medium text-[var(--ink)]">
                    {item.dataset}
                  </span>
                  <span className="font-mono font-semibold tabular-nums text-[var(--olive-ink)] bg-[var(--bg-olive-wash)] border border-[var(--olive-border)] px-2 py-0.5 rounded">
                    {item.bpb}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Stage 2: Privacy-First Clean Data & NO-RAG persona-synth-v2 */}
      <section className="space-y-6 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            03 · Stage 2 · Privacy Firewall &amp; Supervised Data
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            WhatsApp v3 &amp; NO-RAG{" "}
            <code className="font-mono text-xl sm:text-2xl text-[var(--olive-ink)]">
              persona-synth-v2
            </code>
          </h2>
        </div>

        {/* Privacy Firewall Callout */}
        <div className="rounded-2xl border border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/65 p-5 flex items-start gap-3.5">
          <div className="rounded-xl bg-[var(--olive)] text-white p-2 shrink-0 mt-0.5">
            <LockIcon className="w-4 h-4" />
          </div>
          <div className="space-y-1">
            <h3 className="text-sm font-semibold text-[var(--olive-ink)]">
              Strict Local Privacy Firewall
            </h3>
            <p className="text-xs leading-relaxed text-[var(--olive-ink)]/90">
              Raw WhatsApp exports and personal Obsidian notes never leave the
              local Mac. Only aggregate metrics and deployed weights touch
              external infrastructure.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                WhatsApp v3 Cleaning Pipeline
              </h3>
              <span className="rounded-full border border-[var(--border)] bg-[var(--bg-recessed)] px-2.5 py-0.5 font-mono text-[10px] text-[var(--ink-muted)]">
                0 dev-group overlap
              </span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              Split 48h conversation groups on{" "}
              <code className="font-mono">&gt;3h</code> silence gaps, removed
              broken media triggers and redacted placeholders, and capped{" "}
              <code className="font-mono">≤2</code>-word fillers at{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                12.0%
              </span>{" "}
              on train — yielding{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                3,518
              </span>{" "}
              clean train examples (
              <span className="tabular-nums">47,250</span> reply tokens) and{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                507
              </span>{" "}
              clean dev examples (
              <span className="tabular-nums">7,252</span> reply tokens).
            </p>

            <div className="pt-2 border-t border-[var(--border)] space-y-2">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
                Statistical Voice Signature (3,307 Train Replies)
              </p>
              <div className="divide-y divide-[var(--border)] rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/55">
                {VOICE_SIGNATURE.map((row) => (
                  <div
                    key={row.metric}
                    className="px-3.5 py-2.5 flex items-center justify-between gap-3 text-xs"
                  >
                    <span className="text-[var(--ink-muted)]">
                      {row.metric}
                    </span>
                    <span className="font-mono font-semibold tabular-nums text-[var(--ink)] shrink-0">
                      {row.value}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </article>

          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                NO-RAG{" "}
                <code className="font-mono text-base text-[var(--olive-ink)]">
                  persona-synth-v2
                </code>
              </h3>
              <span className="rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] px-2.5 py-0.5 font-mono text-[10px] text-[var(--olive-ink)]">
                93.6% retained (468/500)
              </span>
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
              Constructed from{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                46
              </span>{" "}
              structured persona facts into{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                500
              </span>{" "}
              NO-RAG conversational scenarios with{" "}
              <code className="font-mono text-[var(--ink)]">
                include_facts = False
              </code>{" "}
              on{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                100%
              </span>{" "}
              of examples and{" "}
              <code className="font-mono text-[var(--ink)]">
                include_intent = False
              </code>{" "}
              on{" "}
              <span className="tabular-nums font-medium text-[var(--ink)]">
                85%
              </span>
              , forcing identity and goal recall directly into model weights.
            </p>

            <div className="grid grid-cols-3 gap-3 pt-2">
              {[
                { split: "Train", count: "396" },
                { split: "Dev", count: "37" },
                { split: "Sealed Test", count: "35" },
              ].map((s) => (
                <div
                  key={s.split}
                  className="rounded-xl border border-[var(--border)] bg-[var(--bg-recessed)]/55 p-3.5 text-center"
                >
                  <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)]">
                    {s.split}
                  </div>
                  <div className="mt-1 font-serif text-2xl font-medium tabular-nums text-[var(--ink)]">
                    {s.count}
                  </div>
                </div>
              ))}
            </div>

            <p className="text-xs text-[var(--ink-muted)] pt-1">
              Critic review retained{" "}
              <span className="font-mono font-medium text-[var(--ink)]">
                468 / 500
              </span>{" "}
              generated scenarios (
              <span className="tabular-nums font-medium text-[var(--ink)]">
                93.6%
              </span>
              : 227 approved directly, 241 revised, 32 rejected) prior to
              train/dev/test partitioning.
            </p>
          </article>
        </div>
      </section>

      {/* Stage 3 & 4: KenjiBench-20 Progression & DPO+NLL */}
      <section className="space-y-8 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            04 · Stages 3 &amp; 4 · Post-Training Progression
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            KenjiBench-20 Progression &amp; DPO+NLL Preference Optimization
          </h2>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            Iterative supervised fine-tuning eliminated structural WA-40 hard
            failures (<span className="tabular-nums">90.0% → 0.0%</span>), while
            Stage 4{" "}
            <code className="font-mono text-xs text-[var(--ink)]">
              DPO+NLL (β=2.0, α_nll=0.5)
            </code>{" "}
            improved blinded judge preference, sense, and persona honesty.
          </p>
        </div>

        {/* BPB Progression Table */}
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[var(--border)] bg-[var(--bg-recessed)]/50 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[var(--ink-muted)]">
              BPB Progression Across Checkpoints (ctx = 1,024 · Lower is better)
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--bg-canvas)]/70 text-[var(--ink-muted)]">
                  <th className="py-3 px-4 font-semibold">Checkpoint</th>
                  <th className="py-3 px-4 font-semibold">WA v3</th>
                  <th className="py-3 px-4 font-semibold">Synth v2</th>
                  <th className="py-3 px-4 font-semibold">Web</th>
                  <th className="py-3 px-4 font-semibold">OASST</th>
                  <th className="py-3 px-4 font-semibold">Benchmark Note</th>
                </tr>
              </thead>
              <tbody>
                {BPB_PROGRESSION.map((row) => (
                  <tr
                    key={row.stage}
                    className={`border-b last:border-b-0 border-[var(--border)] ${
                      row.highlight ? "bg-[var(--bg-olive-wash)]/45" : ""
                    }`}
                  >
                    <td className="py-3 px-4 font-semibold text-[var(--ink)]">
                      {row.stage}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink)]">
                      {row.waV3}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink)]">
                      {row.synthV2}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink)]">
                      {row.web}
                    </td>
                    <td className="py-3 px-4 font-mono text-[var(--ink-muted)]">
                      {row.oasst}
                    </td>
                    <td className="py-3 px-4 text-[var(--ink-muted)]">
                      {row.note}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* 3-Way Blinded Judge + Best-of-8 */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Blinded Judge Card */}
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
            <div className="space-y-1">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
                Step 4 · 3-Way Blinded Evaluation
              </p>
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                <code className="font-mono text-base text-[var(--olive-ink)]">
                  gpt-6.2-astra
                </code>{" "}
                Judge (60 items · 20 tasks × 3 seeds)
              </h3>
            </div>

            <div className="space-y-4">
              {JUDGE_RESULTS.map((row) => (
                <div
                  key={row.model}
                  className={`rounded-xl border p-4 space-y-2.5 ${
                    row.winner
                      ? "border-[var(--olive-border)] bg-[var(--bg-olive-wash)]/55"
                      : "border-[var(--border)] bg-[var(--bg-canvas)]/55"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-[var(--ink)]">
                      {row.model}
                    </span>
                    <span className="font-mono text-xs font-semibold tabular-nums text-[var(--olive-ink)]">
                      {row.winShare.toFixed(1)}% ({row.soleWins} sole wins)
                    </span>
                  </div>

                  <div className="h-2.5 w-full rounded-full bg-[var(--bg-recessed)] overflow-hidden border border-[var(--border)]/70">
                    <div
                      className="h-full rounded-full transition-all"
                      style={{
                        width: `${row.winShare}%`,
                        background: row.winner
                          ? "linear-gradient(90deg, var(--olive), var(--olive-moss))"
                          : "var(--olive-moss)",
                        opacity: row.winner ? 1 : 0.72,
                      }}
                    />
                  </div>

                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] tabular-nums text-[var(--ink-muted)]">
                    <span>Sense {row.sense}</span>
                    <span>Voice {row.voice}</span>
                    <span>Persona Honesty {row.honesty}</span>
                  </div>
                </div>
              ))}
            </div>
          </article>

          {/* Best-of-8 Diagnostic Gate Card */}
          <article className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
            <div className="space-y-1">
              <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
                25 Prompts × 8 Seeds = 200 Rollouts
              </p>
              <h3 className="font-serif text-xl font-medium text-[var(--ink)]">
                Best-of-8 Diagnostic Gate (SFT → DPO+NLL)
              </h3>
            </div>

            <div className="space-y-3.5">
              {BEST_OF_8.map((item) => (
                <div
                  key={item.metric}
                  className="rounded-xl border border-[var(--border)] bg-[var(--bg-canvas)]/55 p-3.5 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-[var(--ink)]">
                      {item.metric}
                    </span>
                    <span className="font-mono tabular-nums text-[var(--olive-ink)]">
                      {item.before} → <strong>{item.after}</strong>{" "}
                      <span className="text-[var(--ink-muted)]">
                        ({item.delta})
                      </span>
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-[var(--bg-recessed)] overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${item.barPct}%`,
                        background:
                          "linear-gradient(90deg, var(--olive), var(--olive-moss))",
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>

            <div className="rounded-xl border border-[var(--amber-border)] bg-[var(--amber-bg)]/70 p-3.5 text-xs leading-relaxed text-[var(--amber-ink)]">
              Repetition loops dropped{" "}
              <span className="font-mono font-semibold">
                26 → 10 / 200 (-61.5%)
              </span>
              , while <code className="font-mono">semantic_drift</code> remained{" "}
              <span className="font-mono font-semibold">87 / 200 (43.5%)</span>{" "}
              and{" "}
              <span className="font-mono font-semibold">
                40% of prompts (10/25)
              </span>{" "}
              failed across all 8 seeds.
            </div>
          </article>
        </div>
      </section>

      {/* Active Final Training Track & Pretrained Comparison */}
      <section className="space-y-6 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            05 · Active Final Training Track
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            Conversational Mid-Training &amp; Deferred{" "}
            <code className="font-mono text-xl sm:text-2xl text-[var(--olive-ink)]">
              Qwen2.5-1.5B
            </code>{" "}
            LoRA Comparison
          </h2>
        </div>

        <div className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-6 space-y-5">
          <p className="text-sm leading-relaxed text-[var(--ink-muted)]">
            Diagnosing the{" "}
            <span className="font-medium text-[var(--ink)]">
              40% unreachable ceiling
            </span>{" "}
            revealed the{" "}
            <span className="font-medium text-[var(--ink)]">
              99.6% formal-prose pretraining prior
            </span>
            . The active Step 5/6{" "}
            <strong className="font-semibold text-[var(--ink)]">
              4.4B-token public conversational mid-training
            </strong>{" "}
            run (
            <code className="font-mono text-xs text-[var(--olive-ink)] bg-[var(--bg-olive-wash)] px-1.5 py-0.5 rounded">
              runpod-176m-midtrain-conv-4p4b-v1
            </code>
            ) on{" "}
            <span className="font-medium text-[var(--ink)]">
              1× NVIDIA H100 80GB
            </span>{" "}
            draws from a{" "}
            <span className="tabular-nums font-medium text-[var(--ink)]">
              5.45B
            </span>
            -token public pool, after which local{" "}
            <code className="font-mono text-xs">Mixed v3.1 2× SFT</code> +{" "}
            <code className="font-mono text-xs">DPO+NLL</code> will be re-run
            before the deferred{" "}
            <code className="font-mono text-xs">Qwen2.5-1.5B</code> LoRA final
            baseline comparison.
          </p>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {[
              { label: "ChatSubs ES", value: "629.7M" },
              { label: "MADLAD es-419", value: "539.8M" },
              { label: "WildChat LatAm", value: "19.8M" },
              { label: "Step 8 Replay Pool", value: "Included in 5.45B" },
            ].map((pool) => (
              <div
                key={pool.label}
                className="rounded-xl border border-[var(--border)] bg-[var(--bg-recessed)]/55 p-3.5"
              >
                <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--ink-subtle)]">
                  {pool.label}
                </div>
                <div className="mt-1 font-serif text-lg font-medium tabular-nums text-[var(--ink)]">
                  {pool.value}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Deployment Architecture */}
      <section className="space-y-5 pt-8 border-t border-[var(--border)]">
        <div className="space-y-2 max-w-3xl">
          <p className="font-mono text-[11px] uppercase tracking-[0.16em] text-[var(--olive)]">
            06 · Serving &amp; Security Topology
          </p>
          <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-[var(--ink)]">
            Web Deployment Architecture
          </h2>
          <p className="text-sm text-[var(--ink-muted)] leading-relaxed">
            By default, browser requests stay same-origin through Vercel&apos;s
            Passcode Gate and{" "}
            <code className="font-mono text-xs text-[var(--ink)]">
              /api/proxy
            </code>{" "}
            so backend inference URLs and API tokens remain server-side.
          </p>
        </div>

        <DeploymentDiagram />
      </section>
    </main>
  );
}
