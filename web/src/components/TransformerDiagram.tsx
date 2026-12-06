const olive = "var(--olive)";

type StageTone = "neutral" | "olive" | "amber" | "solid";

function Stage({
  y,
  height,
  label,
  detail,
  tone = "neutral",
}: {
  y: number;
  height: number;
  label: string;
  detail?: string;
  tone?: StageTone;
}) {
  const palette: Record<
    StageTone,
    { fill: string; stroke: string; title: string; sub: string }
  > = {
    neutral: {
      fill: "var(--bg-surface)",
      stroke: "var(--border-strong)",
      title: "var(--ink)",
      sub: "var(--ink-muted)",
    },
    olive: {
      fill: "var(--bg-olive-wash)",
      stroke: "var(--olive-border)",
      title: "var(--olive-ink)",
      sub: "var(--olive-deep)",
    },
    amber: {
      fill: "var(--amber-bg)",
      stroke: "var(--amber-border)",
      title: "var(--amber-ink)",
      sub: "var(--ink-muted)",
    },
    solid: {
      fill: olive,
      stroke: "var(--olive-deep)",
      title: "#FFFFFF",
      sub: "rgba(255, 255, 255, 0.88)",
    },
  };
  const colors = palette[tone];

  return (
    <g textAnchor="middle">
      <rect
        x="130"
        y={y}
        width="340"
        height={height}
        rx="8"
        fill={colors.fill}
        stroke={colors.stroke}
        strokeWidth="1.5"
      />
      <text
        x="300"
        y={detail ? y + height * 0.43 : y + height * 0.6}
        fontSize="14.5"
        fontWeight="600"
        fill={colors.title}
      >
        {label}
      </text>
      {detail && (
        <text
          x="300"
          y={y + height * 0.77}
          fontSize="11.5"
          className="font-mono"
          fill={colors.sub}
        >
          {detail}
        </text>
      )}
    </g>
  );
}

function Add({ y }: { y: number }) {
  return (
    <g>
      <circle
        cx="300"
        cy={y}
        r="12"
        fill={olive}
        stroke="var(--bg-surface)"
        strokeWidth="2"
      />
      <path
        d={`M294 ${y}h12 M300 ${y - 6}v12`}
        stroke="#FFFFFF"
        strokeWidth="2"
        strokeLinecap="round"
      />
    </g>
  );
}

function Note({
  y,
  start,
  title,
  detail,
}: {
  y: number;
  start: number;
  title: string;
  detail: string;
}) {
  return (
    <g>
      <path
        d={`M${start} ${y}H594`}
        stroke="var(--olive-border)"
        strokeWidth="1.75"
        strokeDasharray="4 3"
      />
      <circle cx="594" cy={y} r="3.5" fill={olive} />
      <text x="610" y={y - 3} fontSize="14.5" fontWeight="600" fill="var(--ink)">
        {title}
      </text>
      <text x="610" y={y + 16} fontSize="12.5" fill="var(--ink-muted)">
        {detail}
      </text>
    </g>
  );
}

export default function TransformerDiagram() {
  return (
    <figure className="rounded-2xl border border-[var(--border)] bg-[var(--bg-surface)] p-4 sm:p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-3">
        <div>
          <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--olive)]">
            Decoder Forward Pass · Attention Is All You Need Layout
          </p>
          <p className="text-sm font-medium text-[var(--ink)]">
            ModernDecoder (24 Pre-RMSNorm Blocks · Causal RoPE · SwiGLU · Tied
            Embeddings)
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-[var(--ink-muted)]">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--amber-border)] bg-[var(--amber-bg)] px-2.5 py-0.5 text-[var(--amber-ink)]">
            Attention + RoPE
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--olive-border)] bg-[var(--bg-olive-wash)] px-2.5 py-0.5 text-[var(--olive-ink)]">
            SwiGLU / Tied Proj
          </span>
        </div>
      </div>

      <div
        className="overflow-x-auto"
        tabIndex={0}
        aria-label="Scrollable ModernDecoder architecture diagram"
      >
        <svg
          viewBox="0 0 980 800"
          role="img"
          aria-labelledby="decoder-title decoder-desc"
          className="mx-auto w-full min-w-[740px] max-w-[980px] fill-[var(--ink)]"
        >
          <title id="decoder-title">
            ModernDecoder vertical architecture from input token IDs to
            next-token probabilities
          </title>
          <desc id="decoder-desc">
            Read from bottom to top in Vaswani et al. (2017) style. Input token
            IDs enter a weight-tied 8,192 by 768 Byte-BPE embedding, pass through
            24 Pre-RMSNorm decoder blocks containing 12-head causal RoPE
            self-attention and a 2,048-wide SwiGLU feed-forward network with left
            residual connections, followed by a final RMSNorm, tied LM head, and
            softmax.
          </desc>

          <defs>
            <marker
              id="flow-up"
              viewBox="0 0 8 8"
              markerWidth="5.5"
              markerHeight="5.5"
              refX="7.5"
              refY="4"
              orient="auto"
            >
              <path d="M0 0 L8 4 L0 8 Z" fill={olive} />
            </marker>
            <marker
              id="tie-arrow"
              viewBox="0 0 8 8"
              markerWidth="5"
              markerHeight="5"
              refX="7.5"
              refY="4"
              orient="auto"
            >
              <path d="M0 1 L8 4 L0 7 Z" fill="var(--olive-moss)" />
            </marker>
            <marker
              id="rope-arrow"
              viewBox="0 0 8 8"
              markerWidth="5"
              markerHeight="5"
              refX="7.5"
              refY="4"
              orient="auto"
            >
              <path d="M0 0 L8 4 L0 8 Z" fill="var(--amber-ink)" />
            </marker>
          </defs>

          {/* Outer N=24x Decoder Block container */}
          <rect
            x="58"
            y="200"
            width="504"
            height="422"
            rx="18"
            fill="var(--bg-canvas)"
            stroke="var(--olive-border)"
            strokeWidth="1.75"
          />
          <rect x="74" y="214" width="66" height="24" rx="12" fill={olive} />
          <text
            x="107"
            y="230"
            textAnchor="middle"
            fontSize="11.5"
            fontWeight="700"
            className="font-mono"
            fill="#FFFFFF"
          >
            N = 24×
          </text>
          <text
            x="546"
            y="230"
            textAnchor="end"
            fontSize="11.5"
            className="font-mono"
            fill="var(--olive-deep)"
          >
            DecoderBlock · Pre-RMSNorm
          </text>

          {/* Weight-tying dashed bracket connecting embedding and LM head */}
          <path
            d="M130 680 H28 V101 H126"
            fill="none"
            stroke="var(--olive-moss)"
            strokeWidth="1.5"
            strokeDasharray="5 4"
            markerEnd="url(#tie-arrow)"
          />
          <text
            x="17"
            y="390"
            transform="rotate(-90 17 390)"
            textAnchor="middle"
            fontSize="11"
            className="font-mono"
            fill="var(--olive)"
          >
            weight-tied (6,291,456 params)
          </text>

          {/* Main vertical spine + both residual paths */}
          {[
            "M300 736 V706",
            "M300 656 V586",
            "M300 546 V528",
            "M300 472 V450",
            "M300 424 V400",
            "M300 360 V344",
            "M300 290 V270",
            "M300 244 V188",
            "M300 144 V126",
            "M300 78 V60",
            "M300 602 H92 V436 H286",
            "M300 412 H92 V256 H286",
          ].map((d) => (
            <path
              key={d}
              d={d}
              fill="none"
              stroke={olive}
              strokeWidth="1.85"
              markerEnd="url(#flow-up)"
            />
          ))}

          {/* Residual dots at branch points */}
          <circle cx="300" cy="602" r="3.5" fill={olive} />
          <circle cx="300" cy="412" r="3.5" fill={olive} />

          {/* RoPE badge feeding Q,K into Causal Self-Attention */}
          <rect
            x="484"
            y="478"
            width="68"
            height="42"
            rx="7"
            fill="var(--bg-surface)"
            stroke="var(--amber-border)"
            strokeWidth="1.4"
          />
          <text
            x="518"
            y="495"
            textAnchor="middle"
            fontSize="11.5"
            fontWeight="700"
            fill="var(--amber-ink)"
          >
            RoPE
          </text>
          <text
            x="518"
            y="510"
            textAnchor="middle"
            fontSize="10"
            className="font-mono"
            fill="var(--ink-muted)"
          >
            θ = 10k
          </text>
          <path
            d="M484 499 H472"
            fill="none"
            stroke="var(--amber-ink)"
            strokeWidth="1.6"
            markerEnd="url(#rope-arrow)"
          />

          {/* Bottom-to-top computation stack */}
          <Stage
            y={736}
            height={42}
            label="Input Token IDs"
            detail="ctx ≤ 1,024 · BOS = 0 · EOS = 1"
            tone="neutral"
          />
          <Stage
            y={656}
            height={48}
            label="Byte-BPE Embedding"
            detail="8,192 × 768 · UTF-8 lossless"
            tone="olive"
          />
          <Stage
            y={546}
            height={38}
            label="Pre-RMSNorm"
            detail="ε = 1e−6 · FP32 variance"
            tone="neutral"
          />
          <Stage
            y={472}
            height={54}
            label="Causal Multi-Head Self-Attention"
            detail="12 heads × 64d · Flash SDPA · QKV + O proj"
            tone="amber"
          />
          <Add y={436} />
          <Stage
            y={360}
            height={38}
            label="Pre-RMSNorm"
            detail="ε = 1e−6 · FP32 variance"
            tone="neutral"
          />
          <Stage
            y={290}
            height={52}
            label="SwiGLU Feed-Forward"
            detail="768 → 2,048 → 768 · SiLU(gate) × up → down"
            tone="olive"
          />
          <Add y={256} />
          <Stage
            y={144}
            height={42}
            label="Final RMSNorm"
            detail="ε = 1e−6 · +768 weights"
            tone="neutral"
          />
          <Stage
            y={78}
            height={46}
            label="Linear LM Head"
            detail="768 → 8,192 · bias-free · tied"
            tone="olive"
          />
          <Stage
            y={18}
            height={40}
            label="Softmax"
            detail="Next-token probabilities · 8,192 vocab"
            tone="solid"
          />

          {/* Right-side engineering annotations */}
          <Note
            y={165}
            start={470}
            title="176,198,400 total parameters"
            detail="Includes +768 final RMSNorm weights"
          />
          <Note
            y={316}
            start={562}
            title="7,079,424 params / block"
            detail="24 layers · 169.91M weights (96.43%)"
          />
          <Note
            y={499}
            start={562}
            title="KV-cached BF16 decoding"
            detail="Reuses past K/V tensors per token"
          />
          <Note
            y={680}
            start={470}
            title="6,291,456 tied weights"
            detail="3.57% of model · counted once"
          />
          <Note
            y={757}
            start={470}
            title="1,024-token context"
            detail="88.45% complete WhatsApp fit"
          />
        </svg>
      </div>

      <figcaption className="border-t border-[var(--border)] pt-3 text-xs sm:text-sm leading-relaxed text-[var(--ink-muted)]">
        <strong className="font-semibold text-[var(--ink)]">
          Read bottom to top
        </strong>{" "}
        (adapted from Vaswani et al., 2017). Unlike original post-norm
        Transformers, each sublayer applies{" "}
        <code className="font-mono text-xs text-[var(--ink)]">Pre-RMSNorm</code>{" "}
        before computation while preserving clean identity paths around both
        sublayers; <code className="font-mono text-xs text-[var(--ink)]">RoPE</code>{" "}
        rotates Q/K inside every layer rather than adding sinusoidal vectors at
        the embedding bottom.
      </figcaption>
    </figure>
  );
}
