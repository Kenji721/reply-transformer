const rows = [
  ["Clean WhatsApp dev", "2.0442", "1.7296", "2.0937", "1.7287"],
  ["Synthetic dev", "1.1730", "1.1874", "1.0532", "1.0702"],
  ["FineWeb2", "1.0143", "1.0205", "1.0192", "1.0216"],
  ["OASST1", "0.7024", "0.7127", "0.7177", "0.7191"],
];
const models = ["Frozen base", "WhatsApp v2", "Synth-only", "Mixed v1"];
function Flow({ steps }: { steps: string[] }) {
  return (
    <svg
      className="flow"
      role="img"
      aria-label={steps.join(" → ")}
      viewBox="0 0 680 80"
    >
      {steps.map((s, i) => (
        <g key={s} transform={`translate(${i * 230} 0)`}>
          <rect
            y="12"
            width="210"
            height="54"
            rx="5"
            fill={i === 1 ? "#990f3d" : "#f1f2f4"}
          />
          <text
            x="105"
            y="44"
            textAnchor="middle"
            fill={i === 1 ? "white" : "#292427"}
          >
            {s}
          </text>
          {i < 2 && (
            <text x="213" y="44">
              →
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}
export default function Architecture() {
  return (
    <main className="report">
      <h1>Architecture &amp; Data</h1>
      <p className="intro">
        A 176.2M-parameter Spanish Transformer trained from scratch to measure
        what pre-training and reply supervision each contribute. Fine-tuning
        Qwen2.5-1.5B remains a separate experiment.
      </p>
      <section>
        <h2>Inside the decoder</h2>
        <Flow
          steps={[
            "Byte-BPE embeddings",
            "24 decoder blocks",
            "Tied output projection",
          ]}
        />
        <div className="cards">
          {[
            [
              "Attention",
              "768 model width · 12 heads · 64 dimensions per head. Flash SDPA with RoPE (θ = 10,000).",
            ],
            [
              "Decoder block",
              "Pre-RMSNorm (ε = 1e-6), causal attention and a 2,048-wide SwiGLU feed-forward layer.",
            ],
            [
              "Vocabulary",
              "8,192 Byte-BPE tokens from byte_bpe_8k_v2.json. Tied embeddings and a 1,024-token context.",
            ],
          ].map(([h, p]) => (
            <article key={h}>
              <h3>{h}</h3>
              <p>{p}</p>
            </article>
          ))}
        </div>
      </section>
      <section>
        <h2>4.0B tokens of Spanish pre-training</h2>
        <p>
          The RunPod configuration budgets 65,536 tokens per update. The
          warmup–stable–decay schedule peaks at 3e-4 and decays to 3e-5.
        </p>
        <table>
          <caption>Configured token allocation</caption>
          <thead>
            <tr>
              {["Stage", "FineWeb2-HQ ES", "Wiki ES", "OASST1/2 ES"].map(
                (x) => (
                  <th key={x}>{x}</th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>Initial · 3.6B</th>
              <td>3.42B</td>
              <td>176M</td>
              <td>4M</td>
            </tr>
            <tr>
              <th>Annealing · 400M</th>
              <td>320M</td>
              <td>68M</td>
              <td>12M</td>
            </tr>
          </tbody>
        </table>
      </section>
      <section>
        <h2>From clean turns to mixed training</h2>
        <p>
          Step 9 v2 removed locale boilerplate and unusable turns, leaving 3,844
          training examples, 587 common dev examples and 2 dev examples
          exclusive to the 1,024-token context.
        </p>
        <p>
          Of 200 planned persona-synth-v1 scenarios, reviewers approved 141,
          revised 52 and rejected 7. The 193 retained scenarios contained 1–4
          incoming and 1–5 outgoing bubbles. Combining 3,844 real examples with
          four copies of the 155 synthetic training examples produced 4,464
          mixed_train_1024 rows.
        </p>
      </section>
      <section>
        <h2>Four-way evaluation</h2>
        <table>
          <caption>Bits per byte at 1,024 tokens · lower is better</caption>
          <thead>
            <tr>
              {["Dataset", ...models].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, ...values]) => (
              <tr key={label}>
                <th>{label}</th>
                {values.map((v, i) => (
                  <td key={i}>{v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <table>
          <caption>Generation on 18 synthetic dev examples</caption>
          <thead>
            <tr>
              {["Metric", ...models].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>EOS stop</th>
              <td>16.7%</td>
              <td>100%</td>
              <td>100%</td>
              <td>100%</td>
            </tr>
            <tr>
              <th>Mean bubbles</th>
              <td>11.83</td>
              <td>2.28</td>
              <td>3.56</td>
              <td>3.44</td>
            </tr>
          </tbody>
        </table>
        <h3>Blinded Astra 6.2 preferences</h3>
        {[0, 2, 6, 10].map((wins, i) => (
          <div className="result" key={i}>
            <span>{models[i]}</span>
            <meter min={0} max={18} value={wins} />
            <span>{wins}/18</span>
          </div>
        ))}
        <p>
          Mixed v1 won 55.6% of comparisons, yet averaged only 0.722/2 for
          sense. Unprompted fact recall remains limited at this capacity. These
          are development-set diagnostics. Synthetic dev evaluation used CPU
          FP32 for the base, CPU BF16 for WhatsApp v2 and MPS BF16 for both
          synthetic-trained pilots.
        </p>
      </section>
      <section>
        <h2>Web deployment</h2>
        <Flow
          steps={["Browser", "Vercel Edge · Next.js", "FastAPI + PyTorch GPU"]}
        />
        <p>
          Vercel delivers the TypeScript App Router interface. The browser sends
          inference requests directly to the configured GPU server.
        </p>
      </section>
    </main>
  );
}
