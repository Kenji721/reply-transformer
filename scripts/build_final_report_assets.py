"""Create three report-ready Spanish figures matching the web UI olive-and-white palette."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures"

# Exact web UI color tokens (globals.css & TransformerDiagram.tsx)
BLACK = "#111111"
OLIVE = "#4A5D16"
OLIVE_DEEP = "#384710"
OLIVE_MOSS = "#667D24"
OLIVE_INK = "#27340A"
OLIVE_WASH = "#EEF2E2"
OLIVE_BORDER = "#CFDAB4"
BG_CANVAS = "#F9F7F2"
BG_RECESSED = "#F2EEE6"
INK = "#21201B"
INK_MUTED = "#646055"
BORDER = "#E5DFD3"
BORDER_STRONG = "#D3CBB9"
AMBER_BG = "#FBF4E4"
AMBER_INK = "#8A5D12"
AMBER_BORDER = "#E8D5A8"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "font.size": 10.0,
        "figure.facecolor": "white",
    }
)


def make_canvas(size, title, subtitle):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.add_artist(
        plt.Line2D([0.035, 0.965], [0.976, 0.976], transform=fig.transFigure, color=OLIVE, lw=3.5)
    )
    fig.text(0.035, 0.955, title, fontsize=14.2, fontweight="bold", va="top", color=BLACK)
    fig.text(0.035, 0.916, subtitle, fontsize=9.6, va="top", color=INK_MUTED)
    return fig


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    label,
    fill=OLIVE_WASH,
    fs=9.2,
    edge=OLIVE_BORDER,
    lw=1.1,
    ls="-",
    tc=INK,
    bold=False,
):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor=fill,
            edgecolor=edge,
            lw=lw,
            linestyle=ls,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=fs,
        linespacing=1.30,
        color=tc,
        fontweight="bold" if bold else "normal",
    )


def draw_arrow(ax, start, end, color=OLIVE, lw=1.4):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw})


def save_fig(fig, filename):
    path = OUT / filename
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    with Image.open(path) as im:
        print(f"{path}: {im.size[0]} x {im.size[1]} px, dpi={im.info.get('dpi')}")


def build_figure_1():
    fig = make_canvas(
        (9.0, 5.9),
        "Arquitectura del Transformer causal de 176.2 millones de parámetros",
        "Inicialización aleatoria desde cero · Contexto de 1,024 tokens · Vocabulario Byte-BPE de 8,192 símbolos",
    )
    ax = fig.add_axes([0.03, 0.120, 0.94, 0.750])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    left_blocks = [
        "Conversación de entrada\n(turnos e intención opcional)",
        "Tokenización Byte-BPE sin pérdidas\n(8,192 símbolos)",
        "Representaciones vectoriales compartidas\n(dim. 768 · 6,291,456 parámetros)",
        "Pila de 24 bloques decodificadores residuales\n(169,906,176 parámetros)",
        "Normalización RMS final\n(768 parámetros)",
        "Proyección compartida y distribución Softmax",
        "Respuesta generada en español\n(una o varias burbujas)",
    ]
    left_x, left_w = 0.01, 0.43
    box_h = 0.100
    for idx, text in enumerate(left_blocks):
        y = 0.875 - idx * 0.138
        is_stack = idx == 3
        draw_box(
            ax,
            left_x,
            y,
            left_w,
            box_h,
            text,
            fill=OLIVE if is_stack else OLIVE_WASH,
            edge=OLIVE_DEEP if is_stack else OLIVE_BORDER,
            lw=1.4 if is_stack else 1.1,
            fs=9.0,
            tc="white" if is_stack else OLIVE_INK,
            bold=is_stack,
        )
        if idx < len(left_blocks) - 1:
            draw_arrow(ax, (left_x + left_w / 2, y - 0.005), (left_x + left_w / 2, y - 0.031), color=OLIVE)

    # Zoomed decoder block container
    cont_x, cont_w = 0.49, 0.498
    ax.add_patch(
        FancyBboxPatch(
            (cont_x, 0.032),
            cont_w,
            0.942,
            boxstyle="round,pad=0.008,rounding_size=0.016",
            facecolor=BG_CANVAS,
            edgecolor=OLIVE,
            lw=1.2,
            linestyle="--",
        )
    )
    ax.text(
        cont_x + cont_w / 2,
        0.955,
        "Detalle de un bloque decodificador (×24)",
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color=BLACK,
    )
    ax.text(
        cont_x + cont_w / 2,
        0.908,
        "7,079,424 parámetros por bloque",
        ha="center",
        va="top",
        fontsize=9.2,
        color=INK_MUTED,
    )

    # Zoom connector arrow from stack to top header of detail container
    ax.annotate(
        "",
        xy=(cont_x - 0.004, 0.895),
        xytext=(left_x + left_w + 0.008, 0.515),
        arrowprops={"arrowstyle": "-|>", "color": AMBER_INK, "lw": 1.6, "connectionstyle": "arc3,rad=-0.16"},
    )

    # Inner block chain
    bx, bw = 0.515, 0.345
    cx = bx + bw / 2
    detail_nodes = [
        ("Normalización RMS previa (ε = 10⁻⁶)", 0.745, 0.075, OLIVE_WASH, OLIVE_BORDER, OLIVE_INK),
        (
            "Atención causal multicabeza\n12 cabezas × 64 dim. · RoPE θ = 10,000\n2,359,296 parámetros por bloque",
            0.560,
            0.135,
            OLIVE_WASH,
            OLIVE_BORDER,
            OLIVE_INK,
        ),
        ("Suma residual (+)", 0.440, 0.070, AMBER_BG, AMBER_BORDER, AMBER_INK),
        ("Normalización RMS previa", 0.320, 0.075, OLIVE_WASH, OLIVE_BORDER, OLIVE_INK),
        ("Red SwiGLU (768 → 2,048 → 768)\n4,718,592 parámetros por bloque", 0.165, 0.105, OLIVE_WASH, OLIVE_BORDER, OLIVE_INK),
        ("Suma residual (+)", 0.055, 0.070, AMBER_BG, AMBER_BORDER, AMBER_INK),
    ]
    draw_arrow(ax, (cx, 0.865), (cx, 0.826), color=OLIVE, lw=1.3)

    for idx, (label, y, h, fill, edge, tc) in enumerate(detail_nodes):
        draw_box(ax, bx, y, bw, h, label, fill=fill, fs=8.7, edge=edge, tc=tc, bold=(fill == AMBER_BG))
        if idx < len(detail_nodes) - 1:
            next_top = detail_nodes[idx + 1][1] + detail_nodes[idx + 1][2]
            draw_arrow(ax, (cx, y - 0.005), (cx, next_top + 0.005), color=OLIVE, lw=1.3)

    # Residual skip tracks in UI amber ink
    skip_x = 0.895
    ax.plot([cx, skip_x, skip_x], [0.848, 0.848, 0.475], color=AMBER_INK, lw=1.4)
    draw_arrow(ax, (skip_x, 0.475), (bx + bw + 0.005, 0.475), color=AMBER_INK, lw=1.4)
    ax.text(0.942, 0.66, "Atajo\nresidual", fontsize=8.3, color=AMBER_INK, ha="center", va="center", fontweight="bold")

    ax.plot([cx, skip_x, skip_x], [0.418, 0.418, 0.090], color=AMBER_INK, lw=1.4)
    draw_arrow(ax, (skip_x, 0.090), (bx + bw + 0.005, 0.090), color=AMBER_INK, lw=1.4)
    ax.text(0.942, 0.255, "Atajo\nresidual", fontsize=8.3, color=AMBER_INK, ha="center", va="center", fontweight="bold")

    fig.text(
        0.5,
        0.046,
        "Total exacto: 176,198,400 parámetros entrenables\n"
        "6,291,456 representaciones vectoriales + 24 × 7,079,424 bloques + 768 normalización final",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=OLIVE_INK,
        bbox={"facecolor": OLIVE_WASH, "edgecolor": OLIVE, "lw": 1.1, "pad": 6},
    )
    save_fig(fig, "report_fig1_arquitectura_es.png")


def build_figure_2():
    fig = make_canvas(
        (9.6, 5.2),
        "Progresión en cuatro etapas del modelo desde cero (176.2M)",
        "Separación estricta entre entrenamiento público en nube y entrenamiento posterior local",
    )
    ax = fig.add_axes([0.025, 0.055, 0.95, 0.805])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    cards = [
        (
            "ETAPA 1",
            "Preentrenamiento\npúblico",
            "4.0B tokens",
            "FineWeb2-HQ, Wikipedia ES,\nOASST1 y OASST2\n61,036 actualizaciones\n1 × NVIDIA L40S (17.52 h)",
            "Web BPB: 1.0143\nChatSubs BPB: 1.4330",
            False,
        ),
        (
            "ETAPA 2",
            "Entrenamiento intermedio\nconversacional",
            "+4.4B tokens",
            "ChatSubs ES, MADLAD es-419,\nWildChat LatAm y repaso\n67,139 actualizaciones\n1 × NVIDIA H100",
            "ChatSubs: 1.4330 → 1.1378\nWeb BPB: 1.0039",
            False,
        ),
        (
            "ETAPA 3",
            "Ajuste supervisado\nlocal (SFT)",
            "256 act.",
            "Base: 3,518 WhatsApp +\n396 persona (depurado ×2)\nMezcla final: 4,096 ej.\n53,962 tokens de respuesta",
            "Val. WhatsApp: 1.6038\nPrueba sellada: 0.9828",
            False,
        ),
        (
            "ETAPA 4",
            "Optimización por\npreferencias (DPO)",
            "Paso 64",
            "DPO + anclaje de verosimilitud\n1,445 pares totales\n83.11% precisión validación",
            "Fallos graves en WA-40:\n0/40 (0.0%)\nPrueba sellada: 1.0748\n8 muestras: 68.0% (17/25)",
            True,
        ),
    ]

    for idx, (stage, title, big, body, metric, highlight) in enumerate(cards):
        x = 0.008 + idx * 0.251
        w = 0.233
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.215),
                w,
                0.755,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                facecolor=OLIVE_WASH if highlight else BG_CANVAS,
                edgecolor=OLIVE_DEEP if highlight else OLIVE_BORDER,
                lw=1.6 if highlight else 1.2,
            )
        )
        ax.text(x + 0.010, 0.950, stage, color=OLIVE, fontweight="bold", fontsize=9.1, va="top")
        ax.text(x + 0.010, 0.892, title, color=INK, fontweight="bold", fontsize=9.4, va="top", linespacing=1.15)
        ax.text(x + 0.010, 0.755, big, color=OLIVE_DEEP if highlight else OLIVE, fontweight="bold", fontsize=12.2, va="top")
        ax.text(x + 0.010, 0.655, body, color=INK, fontsize=8.2, va="top", linespacing=1.28)
        ax.text(
            x + 0.010,
            0.422,
            metric,
            color=AMBER_INK if highlight else OLIVE,
            fontweight="bold",
            fontsize=8.1,
            va="top",
            linespacing=1.24,
        )
        if idx < 3:
            draw_arrow(ax, (x + w + 0.003, 0.60), (x + 0.251 - 0.003, 0.60), color=OLIVE, lw=1.4)

    draw_box(
        ax,
        0.008,
        0.030,
        0.484,
        0.140,
        "Entrenamiento en nube · 100% datos públicos en español\n8.4B tokens acumulados (sin acceso a datos personales)",
        fill=BG_RECESSED,
        fs=9.0,
        edge=BORDER_STRONG,
        tc=INK,
        bold=True,
    )
    draw_box(
        ax,
        0.510,
        0.030,
        0.483,
        0.140,
        "Entrenamiento posterior local en equipo propio\nSin envío de conversaciones privadas a la nube",
        fill=OLIVE_WASH,
        fs=9.0,
        edge=OLIVE,
        tc=OLIVE_INK,
        bold=True,
    )
    save_fig(fig, "report_fig2_pipeline_entrenamiento_es.png")


def build_figure_3():
    fig = make_canvas(
        (9.0, 8.8),
        "Resultados experimentales y comparación entre referencias desde cero",
        "Menor BPB indica mejor predicción probabilística; mayor porcentaje indica mayor calidad generativa",
    )

    def style_ax(ax):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(BORDER)
        ax.grid(axis="y", color=BORDER, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9.2)

    def grouped_bars(ax, x_labels, series, colors, edges, ylim):
        width = 0.78 / len(series)
        for j, (name, vals) in enumerate(series):
            positions = [i + (j - (len(series) - 1) / 2) * width for i in range(len(x_labels))]
            bars = ax.bar(positions, vals, width * 0.90, label=name, color=colors[j], edgecolor=edges[j], linewidth=0.7)
            ax.bar_label(bars, labels=[f"{v:.4f}" for v in vals], padding=3, fontsize=8.3, color=INK)
        ax.set_xticks(range(len(x_labels)), x_labels)
        ax.set_ylim(0, ylim)
        ax.set_ylabel("BPB", fontsize=9.6)
        style_ax(ax)
        ax.legend(loc="upper right", frameon=False, ncol=len(series), fontsize=9.1)

    ax_a = fig.add_axes([0.085, 0.660, 0.880, 0.185])
    ax_a.set_title(
        "A · Escalamiento en validación pública",
        loc="left",
        color=BLACK,
        fontweight="bold",
        fontsize=10.8,
        pad=10,
    )
    grouped_bars(
        ax_a,
        ["20.99M\n100M tok.", "31.64M\n100M tok.", "54.76M\n100M tok.", "20.99M\n450M tok.", "176.2M\n8.4B tok."],
        [
            ("Web ES", [1.4295, 1.4138, 1.3809, 1.2879, 1.0039]),
            ("OASST1", [1.1893, 1.1696, 1.1296, 1.0206, 0.7099]),
        ],
        [OLIVE, OLIVE_BORDER],
        [OLIVE_DEEP, OLIVE_MOSS],
        1.95,
    )
    fig.text(
        0.085,
        0.605,
        "Modelos base: contexto de 256 tokens; modelo de 176.2M: contexto de 1,024 tokens.",
        fontsize=9.1,
        color=INK_MUTED,
    )

    ax_b = fig.add_axes([0.085, 0.365, 0.880, 0.190])
    ax_b.set_title(
        "B · Evolución del modelo de 176.2M",
        loc="left",
        color=BLACK,
        fontweight="bold",
        fontsize=10.8,
        pad=10,
    )
    grouped_bars(
        ax_b,
        ["Preentrenamiento\n4.0B", "Intermedio\n+4.4B", "Supervisado\nSFT", "Preferencias\nDPO final"],
        [
            ("Validación de WhatsApp (507)", [2.1334, 2.1398, 1.6038, 1.6909]),
            ("Validación sintética (37)", [1.3862, 1.3703, 0.9508, 1.0653]),
            ("Prueba sellada (35)", [1.4080, 1.3806, 0.9828, 1.0748]),
        ],
        [OLIVE, OLIVE_BORDER, INK_MUTED],
        [OLIVE_DEEP, OLIVE_MOSS, INK_MUTED],
        3.15,
    )

    ax_c = fig.add_axes([0.320, 0.105, 0.645, 0.178])
    ax_c.set_title(
        "C · Calidad generativa y brecha de muestreo",
        loc="left",
        color=BLACK,
        fontweight="bold",
        fontsize=10.8,
        pad=10,
    )
    c_labels = [
        "WA-40 sin fallos graves · SFT",
        "WA-40 sin fallos graves · DPO",
        "Aceptación en 1 muestra · DPO",
        "Aceptación en 8 muestras · DPO",
    ]
    c_vals = [97.5, 100.0, 27.5, 68.0]
    c_colors = [OLIVE_BORDER, AMBER_INK, OLIVE_MOSS, OLIVE]
    c_edges = [OLIVE_MOSS, AMBER_INK, OLIVE_DEEP, OLIVE_DEEP]
    ax_c.barh(range(4), c_vals, color=c_colors, edgecolor=c_edges, linewidth=0.7, height=0.58)
    ax_c.set_yticks(range(4), c_labels, fontsize=9.2)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 166)
    ax_c.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax_c.tick_params(axis="x", labelsize=9.1, length=0)
    ax_c.tick_params(axis="y", length=0)
    ax_c.spines[["top", "right", "left"]].set_visible(False)
    ax_c.spines["bottom"].set_color(BORDER)
    ax_c.grid(axis="x", color=BORDER, lw=0.8)
    ax_c.set_axisbelow(True)

    ax_c.errorbar(27.5, 2, xerr=[[12.5], [13.5]], color=INK, capsize=4, fmt="none", lw=1.3)
    annots = [
        (99.5, 0, "97.5% (39/40 · 1/40 fallo)", INK, "normal"),
        (102.0, 1, "100.0% (40/40 · 0/40 fallos)", AMBER_INK, "bold"),
        (43.5, 2, "27.5% (55/200)", INK, "normal"),
        (70.0, 3, "68.0% (17/25 casos)", OLIVE_INK, "bold"),
    ]
    for xpos, ypos, txt, col, fw in annots:
        ax_c.text(xpos, ypos, txt, va="center", ha="left", fontsize=9.0, color=col, fontweight=fw)

    fig.text(
        0.035,
        0.048,
        "25 × 8 = 200 muestras · IC 95% de aceptación en 1 muestra: 15.0%–41.0%.",
        fontsize=9.1,
        color=INK_MUTED,
    )
    fig.text(
        0.035,
        0.024,
        "Nota: el sitio web entrega una sola muestra por consulta (27.5% observado en esta evaluación), no selección automática entre 8.",
        fontsize=9.1,
        color=INK_MUTED,
    )
    save_fig(fig, "report_fig3_resultados_es.png")


if __name__ == "__main__":
    build_figure_1()
    build_figure_2()
    build_figure_3()
