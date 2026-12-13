"""Create vector and raster architecture figures grounded in the experiment runner."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_paper_figures" / "architecture"
OUT.mkdir(parents=True, exist_ok=True)

CGNN = "#2878B5"
ANT = "#D55E00"
GREEN = "#16866A"
PURPLE = "#7A5195"
INK = "#253247"
MUTED = "#65758B"
PALE_BLUE = "#EAF2F8"
PALE_GREEN = "#E8F4F0"
PALE_ORANGE = "#FFF0E7"
PALE_PURPLE = "#F0EBF5"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, xy, wh, label, *, face=WHITE, edge=INK, size=8, lw=1.1,
        radius=0.12, weight="normal", align="center"):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.03,rounding_size={radius}",
        linewidth=lw, edgecolor=edge, facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + (0.12 if align == "left" else w / 2), y + h / 2, label,
            ha=align, va="center", fontsize=size, color=INK, weight=weight,
            linespacing=1.25)
    return patch


def arrow(ax, start, end, *, color=MUTED, lw=1.35, rad=0.0, mutation=11):
    p = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=mutation,
                        linewidth=lw, color=color,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(p)
    return p


def graph_input(ax, x, y, *, scale=1.0):
    # Schematic neighborhood; labels denote structural roles, not predictions.
    center = (x + 0.39 * scale, y + 0.42 * scale)
    neighbors = [
        (x + 0.08 * scale, y + 0.76 * scale),
        (x + 0.06 * scale, y + 0.14 * scale),
        (x + 0.72 * scale, y + 0.78 * scale),
        (x + 0.76 * scale, y + 0.15 * scale),
    ]
    for nx, ny in neighbors:
        ax.plot([center[0], nx], [center[1], ny], color="#A8B4C2", lw=1.0, zorder=1)
        ax.add_patch(Circle((nx, ny), 0.075 * scale, facecolor=PALE_BLUE,
                            edgecolor=CGNN, lw=1.0, zorder=3))
    ax.add_patch(Circle(center, 0.093 * scale, facecolor=PALE_ORANGE,
                        edgecolor=ANT, lw=1.2, zorder=4))
    ax.text(*center, "i", ha="center", va="center", fontsize=8 * scale,
            color=INK, weight="bold", zorder=5)
    ax.text(x + 0.39 * scale, y - 0.02 * scale, "centre + sampled neighbours",
            ha="center", va="top", color=MUTED, fontsize=6.6 * scale)


def panel(ax, *, trust_enabled, title):
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    model_color = ANT if trust_enabled else CGNN
    ax.text(0.04, 5.03, title, color=model_color, fontsize=11, weight="bold", va="top")

    graph_input(ax, 0.08, 3.57, scale=0.85)
    arrow(ax, (0.88, 3.94), (1.22, 3.94))
    box(ax, (1.27, 3.52), (1.36, 0.86),
        "CSD\nshared projection\nnormal / abnormal", face=PALE_BLUE,
        edge=CGNN, size=7.1)
    arrow(ax, (2.69, 3.94), (3.01, 3.94))
    box(ax, (3.06, 3.52), (1.55, 0.86),
        "Denoising attention\nαᵢⱼ = softmaxⱼ(sᵢⱼ)\nmᵢⱼ = αᵢⱼhⱼ⁰ + (1−αᵢⱼ)hⱼ¹",
        face=PALE_BLUE, edge=CGNN, size=6.5)

    if trust_enabled:
        arrow(ax, (4.66, 3.94), (4.92, 3.94), color=ANT, lw=1.8)
        box(ax, (4.97, 3.46), (1.75, 0.96),
            "Adaptive neighbour trust\nTᵢⱼ = σ(MLP([hᵢ ‖ hⱼ]))\nm′ᵢⱼ = Tᵢⱼ mᵢⱼ",
            face=PALE_ORANGE, edge=ANT, size=6.55, lw=1.6)
        arrow(ax, (6.77, 3.94), (7.02, 3.94), color=ANT, lw=1.8)
        agg_x = 7.07
    else:
        arrow(ax, (4.66, 3.94), (4.97, 3.94))
        agg_x = 5.02

    box(ax, (agg_x, 3.52), (1.45, 0.86),
        "Neighbour aggregation\nW(hᵢ + Σ mᵢⱼ / √dᵢ)",
        face=PALE_GREEN, edge=GREEN, size=6.65)
    arrow(ax, (agg_x + 1.5, 3.94), (agg_x + 1.73, 3.94))
    box(ax, (agg_x + 1.78, 3.52), (1.24, 0.86),
        "Centre-node\nclassifier\nŷᵢ", face=WHITE, edge=model_color, size=7.1)

    ax.text(0.13, 2.86, "Supervised labelled-node path", color=INK,
            fontsize=7.4, weight="bold", va="center")
    box(ax, (0.12, 2.24), (2.14, 0.42), "Labeled seeds: weighted cross-entropy  LCE",
        face="#F7F9FB", edge="#A8B4C2", size=6.75)
    box(ax, (2.48, 2.24), (2.14, 0.42), "CSD contrastive loss  LCSD",
        face="#F7F9FB", edge="#A8B4C2", size=6.75)
    arrow(ax, (4.69, 2.45), (5.08, 2.45), color=model_color)
    box(ax, (5.15, 2.13), (4.2, 0.63),
        "Training objective:  L = LCE + λ LCSD + β LCL",
        face=PALE_PURPLE, edge=PURPLE, size=8, weight="bold")

    ax.text(0.13, 1.72, "Unlabeled-node consistency path", color=INK,
            fontsize=7.4, weight="bold", va="center")
    box(ax, (0.12, 1.08), (2.28, 0.43),
        "Subspace feature perturbation\nwithin normal / abnormal spaces",
        face=PALE_BLUE, edge=CGNN, size=6.65)
    arrow(ax, (2.43, 1.29), (2.83, 1.29))
    branch_label = "Trust-weighted perturbed messages" if trust_enabled else "Perturbed messages"
    box(ax, (2.91, 1.08), (2.18, 0.43), branch_label,
        face=PALE_ORANGE if trust_enabled else PALE_BLUE,
        edge=ANT if trust_enabled else CGNN, size=6.6)
    arrow(ax, (5.12, 1.29), (5.5, 1.29))
    box(ax, (5.58, 1.08), (1.72, 0.43),
        "Normal / abnormal\nperturbed logits", face=WHITE,
        edge=model_color, size=6.45)
    arrow(ax, (7.33, 1.29), (7.69, 1.29))
    box(ax, (7.77, 1.08), (1.58, 0.43),
        "Consistency loss\nLCL", face=PALE_PURPLE, edge=PURPLE, size=6.65)
    note = (
        "Trust is computed from centre/neighbor representations after attention; it scales both the original message and SFP messages before aggregation."
        if trust_enabled else
        "No learned edge trust multiplier is applied."
    )
    ax.text(0.13, 0.61, note, color=MUTED, fontsize=6.55, va="top", wrap=True)


fig, axes = plt.subplots(2, 1, figsize=(15.5, 8.2), constrained_layout=True)
panel(axes[0], trust_enabled=False, title="(a) Original CGNN")
panel(axes[1], trust_enabled=True, title="(b) ANT-CGNN: adds edge-level adaptive trust")
fig.suptitle("Context-aware graph fraud detection: model paths used in the experiment runner",
             fontsize=13, weight="bold", color=INK)
for ext in ("svg", "pdf", "png"):
    fig.savefig(OUT / f"figure_1_cgnn_ant_cgnn.{ext}", dpi=600,
                bbox_inches="tight", facecolor="white")
plt.close(fig)


fig, ax = plt.subplots(figsize=(11.8, 5.6), constrained_layout=True)
ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis("off")
ax.text(0.15, 5.78, "Adaptive neighbour trust on one sampled message-passing step",
        color=INK, fontsize=12, weight="bold", va="top")
center = (1.45, 3.1)
neighbor_specs = [
    ((3.3, 4.75), "A", 0.92),
    ((4.25, 3.75), "B", 0.68),
    ((4.20, 2.35), "C", 0.31),
    ((3.25, 1.35), "D", 0.12),
]
for (nx, ny), node_label, trust_value in neighbor_specs:
    ax.plot([center[0] + 0.2, nx - 0.22], [center[1], ny],
            color="#A8B4C2", lw=1.15, zorder=1)
    ax.add_patch(Circle((nx, ny), 0.25, facecolor=PALE_BLUE,
                        edgecolor=CGNN, lw=1.3, zorder=3))
    ax.text(nx, ny, node_label, ha="center", va="center", color=INK,
            fontsize=9, weight="bold", zorder=4)
    ax.text(nx + 0.37, ny, f"Tᵢⱼ={trust_value:.2f}",
            ha="left", va="center", color=MUTED, fontsize=7.2)
ax.add_patch(Circle(center, 0.34, facecolor=PALE_ORANGE,
                    edgecolor=ANT, lw=1.6, zorder=4))
ax.text(*center, "centre\ni", ha="center", va="center", color=INK,
        fontsize=8, weight="bold", zorder=5)
ax.text(1.45, 2.45, "hᵢ", ha="center", va="top", color=MUTED, fontsize=8)

box(ax, (5.15, 3.66), (1.78, 0.86), "Pair features\n[hᵢ ‖ hⱼ]",
    face=PALE_BLUE, edge=CGNN, size=8)
box(ax, (7.33, 3.66), (1.67, 0.86), "Trust scorer\nMLP → sigmoid",
    face=PALE_ORANGE, edge=ANT, size=8, lw=1.5)
arrow(ax, (6.98, 4.09), (7.27, 4.09), color=ANT, lw=1.6)
box(ax, (9.4, 3.66), (1.82, 0.86), "Scalar trust\nTᵢⱼ ∈ [0, 1]",
    face=PALE_GREEN, edge=GREEN, size=8)
arrow(ax, (9.04, 4.09), (9.34, 4.09), color=ANT, lw=1.6)

box(ax, (5.15, 1.92), (1.78, 0.78), "Attention message\nmᵢⱼ",
    face=PALE_BLUE, edge=CGNN, size=8)
box(ax, (7.33, 1.92), (1.67, 0.78), "Scale message\nm′ᵢⱼ=Tᵢⱼmᵢⱼ",
    face=PALE_ORANGE, edge=ANT, size=7.3, lw=1.5)
arrow(ax, (6.98, 2.31), (7.27, 2.31), color=ANT, lw=1.6)
arrow(ax, (10.31, 3.62), (8.33, 2.76), color=ANT, lw=1.5, rad=0.05)
box(ax, (9.4, 1.92), (1.82, 0.78), "Aggregate\nΣⱼm′ᵢⱼ / √dᵢ",
    face=PALE_GREEN, edge=GREEN, size=7.6)
arrow(ax, (9.04, 2.31), (9.34, 2.31), color=GREEN, lw=1.5)
arrow(ax, (11.28, 2.31), (11.73, 2.31), color=GREEN, lw=1.5)
ax.text(11.76, 2.31, "updated\nhᵢ", ha="left", va="center",
        color=INK, fontsize=8, weight="bold")

ax.text(5.17, 1.20,
        "The code pairs each destination (centre) representation with its source (neighbor) representation.\n"
        "ANT-CGNN applies the same trust weights to the original attention message and the perturbed SFP messages.",
        ha="left", va="top", color=MUTED, fontsize=7.3, linespacing=1.45)
ax.text(0.2, 0.35,
        "Illustrative trust values only; they are not learned outputs or experimental measurements.",
        color=ANT, fontsize=7.4, weight="bold", va="bottom")
for ext in ("svg", "pdf", "png"):
    fig.savefig(OUT / f"figure_2_adaptive_neighbour_trust.{ext}", dpi=600,
                bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Wrote architecture figures to {OUT}")
