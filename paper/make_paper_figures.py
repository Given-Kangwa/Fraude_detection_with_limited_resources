"""Draw original, paper-specific schematics and stage result plots for the draft."""
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, FancyArrow

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE = "#315A78"
TEAL = "#2E8B83"
GOLD = "#D59B35"
CORAL = "#C76858"
INK = "#21303C"
GRAY = "#64727C"
PALE = "#F3F6F7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def card(ax, x, y, w, h, title, body, color=BLUE, face="white", title_size=9):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                       linewidth=1.4, edgecolor=color, facecolor=face)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * .68, title, ha="center", va="center",
            color=color, fontweight="bold", fontsize=title_size)
    ax.text(x + w / 2, y + h * .34, body, ha="center", va="center",
            color=INK, fontsize=8.6, linespacing=1.15)


def arrow(ax, a, b, color=GRAY, rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                linewidth=1.4, color=color,
                                connectionstyle=f"arc3,rad={rad}"))


# Figure 1 uses a three-tier information map, not a reproduction of the source figure.
fig, ax = plt.subplots(figsize=(11.4, 6.3), constrained_layout=True)
ax.set(xlim=(0, 12), ylim=(0, 7)); ax.axis("off")
ax.text(.2, 6.73, "From node context to a fraud score", fontsize=16,
        color=INK, fontweight="bold", va="top")
ax.text(.2, 6.33, "Implementation view of the shared CGNN trunk and the ANT-CGNN trust gate",
        fontsize=10, color=GRAY, va="top")

# Stage I: contextual representation, laid out as stacked semantic channels.
card(ax, .25, 4.52, 2.02, 1.04, "Node + sampled\ncontext", "features  xᵢ, xⱼ\nup to 10 incoming neighbors", BLUE, PALE, 10)
card(ax, 2.85, 4.90, 1.72, .72, "Normal channel", "h⁰", TEAL, "#EFF8F6")
card(ax, 2.85, 4.08, 1.72, .72, "Abnormal channel", "h¹", CORAL, "#FCF2F0")
arrow(ax, (2.31, 5.05), (2.78, 5.25), BLUE)
arrow(ax, (2.31, 5.02), (2.78, 4.44), BLUE)
ax.text(2.78, 5.88, "category semantic decomposition", fontsize=8.5, color=GRAY, ha="center")
ax.plot([2.67, 4.76], [3.91, 3.91], color="#CCD5DA", lw=1)
ax.text(3.70, 3.67, "contrastive semantic constraint  L$_{CSD}$", fontsize=8.5,
        color=GRAY, ha="center")

# Stage II: denoising attention creates the message content.
card(ax, 5.05, 4.48, 1.78, 1.02, "Denoising\nattention", "αᵢⱼ = softmax over\nneighbors of i", GOLD, "#FBF7EA", 10)
arrow(ax, (4.63, 5.26), (4.99, 5.07), TEAL)
arrow(ax, (4.63, 4.43), (4.99, 4.87), CORAL)
ax.text(5.94, 4.22, "mᵢⱼ = αᵢⱼh⁰ⱼ + (1−αᵢⱼ)h¹ⱼ", fontsize=8.2,
        color=INK, ha="center")

# Two aligned lanes show the experimental intervention precisely.
ax.text(7.25, 5.82, "CGNN", fontsize=11, color=BLUE, fontweight="bold")
ax.text(7.25, 3.98, "ANT-CGNN", fontsize=11, color=CORAL, fontweight="bold")
card(ax, 7.15, 4.92, 1.52, .72, "Message", "mᵢⱼ", BLUE, PALE)
card(ax, 7.15, 3.08, 1.52, .72, "Trust-scaled", "Tᵢⱼ mᵢⱼ", CORAL, "#FCF2F0")
arrow(ax, (6.87, 4.98), (7.08, 5.22), BLUE)
arrow(ax, (6.87, 4.95), (7.08, 3.46), CORAL, rad=.08)
card(ax, 5.10, 2.96, 1.72, .96, "Pairwise trust", "σ(MLP([hᵢ ‖ hⱼ]))", CORAL, "#FCF2F0", 9.5)
arrow(ax, (6.84, 3.44), (7.08, 3.44), CORAL)
ax.text(5.95, 2.70, "centre–neighbor pair", fontsize=8, color=GRAY, ha="center")

# Stage III: shared downstream classifier and auxiliary unlabeled objective.
card(ax, 9.10, 4.02, 1.45, 1.06, "Aggregate +\nupdate", "hᵢ + Σⱼmᵢⱼ\n/ √dᵢ", TEAL, "#EFF8F6", 9.5)
arrow(ax, (8.70, 5.27), (9.03, 4.78), BLUE)
arrow(ax, (8.70, 3.43), (9.03, 4.36), CORAL)
card(ax, 10.95, 4.02, .88, 1.06, "Score", "P(yᵢ)\nnormal / fraud", BLUE, PALE, 9)
arrow(ax, (10.58, 4.55), (10.88, 4.55), TEAL)

# Independent training ribbon underneath avoids suggesting that SFP is inference-time.
ax.add_patch(FancyBboxPatch((.32, .72), 11.36, 1.32,
                            boxstyle="round,pad=0.05,rounding_size=0.14",
                            linewidth=1, edgecolor="#C8D1D6", facecolor="#F7F9FA"))
ax.text(.58, 1.72, "TRAINING SIGNALS", fontsize=8.8, color=GRAY, fontweight="bold")
ax.text(.58, 1.20, "Sparse labeled seeds", fontsize=8.8, color=INK, fontweight="bold")
ax.text(2.25, 1.20, "weighted cross-entropy  L$_{CE}$", fontsize=8.8, color=BLUE)
ax.text(5.10, 1.20, "+  CSD contrastive loss  L$_{CSD}$", fontsize=8.8, color=TEAL)
ax.text(8.45, 1.20, "+ consistency  L$_{CL}$", fontsize=8.8, color=CORAL)
ax.text(.58, .89, "SFP perturbations train the two semantic channels; the trust gate scales both original and perturbed messages.",
        fontsize=8, color=GRAY)
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"paper_fig1_model_map.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
plt.close(fig)


# Figure 2 is a message-vector attenuation schematic (no fabricated trust scores).
fig, ax = plt.subplots(figsize=(10.8, 4.3), constrained_layout=True)
ax.set(xlim=(0, 11), ylim=(0, 4.5)); ax.axis("off")
ax.text(.2, 4.28, "What adaptive trust changes", fontsize=16, color=INK,
        fontweight="bold", va="top")
ax.text(.2, 3.88, "The learned gate changes message magnitude before neighborhood aggregation.",
        fontsize=10, color=GRAY, va="top")

# Two symbolic message examples show algebra, not example learned output scores.
rows = [(2.78, "Neighbor A", TEAL, .92), (1.75, "Neighbor B", BLUE, .49), (0.72, "Neighbor C", GOLD, .69)]
for y, label, color, scale in rows:
    ax.text(.35, y + .05, label, ha="left", va="center", color=INK, fontweight="bold", fontsize=9.5)
    ax.text(1.8, y + .05, "mᵢⱼ", ha="center", va="center", color=GRAY, fontsize=9.5)
    ax.add_patch(FancyArrow(2.35, y, 2.0, 0, width=.055, head_width=.22, head_length=.18,
                            color="#BCC6CC", length_includes_head=True))
    ax.text(4.85, y + .05, "× Tᵢⱼ", ha="center", va="center", color=CORAL, fontsize=10)
    ax.add_patch(FancyArrow(5.45, y, 2.0*scale, 0, width=.07, head_width=.25, head_length=.20,
                            color=color, length_includes_head=True))
ax.text(2.35, 3.34, "attention message", color=GRAY, ha="center", fontsize=8.5)
ax.text(6.3, 3.34, "after trust scaling", color=GRAY, ha="center", fontsize=8.5)
ax.add_patch(FancyBboxPatch((8.75, .86), 1.83, 2.1,
                            boxstyle="round,pad=0.04,rounding_size=0.12",
                            facecolor="#EFF8F6", edgecolor=TEAL, linewidth=1.3))
ax.text(9.66, 2.58, "Neighborhood", ha="center", color=TEAL, fontweight="bold", fontsize=9)
ax.text(9.66, 1.95, "Σⱼ Tᵢⱼmᵢⱼ", ha="center", color=INK, fontsize=10)
ax.text(9.66, 1.40, "degree-normalized\nthen projected", ha="center", color=GRAY, fontsize=8.2)
for y, *_ in rows:
    arrow(ax, (7.96, y), (8.63, 1.90), color=GRAY, rad=(1.90-y)*.035)
ax.text(.35, .18,
        "Arrow lengths are conceptual only. No trust-score values were saved in these experiments; this panel does not report measurements.",
        fontsize=8.4, color=CORAL, fontweight="bold")
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"paper_fig2_trust_attenuation.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
plt.close(fig)


# Keep the paper folder self-contained for figure portability.
perf = ROOT / "research_paper_figures" / "performance"
for filename in ["figure_4_error_bars.png", "figure_7_roc_curves.png",
                 "figure_8_precision_recall_curves.png", "figure_9_confusion_matrices.png",
                 "figure_10_training_objective.png"]:
    shutil.copy2(perf / filename, OUT / filename.replace("figure_", "results_"))
print(f"Wrote manuscript figures to {OUT}")
