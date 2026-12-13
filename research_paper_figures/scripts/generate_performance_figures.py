"""Generate publication figures from the saved CGNN/ANT-CGNN experiment outputs."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.metrics import precision_recall_curve, roc_curve


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_paper_figures" / "performance"
OUT.mkdir(parents=True, exist_ok=True)
SOURCE_DIRS = {
    "T-Finance": ROOT / "notebooks" / "results" / "ANT_CGNN_matched_10_runs",
    "YelpChi": ROOT / "YelpChi_CGNN_ANT_CGNN" / "outputs",
    "Elliptic": ROOT / "Elliptic_CGNN_ANT_CGNN" / "outputs",
}
METHODS = ["CGNN", "ANT_CGNN"]
COLORS = {"CGNN": "#2878B5", "ANT_CGNN": "#D55E00"}
MARKERS = {"CGNN": "o", "ANT_CGNN": "s"}
DATASETS = list(SOURCE_DIRS)
METRICS = [
    ("macro_f1", "Macro-F1"),
    ("fraud_recall", "Fraud Recall"),
    ("roc_auc", "ROC-AUC"),
    ("pr_auc", "PR-AUC"),
    ("balanced_accuracy", "Balanced Accuracy"),
    ("fraud_precision", "Fraud Precision"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#65758B",
    "axes.linewidth": 0.8,
    "xtick.color": "#253247",
    "ytick.color": "#253247",
    "text.color": "#253247",
    "axes.labelcolor": "#253247",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def read_summary(path):
    return pd.read_csv(path / "summary_mean_std.csv", header=[0, 1], index_col=0)


SUMMARIES = {name: read_summary(folder) for name, folder in SOURCE_DIRS.items()}
RUNS = {name: pd.read_csv(folder / "all_test_metrics.csv") for name, folder in SOURCE_DIRS.items()}


def save(fig, name, *, vector=False):
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    if vector:
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
        fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def metric_stat(dataset, method, metric, stat):
    value = SUMMARIES[dataset].loc[method, metric][stat]
    return float(value)


# Figure 3: separate, full-scale grouped bar charts for the verified means.
for metric, label in METRICS:
    fig, ax = plt.subplots(figsize=(6.8, 4.25), constrained_layout=True)
    x = np.arange(len(DATASETS))
    width = 0.34
    for i, method in enumerate(METHODS):
        means = [metric_stat(d, method, metric, "mean") for d in DATASETS]
        bars = ax.bar(x + (i - 0.5) * width, means, width=width,
                      color=COLORS[method], label=method.replace("_", "-"),
                      edgecolor="white", linewidth=0.6)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_ylabel(label)
    ax.set_xticks(x, DATASETS)
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color="#D7DEE7", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    ax.set_title(f"CGNN and ANT-CGNN across datasets: {label}", loc="left", weight="bold")
    save(fig, f"figure_3_{metric}")


# Figure 4: mean ± sample standard deviation, with all whiskers visible.
fig, axes = plt.subplots(3, 2, figsize=(10.5, 10.0), constrained_layout=True)
x = np.arange(len(DATASETS))
offset = 0.10
for ax, (metric, label) in zip(axes.flat, METRICS):
    for i, method in enumerate(METHODS):
        means = np.array([metric_stat(d, method, metric, "mean") for d in DATASETS])
        stds = np.array([metric_stat(d, method, metric, "std") for d in DATASETS])
        xpos = x + (i - 0.5) * 2 * offset
        ax.errorbar(xpos, means, yerr=stds, fmt=MARKERS[method], color=COLORS[method],
                    markersize=5, capsize=3, linewidth=1.35,
                    label=method.replace("_", "-"), zorder=3)
    ax.set_title(label, loc="left", weight="bold")
    ax.set_xticks(x, DATASETS)
    ax.set_ylim(-0.10, 1.03)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color="#D7DEE7", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.set_ylabel("Mean ± SD")
axes[0, 0].legend(frameon=False, ncols=2, loc="upper right")
fig.suptitle("Across-run variability (mean ± standard deviation; 10 runs)",
             fontsize=12, weight="bold")
save(fig, "figure_4_error_bars")


# Figure 5: ANT-CGNN mean minus CGNN mean, calculated from source summaries.
labels = [label for _, label in METRICS]
diff = np.array([
    [metric_stat(dataset, "ANT_CGNN", metric, "mean") -
     metric_stat(dataset, "CGNN", metric, "mean") for metric, _ in METRICS]
    for dataset in DATASETS
])
max_abs = max(float(np.abs(diff).max()), 0.01)
fig, ax = plt.subplots(figsize=(11.4, 3.35), constrained_layout=True)
im = ax.imshow(diff, cmap="RdBu_r",
               norm=TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs),
               aspect="auto")
for i in range(diff.shape[0]):
    for j in range(diff.shape[1]):
        ax.text(j, i, f"{diff[i, j]:+.3f}", ha="center", va="center",
                fontsize=8, color="#253247", weight="normal")
ax.set_xticks(np.arange(len(labels)), labels, rotation=18, ha="right")
ax.set_yticks(np.arange(len(DATASETS)), DATASETS)
ax.set_title("Mean performance difference: ANT-CGNN − CGNN", loc="left", weight="bold")
cb = fig.colorbar(im, ax=ax, shrink=0.86, pad=0.025)
cb.set_label("Difference in metric mean")
save(fig, "figure_5_performance_heatmap")


# Figure 6: a larger mean by metric; descriptive only, not significance tests.
wins = {method: [] for method in METHODS}
for dataset in DATASETS:
    method_wins = {method: 0 for method in METHODS}
    for metric, _ in METRICS:
        values = {method: metric_stat(dataset, method, metric, "mean") for method in METHODS}
        if values["CGNN"] > values["ANT_CGNN"]:
            method_wins["CGNN"] += 1
        elif values["ANT_CGNN"] > values["CGNN"]:
            method_wins["ANT_CGNN"] += 1
    for method in METHODS:
        wins[method].append(method_wins[method])
fig, ax = plt.subplots(figsize=(7.1, 4.35), constrained_layout=True)
x = np.arange(len(DATASETS))
width = 0.35
for i, method in enumerate(METHODS):
    vals = wins[method]
    bars = ax.bar(x + (i - 0.5) * width, vals, width, color=COLORS[method],
                  label=method.replace("_", "-"), edgecolor="white", linewidth=0.6)
    ax.bar_label(bars, fmt="%d", padding=2, fontsize=8)
ax.set_xticks(x, DATASETS)
ax.set_ylim(0, 6.8)
ax.set_yticks(range(0, 7))
ax.set_ylabel("Metrics with higher mean (of 6)")
ax.set_title("Mean-score wins by dataset", loc="left", weight="bold")
ax.text(0.01, -0.22, "Descriptive comparison of metric means; not a significance test.",
        transform=ax.transAxes, fontsize=8, color="#65758B")
ax.grid(axis="y", color="#D7DEE7", linewidth=0.65)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncols=2, loc="upper right")
save(fig, "figure_6_metric_wins")


# Optional figures 7–9: use saved per-seed predictions and validation-selected thresholds.
GRID = np.linspace(0, 1, 201)
curve_data = {}
for dataset, folder in SOURCE_DIRS.items():
    curve_data[dataset] = {}
    for method in METHODS:
        run_rows = RUNS[dataset].query("method == @method").sort_values("seed")
        roc_tprs, pr_precs, prevalences = [], [], []
        confusion = np.zeros((2, 2), dtype=np.int64)
        for _, row in run_rows.iterrows():
            seed = int(row.seed)
            pred_path = folder / f"{method}_seed_{seed}_predictions.npz"
            with np.load(pred_path) as pred_file:
                prob = np.asarray(pred_file["test_prob"], dtype=float)
                truth = np.asarray(pred_file["test_y"], dtype=int)
            fpr, tpr, _ = roc_curve(truth, prob)
            roc_tprs.append(np.interp(GRID, fpr, tpr))
            precision, recall, _ = precision_recall_curve(truth, prob)
            order = np.argsort(recall)
            pr_precs.append(np.interp(GRID, recall[order], precision[order]))
            prevalences.append(float(truth.mean()))
            yhat = (prob >= float(row.threshold)).astype(int)
            confusion[0, 0] += int(((truth == 0) & (yhat == 0)).sum())
            confusion[0, 1] += int(((truth == 0) & (yhat == 1)).sum())
            confusion[1, 0] += int(((truth == 1) & (yhat == 0)).sum())
            confusion[1, 1] += int(((truth == 1) & (yhat == 1)).sum())
        curve_data[dataset][method] = {
            "roc_mean": np.mean(roc_tprs, axis=0),
            "roc_std": np.std(roc_tprs, axis=0, ddof=1),
            "pr_mean": np.mean(pr_precs, axis=0),
            "pr_std": np.std(pr_precs, axis=0, ddof=1),
            "prevalence": float(np.mean(prevalences)),
            "confusion": confusion,
        }


fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.15), constrained_layout=True)
for ax, dataset in zip(axes, DATASETS):
    for method in METHODS:
        values = curve_data[dataset][method]
        mean, std = values["roc_mean"], values["roc_std"]
        ax.plot(GRID, mean, color=COLORS[method], lw=1.8,
                label=method.replace("_", "-"))
        ax.fill_between(GRID, np.maximum(0, mean - std), np.minimum(1, mean + std),
                        color=COLORS[method], alpha=0.14, linewidth=0)
    ax.plot([0, 1], [0, 1], color="#8592A3", linestyle="--", lw=0.9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(dataset, loc="left", weight="bold")
    ax.grid(color="#E1E6ED", linewidth=0.55)
axes[0].legend(frameon=False, loc="lower right")
fig.suptitle("ROC curves on held-out test splits (mean ± SD across 10 seeds)",
             fontsize=11.5, weight="bold")
save(fig, "figure_7_roc_curves")


fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.15), constrained_layout=True)
for ax, dataset in zip(axes, DATASETS):
    prevalence = curve_data[dataset]["CGNN"]["prevalence"]
    for method in METHODS:
        values = curve_data[dataset][method]
        mean, std = values["pr_mean"], values["pr_std"]
        ax.plot(GRID, mean, color=COLORS[method], lw=1.8,
                label=method.replace("_", "-"))
        ax.fill_between(GRID, np.maximum(0, mean - std), np.minimum(1, mean + std),
                        color=COLORS[method], alpha=0.14, linewidth=0)
    ax.axhline(prevalence, color="#8592A3", linestyle="--", lw=0.9,
               label="Positive prevalence")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{dataset} (prevalence={prevalence:.3f})", loc="left", weight="bold")
    ax.grid(color="#E1E6ED", linewidth=0.55)
axes[0].legend(frameon=False, loc="upper right")
fig.suptitle("Precision–recall curves on held-out test splits (mean ± SD across 10 seeds)",
             fontsize=11.5, weight="bold")
save(fig, "figure_8_precision_recall_curves")


fig, axes = plt.subplots(3, 2, figsize=(8.0, 10.0), constrained_layout=True)
for row_idx, dataset in enumerate(DATASETS):
    for col_idx, method in enumerate(METHODS):
        ax = axes[row_idx, col_idx]
        counts = curve_data[dataset][method]["confusion"]
        row_sums = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(counts, row_sums, out=np.zeros_like(counts, dtype=float),
                               where=row_sums != 0)
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{normalized[i,j]:.1%}\n(n={counts[i,j]:,})",
                        ha="center", va="center", fontsize=8,
                        color="white" if normalized[i, j] > 0.54 else "#253247")
        ax.set_xticks([0, 1], ["Normal", "Fraud"])
        ax.set_yticks([0, 1], ["Normal", "Fraud"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_title(f"{dataset} · {method.replace('_', '-')}", loc="left", weight="bold")
fig.suptitle("Row-normalized test confusion matrices pooled across 10 runs\n"
             "Cell counts repeat test nodes across seeds; they are not unique-node totals",
             fontsize=11, weight="bold")
save(fig, "figure_9_confusion_matrices")


# Optional Figure 10: training objectives were logged; no validation losses were saved.
fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), constrained_layout=True)
for ax, dataset in zip(axes, DATASETS):
    history = pd.read_csv(SOURCE_DIRS[dataset] / "loss_history.csv")
    for method in METHODS:
        subset = history.loc[history.method == method]
        grouped = subset.groupby("epoch").total
        epochs = grouped.mean().index.to_numpy()
        means = grouped.mean().to_numpy()
        stds = grouped.std(ddof=1).fillna(0).to_numpy()
        ax.plot(epochs, means, marker=MARKERS[method], color=COLORS[method],
                lw=1.8, markersize=4.5, label=method.replace("_", "-"))
        ax.fill_between(epochs, means - stds, means + stds,
                        color=COLORS[method], alpha=0.14, linewidth=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training objective")
    ax.set_title(dataset, loc="left", weight="bold")
    ax.set_xticks(range(1, 6))
    ax.grid(color="#E1E6ED", linewidth=0.55)
axes[0].legend(frameon=False, loc="best")
fig.suptitle("Training objective by epoch (mean ± SD across seeds; no validation loss logged)",
             fontsize=11.2, weight="bold")
save(fig, "figure_10_training_objective")


# Machine-readable means, standard deviations, and differences used in the figures.
table_rows = []
for dataset in DATASETS:
    for metric, metric_label in METRICS:
        row = {"dataset": dataset, "metric": metric_label}
        for method in METHODS:
            row[f"{method.lower()}_mean"] = metric_stat(dataset, method, metric, "mean")
            row[f"{method.lower()}_std"] = metric_stat(dataset, method, metric, "std")
        row["ant_minus_cgnn"] = row["ant_cgnn_mean"] - row["cgnn_mean"]
        table_rows.append(row)
pd.DataFrame(table_rows).to_csv(OUT / "figure_data_summary.csv", index=False)

print(f"Wrote performance figures and source-derived figure data to {OUT}")
