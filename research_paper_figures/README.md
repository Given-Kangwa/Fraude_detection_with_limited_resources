# Publication figure collection

Figures compare CGNN and ANT-CGNN using the saved 10-run experiments for T-Finance, YelpChi, and Elliptic. Use PNG for quick review and the SVG/PDF exports for the architecture diagrams. Performance figures are 600-dpi PNGs.

## Figure index

| Figure | File(s) | Contents and source |
|---|---|---|
| 1 | `architecture/figure_1_cgnn_ant_cgnn.{png,svg,pdf}` | CGNN and ANT-CGNN model paths, based on the actual runner implementation. |
| 2 | `architecture/figure_2_adaptive_neighbour_trust.{png,svg,pdf}` | How learned neighbour trust scales a message. The shown trust values are illustrative only; they are not model outputs. |
| 3 | `performance/figure_3_*.png` (six files) | One grouped mean-score chart for each metric: macro-F1, fraud recall, ROC-AUC, PR-AUC, balanced accuracy, and fraud precision. Means are from `summary_mean_std.csv`. |
| 4 | `performance/figure_4_error_bars.png` | All six metrics, mean ± sample standard deviation across 10 runs. |
| 5 | `performance/figure_5_performance_heatmap.png` | ANT-CGNN mean minus CGNN mean for each dataset and metric. |
| 6 | `performance/figure_6_metric_wins.png` | Number of the six metric means that are higher for each method. Descriptive only, not a significance test. |
| 7 | `performance/figure_7_roc_curves.png` | Mean ROC curve and across-run standard-deviation band, reconstructed from saved test probabilities. |
| 8 | `performance/figure_8_precision_recall_curves.png` | Mean precision–recall curve and standard-deviation band from saved probabilities; positive prevalence is shown for context. |
| 9 | `performance/figure_9_confusion_matrices.png` | Row-normalized confusion matrices at each run's saved validation-selected threshold. Counts pool test predictions across seeds, so test nodes repeat. |
| 10 | `performance/figure_10_training_objective.png` | Logged training objective mean ± SD by epoch. Validation losses were not saved. |

The machine-readable values underlying Figures 3–6 are in `performance/figure_data_summary.csv`. It records each method's mean, standard deviation, and ANT-CGNN-minus-CGNN difference.

## Data and interpretation

Source outputs are read directly from:

- `../notebooks/results/ANT_CGNN_matched_10_runs/` (T-Finance)
- `../YelpChi_CGNN_ANT_CGNN/outputs/`
- `../Elliptic_CGNN_ANT_CGNN/outputs/`

Each is expected to contain `summary_mean_std.csv`, `all_test_metrics.csv`, `loss_history.csv`, and per-seed `*_predictions.npz` files. Figure 7–9 curves use the per-run prediction files; confusion matrix cells aggregate repeated test-node predictions. Figures do not imply statistical significance beyond the separate paired-test outputs in each experiment.

Metric labels use “fraud” consistently for readability. Elliptic's positive class is illicit transactions; its experiment runner maps illicit to 1 and licit to 0. Dataset splits and class balance differ, so compare methods within each dataset and interpret cross-dataset score levels with care.

## Regenerate

From the repository root, using the project's Python environment:

```powershell
C:\YelpChiEnv\Scripts\python.exe research_paper_figures\scripts\generate_architecture.py
C:\YelpChiEnv\Scripts\python.exe research_paper_figures\scripts\generate_performance_figures.py
```

The first script writes Figures 1–2 in PNG, SVG, and PDF. The second rebuilds Figures 3–10 and the CSV summary from the experiment outputs. Python dependencies are listed in `../YelpChi_CGNN_ANT_CGNN/requirements.txt`; the active environment used for this collection is `C:\YelpChiEnv`.
