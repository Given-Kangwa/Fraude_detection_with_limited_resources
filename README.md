# Fraud detection experiments

This repository compares CGNN and ANT-CGNN on T-Finance, YelpChi, and Elliptic. Each experiment folder contains the dataset-specific runner and its outputs; the shared notebooks remain available for the original exploratory work.

## Repository map

| Path | Contents |
|---|---|
| `notebooks/results/ANT_CGNN_matched_10_runs/` | Matched CGNN/ANT-CGNN results for T-Finance. The existing notebook workflow and its paths are preserved. |
| `YelpChi_CGNN_ANT_CGNN/` | YelpChi experiment runner, requirements, dataset copy, and `outputs/`. |
| `Elliptic_CGNN_ANT_CGNN/` | Elliptic preparation/experiment runners, raw data location, and `outputs/`. |
| `research_paper_figures/` | Exported paper figures, source data summaries, generator scripts, and figure documentation. |
| `notebooks/` | Original model and preprocessing notebooks, plus the established T-Finance output location. |
| `scripts/` | Compatibility entry points for dataset experiment runners; canonical implementations live with each dataset. |
| `data/` | Shared/legacy data and preprocessing assets. Dataset-specific data stays with its experiment folder. |

## Run experiments

The matched runs use the existing Python environment at `C:\YelpChiEnv`. From the repository root:

```powershell
C:\YelpChiEnv\Scripts\python.exe YelpChi_CGNN_ANT_CGNN\run_experiment.py
C:\YelpChiEnv\Scripts\python.exe Elliptic_CGNN_ANT_CGNN\run_experiment.py
```

Each runner writes its metrics and per-seed artifacts into that dataset folder's `outputs/`. The T-Finance comparison is already recorded in `notebooks/results/ANT_CGNN_matched_10_runs/`.

## Rebuild the figures

```powershell
C:\YelpChiEnv\Scripts\python.exe research_paper_figures\scripts\generate_architecture.py
C:\YelpChiEnv\Scripts\python.exe research_paper_figures\scripts\generate_performance_figures.py
```

See [research_paper_figures/README.md](research_paper_figures/README.md) for figure descriptions, source files, and interpretation notes.

## Data and environments

Downloaded datasets, generated binary graph caches, virtual environments, and logs are excluded from version control. The Elliptic source data can be prepared with `Elliptic_CGNN_ANT_CGNN\download_elliptic.py`; YelpChi's `.mat` file should be placed in `YelpChi_CGNN_ANT_CGNN\data\YelpChi\` before running that experiment. The active Python environment is outside the repository so generated dependency files do not clutter the project.
