# Elliptic CGNN and ANT-CGNN experiment

This folder contains the Elliptic source CSVs, the experiment runner, and the results for the CGNN and ANT-CGNN comparison.

## Dataset preparation

`download_elliptic.py` downloads the three public Elliptic CSV archives from the PyTorch Geometric mirror and extracts them to `data/raw/`. The runner derives the labeled-only transaction graph used by the paper: it excludes unknown-label transactions, keeps the first 93 local numeric features, retains edges whose two endpoints are labeled, and stores each retained transaction link in both directions. It checks the resulting graph against the paper's dataset table (46,564 nodes, 73,248 edges, 93 features, 42,019 licit, 4,545 illicit) before training.

The CSVs are the original public data, which should not be redistributed beyond the source dataset's terms. The raw folder is excluded from Git.

## Environment and run

This run uses the already-created CPU environment at `C:\YelpChiEnv`:

```powershell
C:\YelpChiEnv\Scripts\python.exe Elliptic_CGNN_ANT_CGNN\run_experiment.py
```

The experiment uses 10 matched initialization seeds (27–36), five epochs, batch size 16, fanout 10, Adam at 0.01, and weight decay 0.0001. It uses a stratified random split of labeled transactions (10% train, 30% validation, 60% test), then trains from one labeled illicit transaction and a proportional number of licit transactions (about 9). The validation split selects the macro-F1 threshold; test metrics are recorded afterward.

Results are saved under `outputs/`, including per-seed predictions and checkpoints, all test metrics, mean/std summaries, confidence intervals, paired tests, loss history, a dataset summary, and `cross_dataset_comparison.csv` with T-Finance and YelpChi results for later comparison. The incoming-neighbor index is stored under `data/processed/`.

This is an implementation-controlled comparison adapted from the supplied project notebooks, not a claim of paper-faithful reproduction.
