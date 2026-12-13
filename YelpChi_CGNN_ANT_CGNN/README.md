# YelpChi CGNN and ANT-CGNN experiment

This folder contains the YelpChi dataset copy, experiment runner, and generated results.

## Environment

The fresh Python 3.14 virtual environment is at `C:\YelpChiEnv` to keep the path short enough for PyTorch's Windows package files. Install from the repository root with:

```powershell
C:\YelpChiEnv\Scripts\python.exe -m pip install -r YelpChi_CGNN_ANT_CGNN\requirements.txt
```

## Run

From the repository root:

```powershell
C:\YelpChiEnv\Scripts\python.exe YelpChi_CGNN_ANT_CGNN\run_experiment.py
```

The runner compares the notebook implementations of CGNN (without adaptive trust) and ANT-CGNN (with adaptive trust). It uses 10 matched initialization seeds (27–36), five epochs per run, fanout 10, batch size 16, and a stratified fixed split with 10% training, 30% validation, and 60% test. The training set uses one labelled fraud node plus a proportional number of labelled normal nodes. Validation selects the macro-F1 threshold; test metrics are then recorded.

Outputs are written to `outputs/`: test metrics, mean and standard deviation, confidence intervals, paired tests, loss history, per-run probabilities, model checkpoints, and experiment configuration. The first run also creates the disk-backed neighbour index beside the dataset.

This is an implementation-controlled comparison adapted from the supplied project notebook, not a claim of paper-faithful reproduction.
