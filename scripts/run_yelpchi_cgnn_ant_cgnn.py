"""Compatibility entry point; canonical runner is beside the YelpChi outputs."""
from pathlib import Path
import runpy

runner = Path(__file__).resolve().parents[1] / "YelpChi_CGNN_ANT_CGNN" / "run_experiment.py"
runpy.run_path(str(runner), run_name="__main__")
