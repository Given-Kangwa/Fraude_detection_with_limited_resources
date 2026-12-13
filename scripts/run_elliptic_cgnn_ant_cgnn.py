"""Compatibility entry point; canonical runner is beside Elliptic outputs."""
from pathlib import Path
import runpy

runner = Path(__file__).resolve().parents[1] / "Elliptic_CGNN_ANT_CGNN" / "run_experiment.py"
runpy.run_path(str(runner), run_name="__main__")
