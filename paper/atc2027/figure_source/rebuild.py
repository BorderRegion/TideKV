"""Refresh the empirical latency figure. The four diagrams are drawn directly by LaTeX."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name("command_latency.py")),run_name="__main__")
