"""Regenerate figures and tables whose marks come from event-level measurements."""
from pathlib import Path
import runpy

for script in ("command_latency.py", "recovery_comparisons.py", "workloads.py"):
    runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__")
