"""Rebuild each bilingual vector plate using the source records in this directory."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
plates = root / "plates"
artwork = root.parent / "artwork"
artwork.mkdir(exist_ok=True)
env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0"}
env.setdefault("SOURCE_DATE_EPOCH", "1796515200")

def run(name, *args):
    subprocess.run([sys.executable, plates / "src" / name, *args],
                   cwd=root, env=env, check=True)

run("fig5_extract.py", root)
# The manuscript keeps these original source IDs in its includegraphics calls.
for plate_id in (2, 1, 3, 4, 6, 5):
    run(f"fig{plate_id}.py")
    for language in ("en", "zh"):
        pdf = plates / f"fig{plate_id}_{language}.pdf"
        shutil.copy2(pdf, artwork / f"illustration-{plate_id}-{language}.pdf")
