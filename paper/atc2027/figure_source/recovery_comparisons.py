"""Generate the fixed-event figure and two tables from the archived measurements."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "figure_source" / "evidence"


def events_figure():
    with (EVIDENCE / "TideKV_LingBot_Paged_105/fixed_events.csv").open() as f:
        events = list(csv.DictReader(f))
    points = []
    for y, refresh in [(26, "0"), (9, "1")]:
        for offset, column, mark in [(0, "gate_to_host_ms", "frame"), (-5, "gate_to_committed_ms", "commit")]:
            by_arm = {
                arm: {(row["pair"], row["index"]): float(row[column]) for row in events
                      if row["arm"] == arm and row["refresh"] == refresh}
                for arm in ["paged", "tide"]
            }
            assert by_arm["paged"].keys() == by_arm["tide"].keys()
            assert len(by_arm["paged"]) == (6 if refresh == "1" else 18)
            delta = mean(by_arm["paged"][key] - by_arm["tide"][key] for key in by_arm["paged"])
            points.append(r"\endpointmark{%d}{%.6f}{%s}{%+.2f}" % (y + offset, delta, mark, delta))
    (ROOT / "endpoint-values.tex").write_text("\n".join(points) + "\n")


def depth_rows():
    data = json.loads((EVIDENCE / "rollback_depth.json").read_text())["by_depth_and_ring_start"]["4"]
    rows = []
    for h in range(4):
        result = data[0][h]
        for start in data:
            assert start[h]["minimizers"] == result["minimizers"]
        (masks,) = result["minimizers"]
        cells = ["--" if mask == 0 else "K,V" for mask in masks]
        assert all(mask in {0, 6} for mask in masks)
        rows.append(" & ".join([str(h + 1), *cells, str(result["minimum_private_rows"])]) + r"\\")
    (ROOT / "depth-rows.tex").write_text(r"\newcommand{\TideDepthRows}{%" + "\n" + "\n".join(rows) + "}\n")


def residency_rows():
    with (EVIDENCE / "hynomas_rewind.csv").open() as f:
        rows = list(csv.DictReader(f))
    lines = []
    for row in rows:
        times = [f"{float(row[key]):.2f}" for key in ("async_full_ms", "ordinary_incremental_ms", "tidekv_ms")]
        lines.append(" & ".join([row["prior_latents"], row["resident_of_18"] + "/18", *times]) + r"\\")
    (ROOT / "resident-rows.tex").write_text(r"\newcommand{\TideResidentRows}{%" + "\n" + "\n".join(lines) + "}\n")


if __name__ == "__main__":
    events_figure()
    depth_rows()
    residency_rows()
