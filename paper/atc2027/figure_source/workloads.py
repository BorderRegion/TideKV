"""Build both measured figures from workload cells and a labelled maintenance trace."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
data = ROOT / "figure_source" / "evidence"
conditions = [("smooth", "uniform"), ("smooth", "clustered"), ("stop_turn", "uniform"), ("stop_turn", "clustered")]
points = []
for folder, metric, baseline in [("TideKV_Grid97", "latency_ms_p95", "row"),
                                ("TideKV_LingBot_Paged_105", "pooled_response_p95_ms", "paged")]:
    with (data / folder / "cells.csv").open() as f:
        cells = {(r["scene"], r["motion"], r["timing"], r["arm"]): float(r[metric]) for r in csv.DictReader(f)}
    for i, scene in enumerate(["00", "01", "02"]):
        for j, (motion, timing) in enumerate(conditions):
            key = (scene, motion, timing)
            diff = cells[(*key, baseline)] - cells[(*key, "tide")]
            points.append(r"\workmark{%d}{%.6f}{%s}" % (22 + i * 49 + j * 10, diff, baseline))
(ROOT / "workload-values.tex").write_text("\n".join(points) + "\n")

case = json.loads((data / "waypoint_parent160.json").read_text())
marks = []
for event in case["parent160_timeline"]:
    group = event["next_group"]
    required = event["required_old_slots"]
    current = sum(layer // 6 == group for layer, slot in required)
    assert current == case["parent160_required_slots_consumed_per_group"][group]
    assert len(required) == len(event["actual_old_slots"])
    marks.append(r"\grouprows{%d}{%d}{%d}{%d}" % (16 + 16*group, current, len(required), event["frame"]))
(ROOT / "group-values.tex").write_text("\n".join(marks) + "\n")
