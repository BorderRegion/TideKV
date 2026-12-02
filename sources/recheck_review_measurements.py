"""Recompute two statistics queried in the December manuscript review."""
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def deadline_counts():
    rows = json.loads((EVIDENCE / "TideKV_Grid97/compact_rows.json").read_text())
    result = {}
    for arm in ("row", "tide"):
        runs = [r for r in rows if r["arm"] == arm]
        assert len(runs) == 36 and all(len(r["latency_ms"]) == 5 for r in runs)
        latencies = [x for r in runs for x in r["latency_ms"]]
        result[arm] = {
            "commands": len(latencies),
            "misses_by_budget_ms": {d:sum(x > d for x in latencies) for d in range(160, 221, 10)},
            "mean_frames_3s": statistics.mean(r["frames_3s"] for r in runs),
        }
    return result


def paired_throughput():
    report = json.loads((EVIDENCE / "TideKV_Transfer_81_summary.json").read_text())
    pairs = report["contrasts"]["live_eager_vs_borrowed_eager"]["pairs"]
    logs = defaultdict(dict)
    for pair in pairs:
        ratio = pair["baseline_elapsed_ns"] / pair["candidate_elapsed_ns"]
        assert math.isclose(ratio, pair["candidate_fps"] / pair["baseline_fps"])
        repeats = logs[pair["scene"]]
        assert pair["repeat"] not in repeats
        repeats[pair["repeat"]] = math.log(ratio)
    assert len(logs) == 4 and all(set(r) == {0, 1, 2} for r in logs.values())
    # Enumerate every equally likely paired-run bootstrap draw, conditioning on trajectory.
    draws_per_trajectory = [
        [sum(draw) for draw in itertools.product(repeats.values(), repeat=3)]
        for repeats in logs.values()
    ]
    samples = [100 * math.expm1(sum(draw) / len(pairs))
               for draw in itertools.product(*draws_per_trajectory)]
    percentiles = statistics.quantiles(samples, n=1000, method="inclusive")
    observed = [100 * math.expm1(value) for r in logs.values() for value in r.values()]
    return {
        "pairs": len(pairs),
        "positive_pairs": sum(v > 0 for v in observed),
        "paired_geomean_gain_pct": 100 * math.expm1(statistics.mean(v for r in logs.values() for v in r.values())),
        "observed_pair_range_pct": [min(observed), max(observed)],
        "conditional_bootstrap_draws": len(samples),
        "conditional_95_percentile_interval_pct": [percentiles[24], percentiles[974]],
    }


if __name__ == "__main__":
    print(json.dumps({"lingbot": deadline_counts(), "matrix_game": paired_throughput()}, indent=2))
