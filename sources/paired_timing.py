"""Recompute the paired timing summaries from an archived TideKV evidence directory."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


def quantile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def pooled_saving(pairs):
    row = [v for pair in pairs for v in pair[0]]
    tide = [v for pair in pairs for v in pair[1]]
    return quantile(row, 0.95) - quantile(tide, 0.95)


def replay_transfer(evidence):
    """Use only the fixed scene for calibration; compare identical-history events elsewhere."""
    with (evidence / "TideKV_LingBot_Retry_102/events.csv").open() as f:
        training = list(csv.DictReader(f))
    paired = defaultdict(dict)
    for r in training:
        if r["arm"] in ("row", "tide"):
            key = (r["round"], r["index"], r["refresh"])
            assert r["arm"] not in paired[key]
            paired[key][r["arm"]] = float(r["host_ms"])
    protocol = json.loads((evidence / "TideKV_LingBot_Retry_102/protocol.json").read_text())
    training_scene = Path(protocol["trace"]).parent.name.removeprefix("scene")
    assert training_scene == "00" and len(paired) == 20
    assert sorted({int(k[1]) for k in paired}) == sorted(protocol["cancel"])
    effects = defaultdict(list)
    for key, arms in paired.items():
        effects[key[2]].append(arms["row"] - arms["tide"])
    assert {k:len(v) for k,v in effects.items()} == {"True":5, "False":15}
    with (evidence / "TideKV_Grid97/matched_cancellations.csv").open() as f:
        matches = list(csv.DictReader(f))
    assert len(matches) == 84
    keys = [tuple(r[k] for k in ("scene","motion","timing","repeat","index")) for r in matches]
    assert len(set(keys)) == len(keys)
    held_out = [r for r in matches if r["scene"] != training_scene]
    assert sorted({r["scene"] for r in held_out}) == ["01","02"]
    for label, rows in [("01", [r for r in held_out if r["scene"] == "01"]),
                        ("02", [r for r in held_out if r["scene"] == "02"]),
                        ("Both", held_out)]:
        observed = [float(r["row_replacement_ms"]) - float(r["tide_replacement_ms"]) for r in rows]
        estimated = [mean(effects[r["refresh"]]) for r in rows]
        pairs = {tuple(r[k] for k in ("scene","motion","timing","repeat")) for r in rows}
        print(label, "matched cancellations, paired runs, refresh events, expected and measured saving (ms)",
              len(rows), len(pairs), sum(r["refresh"] == "True" for r in rows), mean(estimated), mean(observed))


def summarize(evidence):
    rows = json.loads((evidence / "TideKV_Grid97/compact_rows.json").read_text())
    runs = defaultdict(dict)
    for r in rows:
        if r["arm"] in {"row", "tide"}:
            k = (r["scene"], r["motion"], r["timing"], r["repeat"])
            runs[k][r["arm"]] = r["latency_ms"]
    strata = defaultdict(list)
    for key, arms in sorted(runs.items()):
        assert len(arms["row"]) == len(arms["tide"]) == 5
        strata[key[:3]].append((arms["row"], arms["tide"]))
    assert len(strata) == 12 and all(len(s) == 3 for s in strata.values())
    # Drop one entire scene; pool both remaining scenes at the original endpoint.
    for scene in sorted({key[0] for key in runs}):
        kept = [(arms["row"], arms["tide"]) for key, arms in runs.items() if key[0] != scene]
        print("Omitted scene, commands per arm, pooled P95 saving (ms)",
              scene, sum(len(row) for row, _ in kept), pooled_saving(kept))
    rng = random.Random(102)
    bootstrap = []
    for _ in range(10000):
        draw = [p for s in strata.values() for p in rng.choices(s, k=len(s))]
        bootstrap.append(pooled_saving(draw))
    print("Pooled input-to-host P95 paired saving, ms", pooled_saving(
        [p for s in strata.values() for p in s]))
    print("Within-design paired-run bootstrap, 2.5 and 97.5 percentiles, ms",
          quantile(bootstrap, .025), quantile(bootstrap, .975))
    with (evidence / "TideKV_LingBot_Retry_102/events.csv").open() as f:
        events = list(csv.DictReader(f))
    by_arm = defaultdict(dict)
    for e in events:
        by_arm[e["arm"]][int(e["round"]), int(e["index"])] = float(e["host_ms"])
    for arm, data in by_arm.items():
        round_means = [mean(v for (i, _), v in data.items() if i == j) for j in range(1, 6)]
        print(arm, "mean and range of the five round means (ms)",
              mean(round_means), min(round_means), max(round_means))
    with (evidence / "TideKV_Grid97/by_arm.csv").open() as f:
        for r in csv.DictReader(f):
            print(r["arm"], r["latency_ms_p95"], r["cancel"], r["misses"], r["frames_3s_mean"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    evidence = parser.parse_args().evidence
    summarize(evidence)
    replay_transfer(evidence)
