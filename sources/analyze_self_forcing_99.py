"""Independently check full-state equality and summarize paired endpoint measurements."""
import argparse
import json
import statistics
from pathlib import Path


def mean(values):
    return statistics.fmean(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.result.read_text())
    rows = data["rows"]
    assert len(rows) == 16 and len({i["seed"] for i in rows}) == 4
    arms = ("native", "undo", "direct", "oracle")
    fields = {"self_kv","positions","cross_kv","decoder","rng","latent","rgb"}
    for seed in sorted({i["seed"] for i in rows}):
        group = {i["arm"]:i for i in rows if i["seed"] == seed}
        assert set(group) == set(arms)
        for arm, row in group.items():
            assert row["frames"] == 12 and row["first_frames"] == 4
            for end in ("accepted","following"):
                assert set(row[end]) == fields
                assert row[end] == group["oracle"][end], (seed,arm,end)
            if arm != "oracle":
                assert row["rejected_differs"] is True
    formal = [r for r in rows if not r["warmup"]]
    metrics = ("decision_first_ms","decision_full_ms","candidate_first_ms","following_ms",
               "recovery_gpu_ms","backup_bytes","peak_allocated","peak_to_decision","live_at_decision")
    arm_means = {arm:{m:mean(i[m] for i in formal if i["arm"]==arm) for m in metrics} for arm in arms}
    pairs = {}
    for base in ("native","undo"):
        samples = []
        for seed in sorted({i["seed"] for i in formal}):
            b,t = [next(i for i in formal if i["seed"]==seed and i["arm"]==arm) for arm in (base,"direct")]
            samples.append({"seed":seed, **{key:b[key]-t[key] for key in metrics}})
        pairs[base] = {"baseline_minus_direct_per_seed":samples,
                       "percent_change_of_mean":{k:100*(arm_means["direct"][k]/arm_means[base][k]-1)
                                                 for k in metrics if arm_means[base][k] != 0}}
    summary = dict(checkpoint=data["checkpoint"],gpu=data["gpu"],torch=data["torch"],steps=data["steps"],
                   formal_seeds=sorted({i["seed"] for i in formal}),arms=arm_means,
                   paired=pairs,matched_all_fields=True,hash_fields=sorted(fields),
                   primary_endpoint="decision to first cached VAE output (4 RGB frames), copied to host",
                   secondary_endpoint="decision to all 12 RGB frames for replacement block, copied to host")
    args.out.write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
