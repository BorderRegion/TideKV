"""Reduce 5080 traces to small, reproducible paired timing tables."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ARMS = ("paged", "tide")
MS = 1_000_000


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows, columns=None):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, columns or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def mean(rows, key):
    return statistics.mean(row[key] for row in rows)


def fixed(folder, out):
    reference = read(folder / "qualification_reference.json")
    for arm in ARMS:
        raw = read(folder / f"qualification_{arm}.json")
        assert all(raw[k] == reference[k] for k in ("rgb", "cache", "initial_rng", "rng", "frames", "pose"))
    events, runs = [], []
    for pair, arm in itertools.product(range(6), ARMS):
        raw = read(folder / f"paired_{pair}_{arm}.json")
        assert raw["new_graphs"] == raw["new_kernels"] == 0
        assert raw["rgb"] == reference["rgb"] and raw["frames"] == reference["frames"]
        batch = []
        for event in raw["events"]:
            row = dict(pair=pair, arm=arm, index=event["index"], refresh=int(event["refresh"]))
            for name, endpoint in (("gate_to_recovered_ms", "recovered_ns"), ("gate_to_host_ms", "host_ns"),
                                   ("gate_to_committed_ms", "committed_ns")):
                row[name] = (event[endpoint] - event["gate_ns"]) / MS
            batch.append(row)
        assert [r["index"] for r in batch] == [26,29,32,35]
        events.extend(batch)
        run = {k: mean(batch,k) for k in ("gate_to_recovered_ms","gate_to_host_ms","gate_to_committed_ms")}
        runs.append(dict(pair=pair, arm=arm, **run, peak_allocated_mib=raw["peak"]/2**20))
    write_csv(out/"fixed_events.csv",events)
    write_csv(out/"fixed_runs.csv",runs)
    delta = [a["gate_to_host_ms"]-b["gate_to_host_ms"] for a,b in zip(runs[::2],runs[1::2],strict=True)]
    random = np.random.default_rng(105)
    dist = random.choice(delta,size=(10000,len(delta))).mean(axis=1)
    fields = ("gate_to_host_ms","gate_to_recovered_ms","gate_to_committed_ms","peak_allocated_mib")
    return dict(qualification_blocks=len(reference["rgb"]), checked_cache_indices=list(reference["cache"]),
                per_arm={arm:{k:mean([r for r in runs if r["arm"]==arm],k) for k in fields} for arm in ARMS},
                paired_gate_to_host_savings_ms=delta, paired_mean_ci95_ms=interval(dist),
                by_refresh={arm: {
                    str(refresh): {k:mean([r for r in events if r["arm"]==arm and r["refresh"]==refresh],k)
                                   for k in ("gate_to_host_ms","gate_to_committed_ms")}
                    for refresh in (0,1)} for arm in ARMS},
                paged_formal_payload=read(folder/"paired_0_paged.json")["paging"])


def timed(source, out, api):
    runs, responses, cells, matched, rows = [], [], [], [], {}
    paired_cells = []
    for scene in ("00","01","02"):
        folder = source / ("grid_"+scene)
        ref = read(folder/"qualification_native.json")
        for arm in ARMS:
            qual = read(folder/f"qualification_{arm}.json")
            assert [x["index"] for x in qual["attempts"] if x["cancelled"]] == [18,19,22,23]
            assert all(qual[k]==ref[k] for k in ("initial_rng","final_rng","cache_hash"))
            assert all((a["sha256"],a["pose_end"])==(b["sha256"],b["pose_end"])
                       for a,b in zip(qual["chunks"],ref["chunks"],strict=True))
        for motion,timing in itertools.product(("smooth","stop_turn"),("uniform","clustered")):
            group, pair_arrays = [], []
            for rep in range(1,4):
                arms, latency_pair = [], []
                for arm in ARMS:
                    raw = read(folder/f"formal_{rep}_{motion}_{timing}_{arm}.json")
                    assert raw["arm"] == arm and len(raw["chunks"])==48
                    assert raw["new_graphs"] == raw["new_triton_kernels"] == 0
                    datum = api.summarize(raw)
                    key = dict(scene=scene,motion=motion,timing=timing,rep=rep,arm=arm)
                    flat = {k:datum[k] for k in ("frames_3s","gap_p95_ms","gap_max_ms","cancellations",
                                                  "peak_allocated_MiB","misses","missing")}
                    flat["stream_fps"]=sum(c["frames"] for c in raw["chunks"][18:])*1e9/(raw["chunks"][-1]["released_ns"]-raw["clock_origin_ns"])
                    row = dict(**key,**flat)
                    runs.append(row)
                    group.append(row)
                    arr = []
                    for response in raw["input_responses"]:
                        value = response["arrival_to_conditioned_host_frame_ms"]
                        arr.append(value if value is not None else np.inf)
                        responses.append(dict(**key,input_id=response["input_id"],latency_ms=value,
                                              miss=int(response["arrival_budget_exceeded"])))
                    rows[(scene,motion,timing,rep,arm)]=arr
                    latency_pair.append(arr)
                    arms.append(raw)
                prefix, matches = api.shared(*arms)
                for m in matches:
                    matched.append(dict(scene=scene,motion=motion,timing=timing,rep=rep,
                                        prefix_blocks=prefix,**{k.replace("row_","paged_"):v for k,v in m.items()}))
                pair_arrays.append(latency_pair)
            paired_cells.append(pair_arrays)
            for arm in ARMS:
                these=[r for r in group if r["arm"]==arm]
                lat=np.array([rows[(scene,motion,timing,r,arm)] for r in range(1,4)])
                cells.append(dict(scene=scene,motion=motion,timing=timing,arm=arm,
                                  pooled_response_p95_ms=float(np.quantile(lat,.95)), misses=sum(r["misses"] for r in these),
                                  mean_run_gap_p95_ms=mean(these,"gap_p95_ms"),mean_frames_3s=mean(these,"frames_3s")))
    assert len(responses)==360 and len(runs)==72 and len(cells)==24
    write_csv(out/"timed_runs.csv",runs)
    write_csv(out/"inputs.csv",responses)
    write_csv(out/"cells.csv",cells)
    write_csv(out/"matched_events.csv",matched,["scene","motion","timing","rep","prefix_blocks","index","refresh",
                                               "paged_recovery_ms","tide_recovery_ms","paged_replacement_ms","tide_replacement_ms"])
    # Array: condition, paired run, arm, five scheduled input changes.
    x=np.array(paired_cells)
    assert x.shape==(12,3,2,5)
    rng=np.random.default_rng(105)
    dist=[]
    other_metrics = ("gap_p95_ms", "frames_3s", "stream_fps")
    measures = {metric:np.array([r[metric] for r in runs]).reshape(12,3,2) for metric in other_metrics}
    bootstrap = {metric:[] for metric in other_metrics}
    for _ in range(100):
        indices = (np.arange(12)[None,:,None], rng.integers(3,size=(100,12,3)))
        sampled=x[indices]
        for metric, values in measures.items():
            sample = values[indices].mean(axis=(1,2))
            bootstrap[metric].extend(sample[:,0]-sample[:,1])
        p=np.quantile(sampled.transpose(0,3,1,2,4).reshape(100,2,-1),.95,axis=2)
        dist.extend(p[:,0]-p[:,1])
    aggregate={}
    for i,arm in enumerate(ARMS):
        these=[r for r in runs if r["arm"]==arm]
        lat=x[:,:,i,:]
        aggregate[arm]=dict(runs=len(these), inputs=lat.size,missing=sum(r["missing"] for r in these),
                            misses_200ms=sum(r["misses"] for r in these),pooled_response_p95_ms=float(np.quantile(lat,.95)),
                            mean_run_gap_p95_ms=mean(these,"gap_p95_ms"),worst_gap_ms=max(r["gap_max_ms"] for r in these),
                            mean_frames_3s=mean(these,"frames_3s"),mean_stream_fps=mean(these,"stream_fps"),cancellations=sum(r["cancellations"] for r in these),
                            max_allocated_mib=max(r["peak_allocated_MiB"] for r in these),
                            mean_peak_allocated_mib=mean(these,"peak_allocated_MiB"))
    return dict(per_arm=aggregate, pooled_p95_savings_ci95_ms=interval(dist),
                paired_paged_minus_tide_ci95={k:interval(v) for k,v in bootstrap.items()},
                faster_tide_cells=sum(a["pooled_response_p95_ms"]>b["pooled_response_p95_ms"]
                                      for a,b in zip(cells[::2],cells[1::2],strict=True)),
                common_history_cancels=len(matched),
                matched_replacement_ms={a:mean(matched,a+"_replacement_ms") for a in ARMS} if matched else {})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--research",type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.research))
    import analyze_lingbot_grid97 as api
    assert (args.source/"completed.json").exists()
    args.out.mkdir(exist_ok=True)
    hashes={str(path.relative_to(args.source)):hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in ("fixed_00","grid_00","grid_01","grid_02")
            for path in sorted((args.source/folder).glob("*.json"))}
    (args.out/"raw_sha256.json").write_text(json.dumps(hashes,indent=2)+"\n")
    result=dict(fixed=fixed(args.source/"fixed_00",args.out),timed=timed(args.source,args.out,api),
                method="95% percentile bootstrap; 10,000 draws of paired runs, within each of 12 fixed cells for timed inputs. Unserved inputs count as misses and +infinity for quantiles.")
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
