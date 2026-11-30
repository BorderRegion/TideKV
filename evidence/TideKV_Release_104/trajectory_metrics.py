"""Measure aligned trajectory drift and adjacent-frame changes in the archived RGB."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

def pooled(values):
    return float(np.mean(values, dtype=np.float64))

def read_frames(root, trajectory, arm):
    record = json.loads((root / f"{trajectory}_{arm}_P4.json").read_text())
    frames = torch.load(record["raw"]["path"], map_location="cpu", mmap=True, weights_only=True)
    assert tuple(frames.shape) == (972, 512, 1024, 3) and frames.dtype == torch.uint8
    return frames.numpy()

def measure(native, candidate):
    drift = []
    temporal_difference = []
    activity = []
    for start in range(0, len(native), 4):
        end = min(start + 4, len(native))
        a = candidate[start:end].astype(np.int16)
        b = native[start:end].astype(np.int16)
        drift.extend(np.abs(a-b).mean(axis=(1,2,3)).tolist())
        first = max(start, 1)
        prev_a = candidate[first-1:end-1].astype(np.int16)
        prev_b = native[first-1:end-1].astype(np.int16)
        delta_a = a[first-start:] - prev_a
        delta_b = b[first-start:] - prev_b
        temporal_difference.extend(np.abs(delta_a-delta_b).mean(axis=(1,2,3)).tolist())
        activity.extend(np.abs(delta_a).mean(axis=(1,2,3)).tolist())
    assert len(drift)==972 and len(activity)==len(temporal_difference)==971
    return dict(frame_MAE_vs_native=pooled(drift),
                MAE_by_consecutive_thirds=[pooled(group) for group in np.split(np.array(drift),3)],
                mean_abs_adjacent_frame_change=pooled(activity),
                mean_abs_adjacent_change_difference_vs_native=pooled(temporal_difference))

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path);p.add_argument("output",type=Path);args=p.parse_args()
    records=[]
    for trajectory in [466,467]:
        native=read_frames(args.source,trajectory,"native")
        for arm in ["native","atomic","progressive"]:
            candidate=native if arm=="native" else read_frames(args.source,trajectory,arm)
            metrics=measure(native,candidate)
            records.append(dict(trajectory=trajectory,arm=arm,**metrics))
            print(trajectory,arm,metrics,flush=True)
    args.output.write_text(json.dumps(records,indent=2)+"\n")
