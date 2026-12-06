#!/usr/bin/env python3
# Collect the numbers Figure 5 draws from evidence/ into ../assets/fig5_data.json.
# Usage: python3 fig5_extract.py [lifetime_dir]   (default: two levels above this file)
# Sources: data.json (release pairs), evidence/waypoint_parent160.json,
#          evidence/waypoint_storage.csv, evidence/waypoint_allocator.json.
# fig5.py reads only the JSON, so the figure rebuilds without the evidence tree.
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
MIB = 1024 * 1024
GS = 6  # layers per Waypoint group
EARLY, TIDE = 'private_progressive_P4', 'progressive_P4'


def load(rel):
    return json.loads((ROOT / rel).read_text())


def rows(rel):
    with open(ROOT / rel, newline='') as f:
        return list(csv.DictReader(f))


def peaks(table, col):
    # per-arm high-water in MiB; the two trajectories must agree
    per = {}
    for r in table:
        key = (r['trajectory'], r['arm'])
        per[key] = max(per.get(key, 0), int(r[col]))
    arms = {}
    for (_, arm), v in per.items():
        arms.setdefault(arm, set()).add(v)
    assert all(len(s) == 1 for s in arms.values()), arms
    return {a: next(iter(s)) / MIB for a, s in arms.items()}


# Matrix-Game: eight paired runs, late vs early release of the same log
pairs = load('data.json')['release']['pairs']
assert len({p['late_journal'] for p in pairs}) == 1
assert len({p['early_journal'] for p in pairs}) == 1
matrix = {
    'pairs': len(pairs),
    'late_peak_log_mib': pairs[0]['late_journal'],
    'early_peak_log_mib': pairs[0]['early_journal'],
    'alloc_saving_mib': sorted({round(p['late_alloc'] - p['early_alloc'], 2) for p in pairs}),
    'block_ms_late_minus_early_mean': sum(p['saving_ms'] for p in pairs) / len(pairs),
    'early_faster_pairs': sum(p['saving_ms'] > 0 for p in pairs),
}

# Waypoint parent 160: old (layer, slot) pairs alive at each group boundary
tl = load('evidence/waypoint_parent160.json')
steps = tl['parent160_timeline']
peak = tl['parent160_group_peak_old_slots']
used = tl['parent160_required_slots_consumed_per_group']
for i, s in enumerate(steps):
    assert s['next_group'] == i
    assert s['actual_old_slots'] == s['required_old_slots']
    assert len(s['actual_old_slots']) == peak[i]
    assert sum(1 for layer, _ in s['required_old_slots'] if layer // GS == i) == used[i]
waypoint = {
    'layers': 24,
    'group_size': GS,
    'mib_per_cell': 2,
    'frames': [s['frame'] for s in steps],
    'old_slots': [s['actual_old_slots'] for s in steps],
    'peak_old': peak,
    'consumed': used,
}

# Waypoint traces: sampled peaks, early compute vs TideKV, identical on both trajectories
store = rows('evidence/waypoint_storage.csv')
task = peaks(store, 'sampled_task_high_water_bytes')
scratch = peaks(store, 'sampled_scratch_high_water_bytes')
alloc = peaks([{'trajectory': str(r['episode']), 'arm': r['arm'], 'b': r['diagnostic_allocated_peak_bytes']}
               for r in load('evidence/waypoint_allocator.json')], 'b')
trace = {
    'trajectories': len({r['trajectory'] for r in store}),
    'blocks_each': max(int(r['last_block']) for r in store) - min(int(r['first_block']) for r in store) + 1,
    'task_peak_mib': {'early': task[EARLY], 'tide': task[TIDE]},
    'workspace_peak_mib': {'early': scratch[EARLY], 'tide': scratch[TIDE]},
    'torch_peak_mib': {'early': alloc[EARLY], 'tide': alloc[TIDE]},
}

out = HERE.parent / 'assets' / 'fig5_data.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'matrix': matrix, 'waypoint': waypoint, 'trace': trace}, indent=1))
print('wrote', out)
