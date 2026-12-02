"""Audit rollback permissions on a full Matrix-Game ring using the upstream CPU write planner.

Run with the Matrix-Game runtime's Python and point --checkout at revision ced808a.
Batch lanes are independent backup choices. All checks operate on tagged CPU tensors.
"""
import argparse
import copy
import hashlib
import inspect
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path

import torch


REVISION = "ced808a192c5ae26ea7b50ce2fb191fa64382650"
PLANNER_SHA = "6e06d78c52114e4088048733d10593696a4ab03f57532da0f5c4c28b38e42074"
ROWS = ("K_sink", "K_eviction", "V_eviction")
META = ("global_end_index", "local_end_index", "ring_slot", "ring_moved_to")
HERE = Path(__file__).resolve().parent


def initial(slot, lanes):
    tags = torch.arange(21, dtype=torch.float32).view(1, 21, 1, 1).repeat(lanes, 1, 1, 1)
    return dict(k=tags, v=tags + 100, global_end_index=100, local_end_index=21,
                ring_slot=slot, ring_moved_to=None)


def advance(plan_write, cache, pos, replacement):
    plan = plan_write(cache, 100 + pos, 1, 1, 21)
    tag = 100 + pos + (10000 if replacement else 0)
    cache["k"][:, plan.start:plan.end] = tag + 1000
    cache["v"][:, plan.start:plan.end] = tag + 2000
    cache["k"][:, 0] = tag + 3000


def private_rows(cache, target):
    return (("k", 0), ("k", target), ("v", target))


def checkpoint(cache):
    target = 1 + cache["ring_slot"]
    values = [cache[name][:, idx:idx+1].clone() for name, idx in private_rows(cache, target)]
    return target, {key: cache[key] for key in META}, values


def restore_lanes(cache, journal, mask):
    target, metadata, values = journal
    for name in ("k", "v"):
        cache[name][:, -1:].copy_(cache[name][:, target:target+1])
    for bit, ((name, idx), value) in enumerate(zip(private_rows(cache, target), values)):
        dest = cache[name][:, idx:idx+1]
        select = ((mask & (1 << bit)) != 0).view(-1, 1, 1, 1)
        dest.copy_(torch.where(select, value, dest))
    cache.update(metadata)


def compare(cache, reference):
    assert all(cache[k] == reference[k] for k in META)
    return ((cache["k"] == reference["k"]) & (cache["v"] == reference["v"])).flatten(1).all(1)


def scalar_case(plan_write, slot, masks, suffix):
    """Independent scalar restore: physically retain only rows selected by this mask."""
    depth = len(masks)
    cache = initial(slot, 1)
    clean = initial(slot, 1)
    logs = []
    for i, mask in enumerate(masks):
        target = 1 + cache["ring_slot"]
        saved = {(name, idx): cache[name][:, idx].clone()
                 for bit, (name, idx) in enumerate(private_rows(cache, target)) if mask & (1 << bit)}
        logs.append((target, {key: cache[key] for key in META}, saved))
        advance(plan_write, cache, i, False)
        if i < depth - suffix:
            advance(plan_write, clean, i, False)
    for target, meta, saved in reversed(logs[-suffix:]):
        for name in ("k", "v"):
            cache[name][:, -1] = cache[name][:, target]
        for (name, idx), original in saved.items():
            cache[name][:, idx] = original
        cache.update(meta)
    for i in range(depth - suffix, depth + 1):
        advance(plan_write, clean, i, True)
        advance(plan_write, cache, i, True)
        if not compare(cache, clean).item():
            return False
    return True


def encoded(named):
    return sum(1 << bit for bit, name in enumerate(ROWS) if name in named)


def audit(plan_write, slot, depth, archive, rng):
    choices = list(itertools.product(range(8), repeat=depth))
    masks = torch.tensor(choices, dtype=torch.int16)
    costs = torch.tensor([sum(x.bit_count() for x in assignment) for assignment in choices])
    live = initial(slot, len(choices))
    history = []
    for i in range(depth):
        history.append(checkpoint(live))
        advance(plan_write, live, i, False)
    legal = torch.ones(len(choices), dtype=torch.bool)
    results = []
    for suffix in range(1, depth + 1):
        trial = copy.deepcopy(live)
        for i in reversed(range(depth - suffix, depth)):
            restore_lanes(trial, history[i], masks[:, i])
        ref = initial(slot, 1)
        for i in range(depth - suffix):
            advance(plan_write, ref, i, False)
        exact = torch.ones_like(legal)
        for i in range(depth - suffix, depth + 1):  # replay, then issue a successor
            advance(plan_write, ref, i, True)
            advance(plan_write, trial, i, True)
            exact &= compare(trial, ref)
        legal &= exact   # ALL suffixes up to this depth must work
        indices = torch.where(legal)[0]
        minimum = costs[indices].min().item()
        best = [choices[x] for x in torch.where(legal & (costs == minimum))[0].tolist()]
        if depth == 1:
            assert {choices[i][0] for i in indices.tolist()} == {encoded(x) for x in archive['single_valid_sets']}
        if depth == 2 and suffix == 2:
            assert {choices[i] for i in indices.tolist()} == {
                tuple(encoded(x) for x in pair) for pair in archive['joint_valid_sets']}
        if depth == 2 and suffix == 1:
            assert legal[0].item() == archive['youngest_only_zero_copy_safe']
        probes = {0, len(choices) - 1, *rng.sample(range(len(choices)), min(8, len(choices)))}
        for optimum in best:
            probes.add(choices.index(optimum))
            for index, choice in enumerate(optimum):
                for bit in range(3):
                    if choice & (1 << bit):
                        omitted = list(optimum)
                        omitted[index] ^= 1 << bit
                        probes.add(choices.index(tuple(omitted)))
        for index in probes:
            assert exact[index].item() == scalar_case(plan_write, slot, choices[index], suffix)
        results.append(dict(max_rollback=suffix, valid_assignments=len(indices),
                            minimum_private_rows=minimum, minimizers=best,
                            scalar_rechecks=len(probes)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=HERE/"evidence/TideKV_Contribution_91_backup_search.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    sha = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    assert sha == REVISION
    sys.path.insert(0, str(checkout))
    from matrix_game.inference.rtx5090.causal_model import plan_kv_write
    assert Path(inspect.getfile(plan_kv_write)).resolve().is_relative_to(checkout)
    assert hashlib.sha256(inspect.getsource(plan_kv_write).encode()).hexdigest() == PLANNER_SHA
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    archive = json.loads(args.archive.read_text())["rows"]
    assert len(archive) == 19
    rng = random.Random(20261202)
    results = {}
    with torch.inference_mode():
        for depth in (1, 2, 4):
            per_slot = []
            for slot, record in enumerate(archive):
                assert record["slot"] == slot
                per_slot.append(audit(plan_kv_write, slot, depth, record, rng))
            results[depth] = per_slot
    assert not torch.cuda.is_initialized()
    report = dict(upstream=REVISION, planner_sha256=PLANNER_SHA, torch=torch.__version__,
                  protocol="rollback_depth_protocol.txt", source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  mask_bits=ROWS, ring_starts=19, slots=21, device="cpu", cuda_initialized=False,
                  assignment_suffix_checks={d:19*(8**d)*d for d in results}, by_depth_and_ring_start=results)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    for depth, slots in results.items():
        print("Issued",depth,"min rows / number of feasible masks at each horizon:",
              [(p["minimum_private_rows"],p["valid_assignments"]) for p in slots[0]])
        assert all([(x["minimizers"],x["valid_assignments"]) for x in slot] ==
                   [(x["minimizers"],x["valid_assignments"]) for x in slots[0]] for slot in slots)


if __name__ == "__main__":
    main()
