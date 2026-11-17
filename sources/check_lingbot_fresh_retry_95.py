"""CPU contract check: dense first step makes failed current-tail KV dead.

Actual BlockKVCache and external-adapter SelectedKV, including rolling history.
This is a KV-only read-set qualification, not full pipeline rollback or FPS.
"""
import copy
import hashlib
import json
from pathlib import Path
import torch
from flashdreams.core.attention import BlockKVCache
from lingbot_speculative_forcing_95 import SelectedKV


def fresh():
    c = BlockKVCache(k_shape=(1, 72, 2, 4), v_shape=(1, 72, 2, 4),
        seq_dim=1, chunk_size=4, window_size=48, sink_size=24,
        device='cpu', dtype=torch.float32)
    c._k.fill_(float('nan')); c._v.fill_(float('nan'))
    return c


def values(index, step, offset=0):
    x = torch.arange(32, dtype=torch.float32).reshape(1, 4, 2, 4)
    k = x*.003 + index + step*.1 + offset
    return k, -k*.7


def attempt(c, index, offset=0, partial_first=False):
    views = []
    history_sum = None
    for step in range(3):
        c.before_update(index)
        start, end = c._current_write_bounds()
        if step == 0:
            history_sum = c._k[:, :start].sum(1, keepdim=True)
        k, v = values(index, step, offset)
        if step == 0 and not partial_first:
            c.update(k, v)
        else:
            active = torch.tensor([1, 3] if step != 2 else [3])
            SelectedKV(c, active, dense=True).update(k, v)
        views.append((c.cached_k().clone(), c.cached_v().clone()))
        c.after_update(index)
    return views, history_sum


def poison_tail(c, index):
    c.before_update(index)
    start, end = c._current_write_bounds()
    c._k[:, start:end].fill_(float('nan'))
    c._v[:, start:end].fill_(float('nan'))
    c.after_update(index)


def same_views(a, b):
    return all(torch.equal(x, y) for pair_a, pair_b in zip(a, b)
               for x, y in zip(pair_a, pair_b))


def main():
    reference, retained = fresh(), fresh()
    rows = []
    negative_partial_first = 0
    negative_destroyed_history = 0
    for index in range(34):
        # Reference restores its complete parent physical cache on each reject.
        parent = copy.deepcopy(reference)
        for reject in range(3):
            reference = copy.deepcopy(parent)
            attempt(reference, index, offset=1000+reject)
            attempt(retained, index, offset=1000+reject)
            poison_tail(retained, index)
        reference = copy.deepcopy(parent)
        expected, expected_sum = attempt(reference, index)
        observed, observed_sum = attempt(retained, index)
        assert same_views(expected, observed), index
        assert torch.equal(expected_sum, observed_sum), index
        assert reference._prev_chunk_idx == retained._prev_chunk_idx == index
        assert reference._n_cached == retained._n_cached
        # Counterfactual 1: retry cannot start from a partially active mask.
        bad = copy.deepcopy(retained)
        poison_tail(bad, index)
        views, _ = attempt(bad, index, partial_first=True)
        assert not same_views(expected, views)
        assert any(torch.isnan(t).any() for t in views[0])
        negative_partial_first += 1
        # Counterfactual 2: committed history is still live and must survive.
        if index > 0:
            bad = copy.deepcopy(retained)
            bad._k[:, 0].fill_(float('nan'))
            views, _ = attempt(bad, index)
            assert not same_views(expected, views)
            negative_destroyed_history += 1
        rows.append(dict(index=index, visible_tokens=retained._n_cached,
                         rejected_attempts=3, all_step_read_views_exact=True,
                         history_sum_exact=True, private_KV_rollback_copy_bytes=0))
    assert not torch.cuda.is_initialized()
    result = dict(status='passed_KV_only_contract', source_sha256=hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest(), chunks=34, rejected_attempts=102,
        read_view_pairs=102, negative_partial_first=negative_partial_first,
        negative_destroyed_history=negative_destroyed_history, rows=rows,
        contract='One unpublished chunk, same-position retry beginning with a dense first step; committed history retained, no rollback after publication.',
        equivalence='All visible K/V reads at each retry step and cached-history sums match full-parent restore, including sink filling and16rolling transitions.',
        active_masks='Synthetic deterministic subsets exercise the real sparse cache writer; no claim about TF score accuracy or quality.',
        not_yet_qualified=['Decoder/encoder state','RNG rewind','TF verifier history and reference','Camera conditioning state','Fullmodel output and recovery','GPU timing and live input policy'],
        attribution='Read-set elision is available to any control with the same contract; this does not establish a unique selector or ROB throughput gain.')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
