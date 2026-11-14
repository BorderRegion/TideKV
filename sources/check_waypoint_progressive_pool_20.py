"""CPU tensor lifecycle audit; completed groups are injected, no model forward.

Exercises the real pool's admission, publication, retirement, cancellation and
reset methods with tiny CPU storage. The CUDA stream identity alone is mocked.
This does not qualify model numerics, GPU lifetimes or performance.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from waypoint_progressive_pool_20 import ProgressiveVersionedPool
from waypoint_versioned_pool_03 import slot_for, slot_view, tensor_bytes


class Layer:
    def __init__(self, j):
        self.pinned_dilation = 8 if j % 4 == 3 else 1
        self.num_buckets, self.tpf = 16, 2
        self.L = self.num_buckets * self.tpf
        self.kv = torch.arange(2 * (self.L + self.tpf), dtype=torch.float32).reshape(2, 1, 1, -1, 1) + j * 1000
        self.written = torch.ones(self.L, dtype=torch.bool)
        self._mask_written = torch.zeros(self.L + self.tpf, dtype=torch.bool)


class Engine:
    def __init__(self):
        self.kv_cache = SimpleNamespace(layers=[Layer(j) for j in range(24)])
        self.model = None
        self.resets = 0

    def reset(self):
        self.resets += 1
        for layer in self.kv_cache.layers:
            layer.kv.zero_()
            layer.written.zero_()
            layer._mask_written.zero_()


def signature(pool):
    def encode(x):
        if torch.is_tensor(x):
            return [list(x.shape), str(x.dtype), hashlib.sha256(x.numpy().tobytes()).hexdigest()]
        if isinstance(x, dict):
            return {str(k): encode(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [encode(v) for v in x]
        return x
    return encode(dict(layers=[vars(l) for l in pool.cache.layers],
                       pool={k: v for k, v in vars(pool).items() if k not in ['engine', 'cache', 'model', 'task']},
                       task=None if pool.task is None else vars(pool.task)))


def fixture(parent=160):
    pool = ProgressiveVersionedPool(Engine())
    pool.latest = parent - 1
    lease = pool.begin(torch.ones(1), {'frame_idx': torch.tensor([[parent]])}, parent)
    pool.publish_provisional(parent)
    return pool, lease


def completed(pool, part):
    # Simulate only the completion ledger. Real segment isolation is GPU-tested.
    t = pool.task
    assert t.next_part == part
    for j in range(6 * part, 6 * (part + 1)):
        layer = pool.cache.layers[j]
        t.corrections[j] = torch.full_like(layer.kv[:, :, :, layer.L:], 100000 + j)
        t.old.pop(j, None)
        t.written[j] = None
    t.next_part += 1
    pool.account()


def main():
    guards, checks = [], []
    def reject(name, pool, fn):
        before = signature(pool)
        try:
            fn()
        except RuntimeError as e:
            guards.append(dict(name=name, error=str(e)))
        else:
            raise AssertionError('Accepted invalid operation: ' + name)
        assert signature(pool) == before, ('rejection_mutated_state', name)

    assert not torch.cuda.is_initialized()
    with patch('torch.cuda.current_stream', return_value=SimpleNamespace(cuda_stream=20)):
        pool, lease = fixture()
        reject('unfinished', pool, lambda: pool.retire_group(lease, 160, 0))
        reject('atomic_bypass', pool, lambda: pool.commit(lease, 160))
        reject('foreign_lease', pool, lambda: pool.retire_group((lease[0], lease[1] + 1), 160, 0))
        completed(pool, 0)
        reject('wrong_order', pool, lambda: pool.retire_group(lease, 160, 1))
        reject('wrong_boundary', pool, lambda: pool.retire_group(lease, 161, 0))
        last = 5
        value = pool.task.corrections.pop(last)
        reject('missing_last_copy', pool, lambda: pool.retire_group(lease, 160, 0))
        pool.task.corrections[last] = value.to(torch.float64)
        reject('last_copy_layout', pool, lambda: pool.retire_group(lease, 160, 0))
        pool.task.corrections[last] = value
        slot = slot_for(pool.cache.layers[last], 160)
        pool.owners[last][slot] = 176
        reject('last_owner_superseded', pool, lambda: pool.retire_group(lease, 160, 0))
        pool.owners[last][slot] = 160
        before = [l.kv.clone() for l in pool.cache.layers]
        expected = [x.clone() for x in before]
        for j in range(6):
            lo = slot_for(pool.cache.layers[j], 160) * 2
            expected[j][:, :, :, lo:lo + 2] = 100000 + j
        pool.retire_group(lease, 160, 0)
        assert all(torch.equal(l.kv, e) for l, e in zip(pool.cache.layers, expected))
        assert not pool.task.corrections and pool.task.retired_parts == 1
        reject('duplicate', pool, lambda: pool.retire_group(lease, 160, 0))
        visible = [l.kv.clone() for l in pool.cache.layers]
        pool.cancel(lease)
        assert all(torch.equal(l.kv, e) for l, e in zip(pool.cache.layers, visible))
        assert pool.events[-1]['visible_prefix_groups'] == 1
        reject('cancelled', pool, lambda: pool.retire_group(lease, 160, 1))
        checks += ['only_completed_group_parent_slots_changed', 'private_copies_released', 'partial_cancel_preserves_visible_prefix']

        # Parent165 is not a global write. The future168 global write must keep
        # its old ceil bucket for the still-uncomputed layers19 and23.
        pool, lease = fixture(165)
        global_before = {j: l.kv.clone() for j, l in enumerate(pool.cache.layers) if l.pinned_dilation == 8}
        for part in range(4):
            frame = 165 + part
            if part:
                pool.publish_provisional(frame)
            if part == 3:
                for j in [19, 23]:
                    l = pool.cache.layers[j]
                    s = slot_for(l, frame)
                    assert s == slot_for(l, 165) and s in pool.task.old[j]
                    assert torch.equal(pool.task.old[j][s], global_before[j][:, :, :, s * 2:(s + 1) * 2])
                checks.append('global_nonwrite_ceil_backup_retained')
            completed(pool, part)
            global_now = {j: l.kv.clone() for j, l in enumerate(pool.cache.layers) if l.pinned_dilation == 8}
            pool.retire_group(lease, frame, part)
            assert all(torch.equal(pool.cache.layers[j].kv, v) for j, v in global_now.items())
            assert pool.task is None or not pool.task.corrections
        assert pool.task is None and pool.retired_groups == 4
        assert pool.max_correction_bytes == 6 * tensor_bytes(torch.empty(2, 1, 1, 2, 1))
        reject('completed_lease', pool, lambda: pool.retire_group(lease, 168, 3))
        checks += ['global_nonwrite_corrections_not_published', 'four_groups_drain', 'one_group_correction_highwater']

        pool, lease = fixture()
        pool.reset()
        reject('reset_epoch', pool, lambda: pool.retire_group(lease, 160, 0))
        assert pool.epoch == 1 and pool.latest == -1 and pool.engine.resets == 1
        checks.append('reset_clears_state_and_epoch')
    assert not torch.cuda.is_initialized()
    sources = {n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
               for n in ['waypoint_progressive_pool_20.py', 'check_waypoint_progressive_pool_20.py',
                         'waypoint_masked_pool_04.py', 'waypoint_versioned_pool_03.py']}
    print(json.dumps(dict(status='passed_CPU_progressive_lifecycle20', guards=guards, checks=checks,
                         sources=sources, CUDA_initialized=False,
                         scope='Tiny CPU tensors; completion injected; real model, GPU lifetime and speed not tested.'), indent=2))


if __name__ == '__main__':
    main()
