"""Execute pinned upsert/reset bodies with a small integer-buffer emulator.

This tests source index/visibility semantics without installing Torch locally.
It does not qualify Torch operations, compiled graphs, GPU numerics or speed.
"""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from waypoint_packed_attention_index_16 import (
    packed_token_indices, steady_token_count, validate_selected,
)

SOURCE_SHA = 'dc071f2cb082a3c7ba8a0881d2150892eabc0e6fc02bc70a77ddd14201205a28'
SOURCE = Path(__file__).parent / 'Waypoint_Official_Source_01/src/model/kv_cache.py'


def value(x):
    return x.v if isinstance(x, Scalar) else x


class Scalar:
    def __init__(self, v): self.v = v
    def __add__(self, x): return Scalar(self.v + value(x))
    def __floordiv__(self, x): return Scalar(self.v // value(x))
    def __mod__(self, x): return Scalar(self.v % value(x))
    def __mul__(self, x): return Scalar(self.v * value(x))
    def __eq__(self, x): return Scalar(self.v == value(x))
    def __invert__(self):
        assert type(self.v) is bool
        return Scalar(not self.v)
    def __bool__(self): return bool(self.v)
    def remainder(self, x): return self % x


class Vec:
    def __init__(self, items=None, *, backing=None, indices=None):
        self.backing = list(items) if backing is None else backing
        self.indices = list(range(len(self.backing))) if indices is None else list(indices)
    @property
    def vals(self): return [self.backing[i] for i in self.indices]
    def __getitem__(self, key):
        if isinstance(key, slice): selected = self.indices[key]
        elif isinstance(key, Vec): selected = [self.indices[value(i)] for i in key.vals]
        else: return Scalar(self.backing[self.indices[value(key)]])
        return Vec(backing=self.backing, indices=selected)
    def __setitem__(self, key, other):
        view = self[key]
        if not isinstance(view, Vec):
            self.backing[self.indices[value(key)]] = value(other)
        elif isinstance(other, Vec): view.copy_(other)
        else: view.fill_(value(other))
    def __add__(self, x): return Vec(i + value(x) for i in self.vals)
    def __and__(self, x):
        other = x.vals if isinstance(x, Vec) else [value(x)] * len(self.indices)
        return Vec(bool(a) and bool(b) for a, b in zip(self.vals, other, strict=True))
    def copy_(self, other):
        for i, v in zip(self.indices, other.vals, strict=True): self.backing[i] = v
        return self
    def fill_(self, v):
        for i in self.indices: self.backing[i] = v
        return self
    def zero_(self): return self.fill_(False)


class KV:
    def __init__(self, capacity): self.data = [(0, 0)] * capacity
    def index_copy_(self, dim, indices, payload):
        assert dim == 3
        for i, v in zip(indices.vals, payload, strict=True): self.data[i] = v
        return self
    def unbind(self, dim):
        assert dim == 0
        return [p[0] for p in self.data], [p[1] for p in self.data]
    def zero_(self):
        self.data[:] = [(0, 0)] * len(self.data)
        return self


class Position:
    def __init__(self, frame): self.frame = frame
    def __getitem__(self, key):
        assert key == (0, 0)
        return Scalar(self.frame)


def source_methods():
    data = SOURCE.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SOURCE_SHA
    module = ast.parse(data)
    layer = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == 'LayerKVCache')
    nodes = [n for n in layer.body if isinstance(n, ast.FunctionDef) and n.name in ['upsert', 'reset']]
    namespace = dict(Tensor=object, TensorDict=dict,
        torch=SimpleNamespace(compiler=SimpleNamespace(is_compiling=lambda: True),
                              where=lambda condition, yes, no: yes if bool(condition) else no),
        make_block_mask=lambda T, L, written: tuple(written.vals))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace['upsert'], namespace['reset']


def make_layer(history_frames, dilation, tpf=4):
    L = history_frames * tpf
    return SimpleNamespace(tpf=tpf, L=L, capacity=L + tpf, pinned_dilation=dilation,
        num_buckets=history_frames // dilation, kv=KV(L + tpf),
        written=Vec([False] * L + [True] * tpf), _mask_written=Vec([False] * (L + tpf)),
        frame_offsets=Vec(range(tpf)), current_idx=Vec(range(L, L + tpf)))


def main():
    upsert, reset = source_methods()
    counts = Counter(); witnesses = {}
    for history, dilation in [(16, 1), (128, 8)]:
        for policy in ['full', 'P4']:
            layer = make_layer(history, dilation)
            for epoch in range(2):
                reset(layer)
                owners = [None] * 16
                expected_payload = [None] * 16
                assert layer.written.vals == [False] * layer.L + [True] * layer.tpf
                counts['resets'] += 1
                for frame in range(260):
                    slot = ((frame + dilation - 1) // dilation) % 16
                    write_step = frame % dilation == 0
                    stages = [(i, True) for i in range(4)]
                    if policy == 'full' or frame % 4 == 0: stages.append((4, False))
                    for stage, frozen in stages:
                        payload = [(('K', epoch, frame, stage, i), ('V', epoch, frame, stage, i))
                                   for i in range(layer.tpf)]
                        before = list(layer.kv.data[:layer.L])
                        expected_mask = []
                        expected_values = []
                        for physical in range(history):
                            visible = physical < 16 and owners[physical] is not None
                            visible = visible and not (write_step and physical == slot)
                            expected_mask.extend([visible] * layer.tpf)
                            if visible: expected_values.extend(expected_payload[physical])
                        expected_mask.extend([True] * layer.tpf)
                        expected_values.extend(payload)
                        k, v, mask_tuple = upsert(layer, payload, {'f_pos': Position(frame)}, frozen)
                        mask = list(mask_tuple)
                        assert mask == expected_mask
                        indices = packed_token_indices(mask, block_size=2)
                        validate_selected(mask, indices)
                        actual_values = [(k[i], v[i]) for i in indices]
                        assert actual_values == expected_values
                        if frozen: assert layer.kv.data[:layer.L] == before
                        elif write_step:
                            owners[slot] = frame
                            expected_payload[slot] = payload
                        if frame >= 136:
                            validate_selected(mask, indices,
                                steady_token_count(layer.capacity, layer.tpf, frame % 8 == 0))
                            counts['steady_source_calls'] += 1
                        if history == 128 and frame == 125 and stage == 0:
                            assert not write_step and all(mask[:layer.tpf])
                            witnesses['global_nonwrite125_keeps_ceil_bucket0'] = True
                        if history == 128 and frame == 128 and stage == 0:
                            assert write_step and not any(mask[:layer.tpf])
                            witnesses['global_write128_excludes_bucket0'] = True
                        counts['source_upsert_calls'] += 1
                        counts['frozen_calls' if frozen else 'clean_calls'] += 1
                    if policy == 'P4' and frame % 4 and write_step:
                        indices = list(range(slot * layer.tpf, (slot + 1) * layer.tpf))
                        for j, p in zip(indices, payload, strict=True): layer.kv.data[j] = p
                        layer.written[Vec(indices)] = True
                        owners[slot] = frame; expected_payload[slot] = payload
                        counts['provisional_publications'] += 1

    # Actual token/block dimensions, every ring slot and both global phases.
    for history, dilation in [(16, 1), (128, 8)]:
        for frame in range(136, 264):
            slot = ((frame + dilation - 1) // dilation) % 16
            mask = [False] * ((history + 1) * 512)
            for s in list(range(16)) + [history]:
                if s != history and frame % dilation == 0 and s == slot: continue
                mask[s * 512:(s + 1) * 512] = [True] * 512
            selected = packed_token_indices(mask, 128)
            validate_selected(mask, selected, steady_token_count(len(mask), 512, frame % 8 == 0))
            counts['native_dimension_masks'] += 1
            if history == 128 and frame == 137:
                witness_mask = mask; witness_indices = selected

    rejected = []
    def reject(name, fn):
        try: fn()
        except (ValueError, TypeError): rejected.append(name)
        else: raise AssertionError('Counterexample unexpectedly accepted: ' + name)
    reject('drop_nonwrite_bucket', lambda: validate_selected(witness_mask, witness_indices[512:]))
    reject('read_physical_empty_slot', lambda: validate_selected(witness_mask, witness_indices + [32 * 512]))
    reject('duplicate_tail', lambda: validate_selected(witness_mask, witness_indices + witness_indices[-512:]))
    reject('reverse_visible_order', lambda: validate_selected(witness_mask, list(reversed(witness_indices))))
    reject('partial_sparse_block', lambda: packed_token_indices([True, False], 2))
    reject('unknown_layout', lambda: steady_token_count(100, 4, True))
    reject('nonboolean_host_phase', lambda: steady_token_count(68, 4, 1))
    reject('premature_steady_activation', lambda: validate_selected([False] * 64 + [True] * 4,
        list(range(64, 68)), steady_token_count(68, 4, True)))
    assert all(witnesses.values()) and len(witnesses) == 2
    print(json.dumps(dict(status='passed_CPU_source_index_contract', source_sha256=SOURCE_SHA,
        counts=dict(counts), witnesses=witnesses, rejected_counterexamples=rejected,
        scope='Original pinned upsert/reset bodies executed with integer-buffer emulation; not Torch/CUDA numerical or performance qualification.')))


if __name__ == '__main__': main()
