"""Execute pinned ring-placement and journal classes on CPU label tensors."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import torch


def extract(path, name, namespace):
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--old-journal', type=Path, required=True)
    ap.add_argument('--candidate', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    assert not torch.cuda.is_initialized()
    ns = {'NamedTuple': NamedTuple, 'torch': torch, 'FRAME_TOKENS': 405}
    extract(args.source / 'block_graph.py', 'KVPlan', ns)
    plan = extract(args.source / 'causal_model.py', 'plan_kv_write', ns)
    old_cls = extract(args.old_journal, 'CompactKVJournal', ns)
    new_cls = extract(args.candidate, 'BorrowedTailKVJournal', ns)
    block, capacity = 405, 8505

    def cache_new():
        return {'k': torch.full((1, capacity, 1, 1), -99, dtype=torch.int64),
                'v': torch.full((1, capacity, 1, 1), -99, dtype=torch.int64),
                'global_end_index': 0, 'local_end_index': 0,
                'ring_slot': None, 'ring_moved_to': None}

    def advance(c, pos):
        for phase in range(3):
            placement = plan(c, pos * block, block, block, capacity)
            marker = pos * 1000 + phase
            c['k'][:, placement.start:placement.end].fill_(marker)
            c['v'][:, placement.start:placement.end].fill_(-marker)
            # Also challenge the sink-K snapshot, which must remain private.
            c['k'][:, :block].fill_(10_000_000 + marker)

    def clone(c):
        return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in c.items()}

    def equal(a, b):
        return a.keys() == b.keys() and all(torch.equal(v, b[k]) if isinstance(v, torch.Tensor)
                                           else v == b[k] for k, v in a.items())

    results = []
    wrong_order_failures = 0
    for parent in range(32, 51):
        for pattern in ('one_pending', 'two_pending', 'accept_first_reject_next_two'):
            initial = cache_new()
            for i in range(parent + 1):
                advance(initial, i)
            final_states = {}
            metrics = {}
            for strategy in ('private', 'borrowed', 'wrong_restore_order'):
                c = clone(initial)
                window = SimpleNamespace(vperm=True, valid=True)
                gen = SimpleNamespace(_windows={id(c['k']): window})
                count = 1 if pattern == 'one_pending' else 3 if pattern.startswith('accept_') else 2
                reference = clone(c)
                journals = []
                peak = 0
                for offset in range(1, count + 1):
                    j = (old_cls if strategy == 'private' else new_cls)(gen, [c])
                    journals.append(j)
                    advance(c, parent + offset)
                    if pattern.startswith('accept_') and offset == 1:
                        reference = clone(c)
                        journals.pop(0)
                    peak = max(peak, sum(x.bytes for x in journals))
                for j in reversed(journals):
                    if strategy == 'wrong_restore_order':
                        for target, saved in j.records:
                            target.copy_(saved)
                    j.restore()
                exact = equal(c, reference)
                if strategy == 'wrong_restore_order':
                    assert not exact, (parent, pattern)
                    wrong_order_failures += 1
                else:
                    assert exact, (strategy, parent, pattern)
                final_states[strategy] = clone(c)
                metrics[strategy] = {'exact': exact, 'owned_label_peak_bytes': peak}
            assert equal(final_states['private'], final_states['borrowed'])
            results.append({'parent': parent, 'initial_ring_slot': initial['ring_slot'],
                            'pattern': pattern, 'strategies': metrics})

    # A borrowed location can be overwritten outside the bounded contract.
    c = cache_new()
    for i in range(33):
        advance(c, i)
    gen = SimpleNamespace(_windows={id(c['k']): SimpleNamespace(vperm=True, valid=True)})
    j = new_cls(gen, [c])
    for i in range(33, 53):
        advance(c, i)
    try:
        j.restore()
    except AssertionError:
        overlong_rejected = True
    else:
        raise AssertionError('Unbounded borrowed lifetime was accepted')
    assert len({x['initial_ring_slot'] for x in results}) == 19
    assert len(results) == wrong_order_failures == 57
    assert not torch.cuda.is_initialized()
    result = {'schema': 'matrix_borrowed_tail_cpu/v1', 'status': 'passed',
              'cases': len(results), 'strategies_per_case': 3,
              'ring_phases_covered': 19, 'wrong_restore_order_failures': wrong_order_failures,
              'overlong_lifetime_rejected': overlong_rejected,
              'actual_token_block': block, 'actual_capacity': capacity,
              'tensor_scope': 'CPU int64 labels, reduced head width; real placement and journal control flow, no neural computation.',
              'matrix_BF16_payload_prediction': {
                  'layers': 30, 'heads': 24, 'head_dim': 128, 'bytes_per_element': 2,
                  'saved_private_bytes_per_journal': 2 * block * 24 * 128 * 2 * 30,
                  'saved_private_bytes_at_two_live_journals': 2 * 2 * block * 24 * 128 * 2 * 30,
                  'scope': 'Removed tail clones only; not measured allocator or FPS benefit.'},
              'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [args.source / 'causal_model.py', args.source / 'block_graph.py',
                                          args.old_journal, args.candidate]},
              'rows': results}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    assert not args.out.exists()
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
