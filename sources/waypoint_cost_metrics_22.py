"""CPU-only validation and complete-window metrics for the fixed cost trial."""
import hashlib
import json
from pathlib import Path
import statistics

ARMS = ('native_P4', 'atomic_P4', 'private_progressive_P4', 'progressive_P4')
INDICES = tuple(range(140, 204))
PARENTS = tuple(range(140, 204, 4))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def windows():
    out = []
    for episode in (466, 467):
        first = ARMS if episode == 466 else ARMS[::-1]
        for repeat, order in enumerate((first, first[::-1])):
            for arm in order:
                out.append(dict(ordinal=len(out), episode=episode, repeat=repeat, arm=arm))
    return out


def stats(values):
    a = sorted(values)
    assert a
    def q(f):
        x = (len(a) - 1) * f
        lo = int(x)
        hi = min(lo + 1, len(a) - 1)
        return a[lo] + (a[hi] - a[lo]) * (x - lo)
    return dict(n=len(a), mean=statistics.mean(a), median=q(.5), p95=q(.95),
                minimum=a[0], maximum=a[-1])


def identity(run):
    return dict(outputs=[{k: r[k] for k in ('index', 'buttons', 'mouse_dx',
        'rgb_sha256', 'latent_sha256', 'noise_sha256')} for r in run['rows']],
        final=run['final_state_signature'], events=run['events'])


def validate_window(run):
    arm = run['arm']
    assert arm in ARMS and run['new_graphs'] == 0
    assert run['tasks_drained'] and run['all_outputs_finite']
    assert run['final_frame_ts'] == 204 and run['final_latest'] == 203
    assert run['full_clean_equivalents'] == 16
    assert run['tasks_started'] == run['tasks_completed'] == 16
    assert run['private_tasks_created'] == (0 if arm == 'native_P4' else 16)
    rows = run['rows']
    assert [r['index'] for r in rows] == list(INDICES)
    assert sum(r['maintenance']['clean_units'] for r in rows) == 64
    for r in rows:
        p = r['index'] % 4 == 0
        expected = 4 * int(p) if arm in ('native_P4', 'private_progressive_P4') else 1
        assert r['maintenance']['clean_units'] == expected
        assert r['maintenance']['started'] == p
        assert r['maintenance']['completed'] == (p if arm == 'native_P4' else r['index'] % 4 == 3)
    events = [(e['event'], e['parent'], e['at'], e.get('part')) for e in run['events']]
    expected = [] if arm == 'native_P4' else (
        [('commit', p, p + 3, None) for p in PARENTS] if arm == 'atomic_P4' else
        [('retire_group', p, p + k, k) for p in PARENTS for k in range(4)])
    assert events == expected
    start, end = run['window_start_ns'], run['window_end_ns']
    hosts = [r['host_ns'] for r in rows]
    assert start < hosts[0] and all(a < b for a, b in zip(hosts, hosts[1:])) and hosts[-1] < end
    assert run['final_sync_inside_window'] is True
    elapsed = end - start
    # The first host timestamp is generation latency, not a steady batch gap.
    gaps = [b - a for a, b in zip(hosts, hosts[1:])]
    assert (hosts[0] - start) + sum(gaps) + (end - hosts[-1]) == elapsed
    return dict(ordinal=run['ordinal'], episode=run['episode'], repeat=run['repeat'], arm=arm,
        window_ms=elapsed / 1e6, mean_complete_block_ms=elapsed / 64e6,
        offline_service_fps=256e9 / elapsed,
        host_batch_gap_ms=stats([x / 1e6 for x in gaps]),
        first_host_latency_ms=(hosts[0] - start) / 1e6,
        final_host_to_drained_ms=(end - hosts[-1]) / 1e6,
        retained_diagnostic_GPU_bytes=run['retained_diagnostic_GPU_bytes'])


def validate_family(runs):
    assert len(runs) == 16
    metrics, refs, prefixes, inputs, rngs = [], {}, {}, {}, {}
    for run, expected in zip(runs, windows(), strict=True):
        assert {k: run[k] for k in expected} == expected
        metrics.append(validate_window(run))
        ep, arm = run['episode'], run['arm']
        key = ep, arm
        data = identity(run)
        if key in refs:
            assert data == refs[key], ('repeat_difference', key)
        else:
            refs[key] = data
        prefix = run['prefix_state_sha256']
        if ep in prefixes:
            assert prefix == prefixes[ep]
        prefixes[ep] = prefix
        sequence = [{k: r[k] for k in ('index', 'buttons', 'mouse_dx', 'noise_sha256')} for r in run['rows']]
        rng = {k: run['final_state_signature'][k] for k in ('cpu_rng', 'cuda_rng')}
        if ep in inputs:
            assert sequence == inputs[ep] and rng == rngs[ep]
        inputs[ep], rngs[ep] = sequence, rng
    for ep in (466, 467):
        assert refs[(ep, 'private_progressive_P4')] == refs[(ep, 'progressive_P4')]
    assert len({r['retained_diagnostic_GPU_bytes'] for r in runs}) == 1
    return metrics


def comparisons(metrics):
    index = {(r['episode'], r['repeat'], r['arm']): r for r in metrics}
    out = []
    for ep in (466, 467):
        for repeat in (0, 1):
            for reference in ('native_P4', 'atomic_P4', 'private_progressive_P4'):
                a, b = index[(ep, repeat, reference)], index[(ep, repeat, 'progressive_P4')]
                out.append(dict(episode=ep, repeat=repeat, reference=reference,
                    candidate='progressive_P4', reference_ordinal=a['ordinal'], candidate_ordinal=b['ordinal'],
                    offline_fps_gain_percent=100 * (a['window_ms'] / b['window_ms'] - 1),
                    mean_complete_block_ms_saved=a['mean_complete_block_ms'] - b['mean_complete_block_ms'],
                    host_gap_p95_reduction_percent=100 * (1 - b['host_batch_gap_ms']['p95'] / a['host_batch_gap_ms']['p95']),
                    host_gap_max_reduction_percent=100 * (1 - b['host_batch_gap_ms']['maximum'] / a['host_batch_gap_ms']['maximum'])))
    return out
