"""Recompute the frozen four-frame capacity experiment from its raw status JSON.

No GPU, model downloads, threshold search, or imputed quality labels.
Static producer capacity and normal checkpoint overhead only.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def percentile(values, q):
    values = sorted(values)
    x = (len(values) - 1) * q / 100
    lo, hi = int(x), min(int(x) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def summarize(values):
    return dict(median=statistics.median(values), minimum=min(values),
                maximum=max(values), p95=percentile(values, 95))


def analyze(raw):
    assert raw['status'] == 'completed_fourframe_capacity', raw['status']
    runs = raw['runs']
    assert len(runs) == 20
    protocol = raw['protocol']
    warm = protocol['warmup_chunks']
    assert warm == 8 and protocol['chunks_per_run'] == 16
    indexed = {}
    rejected = []
    output = dict(schema='external95_fourframe_capacity_analysis/v1',
                  raw_status=raw['status'], protocol_sha256=raw['protocol_sha256'],
                  human_quality_accepted=False, independent_inputs=False,
                  complete_author_runtime=False, arms={}, comparisons={})
    for run in runs:
        key = (run['round'], run['arm'])
        assert key not in indexed
        indexed[key] = run
        assert len(run['chunks']) == 16
        assert run['initial_noise_sha256'] == protocol['initial_noise_sha256']
        assert run['image_sha256'] == protocol['image_sha256']
        measured = run['chunks'][warm:]
        fps = sum(c['frames'] for c in measured) * 1e9 / (run['window_end_ns'] - run['window_start_ns'])
        assert abs(fps - run['complete_cycle_fps']) < 1e-10
        expected_valid = (run['round'] > 0 and run['window_new_torch_graphs'] == 0
            and run['window_new_triton_kernels'] == 0
            and all(x['forbidden_bench_calls'] == 0 for x in run['window_attention_delta']))
        assert run['timing_eligible'] == expected_valid
        if run['round'] > 0 and not expected_valid:
            rejected.append(dict(round=run['round'], arm=run['arm'],
                new_graphs=run['window_new_torch_graphs'],
                new_kernels=run['window_new_triton_kernels'],
                attention=run['window_attention_delta']))
    for arm in protocol['round_orders'][0]:
        eligible = [indexed[r, arm] for r in range(1, 4) if indexed[r, arm]['timing_eligible']]
        if not eligible:
            output['arms'][arm] = dict(valid_windows=0)
            continue
        chunks = [c for run in eligible for c in run['chunks'][warm:]]
        output['arms'][arm] = dict(valid_windows=len(eligible),
            complete_cycle_fps=summarize([x['complete_cycle_fps'] for x in eligible]),
            cycle_ms=summarize([x['cycle_ms'] for x in chunks]),
            generation_to_CPU_ms=summarize([x['generation_to_CPU_ms'] for x in chunks]),
            release_gap_ms=summarize([(b['released_ns']-a['released_ns'])/1e6
                for run in eligible for a,b in zip(run['chunks'][warm:-1],run['chunks'][warm+1:])]),
            allocated_peak_MiB=summarize([x['peak_allocated_bytes']/2**20 for x in eligible]),
            reserved_peak_MiB=summarize([x['peak_reserved_bytes']/2**20 for x in eligible]),
            private_snapshot_MiB=summarize([x['peak_private_snapshot_bytes']/2**20 for x in eligible]),
            mean_token_steps=statistics.mean([x['mean_token_steps'] for x in eligible]),
            mean_executed_token_steps=statistics.mean([x['mean_executed_token_steps'] for x in eligible]),
            CUDA_intervals_ms={k:summarize([x['CUDA_intervals_ms'][k] for x in chunks])
                for k in ['snapshot','generate','copy','clean']})
    for candidate, reference in [('tf','native4'),('prefix1','native4'),('tf','prefix1'),
                                 ('row_tf','tf'),('tide_tf','tf'),('tide_tf','row_tf')]:
        pairs = []
        for rnd in range(1,4):
            a,b = indexed[rnd,candidate],indexed[rnd,reference]
            equal = dict(RGB_all_chunks=all(x['sha256']==y['sha256'] for x,y in zip(a['chunks'],b['chunks'])),
                active_tokens_all_chunks=all(x['policy']['active_tokens']==y['policy']['active_tokens']
                    for x,y in zip(a['chunks'],b['chunks'])),
                RNG_before=a['rng_before']==b['rng_before'], RNG_after=a['rng_after']==b['rng_after'])
            pair = dict(round=rnd, eligible=a['timing_eligible'] and b['timing_eligible'], observed_equal=equal)
            if pair['eligible']:
                pair.update(fps_change_percent=100*(a['complete_cycle_fps']/b['complete_cycle_fps']-1),
                    allocated_peak_difference_MiB=(a['peak_allocated_bytes']-b['peak_allocated_bytes'])/2**20,
                    private_snapshot_change_percent=(100*(a['peak_private_snapshot_bytes']/b['peak_private_snapshot_bytes']-1)
                        if b['peak_private_snapshot_bytes'] else None))
            pairs.append(pair)
        valid = [x for x in pairs if x['eligible']]
        output['comparisons'][candidate+'_vs_'+reference] = dict(pairs=pairs,
            paired_fps_change_percent=summarize([x['fps_change_percent'] for x in valid]) if valid else None,
            protected_execution_outputs_matched=(all(x['observed_equal']['RGB_all_chunks'] and
                x['observed_equal']['active_tokens_all_chunks'] for x in valid) if valid else None))
    output['invalid_formal_windows'] = rejected
    output['valid_formal_windows'] = sum(x['timing_eligible'] for x in runs)
    output['scope'] = [
        '253 RGB frames/run, static camera; final 128 frames timed, final clean drained.',
        'No cancellation, independently arriving input, physical display, or new human acceptance.',
        'CUDA intervals include host enqueue gaps and are not pure GPU kernel durations.',
        'Three technical rounds in one process, one scene/seed; not generalization confidence intervals.',
        'Same-function protection comparisons are distinct from externally published TF policy versus native.',
        'Shared clean/next-first merge remains absent; no complete author runtime replication claim.',
        'No current RGB/hash match implies unrecorded full-state equivalence; R53 qualifies same-parent recovery separately.',
    ]
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    payload = a.input.read_bytes()
    result = analyze(json.loads(payload))
    result['raw_sha256'] = hashlib.sha256(payload).hexdigest()
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'valid_formal_windows':result['valid_formal_windows'],
        'arms':{k:v.get('complete_cycle_fps') for k,v in result['arms'].items()}},ensure_ascii=False))
