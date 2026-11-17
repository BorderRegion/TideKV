"""Recompute matched-work cost, verifying each replay against recorded inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def analyze(x, traces):
    assert x['status'] == 'completed_fresh_replay' and x['warmup_qualification_passed']
    trace_by_id = {t['id']: t for t in traces['traces']}
    expected = {(rnd,task['trace'],task['arm']) for rnd,order in enumerate(x['protocol']['round_orders']) for task in order}
    observed = set()
    references = {}
    rows = []
    excluded = []
    for r in x['runs']:
        key = (r['round'],r['trace'],r['arm'])
        assert key not in observed
        observed.add(key)
        t = trace_by_id[r['trace']]
        attempts = r['attempts']
        logical = [{k:a[k] for k in ['index','attempt','rejected','input_id','yaw_radians']} for a in attempts]
        assert logical == t['attempts']
        assert [a['policy'] for a in attempts] == t['expected_attempt_policies']
        accepted = [a for a in attempts if not a['rejected']]
        rejected = [a for a in attempts if a['rejected']]
        assert [dict(index=a['index'],sha256=a['sha256'],policy=a['policy']) for a in accepted] == t['expected_accepted']
        assert r['rng_after'] == t['rng_after'] and r['accepted_TF_rows'] == traces['warmup_chunks'] + len(accepted)
        signature = dict(outputs=[(a['sha256'],a['policy']) for a in attempts],rng=r['rng_after'],state=r['state_hashes'])
        if r['trace'] not in references:
            assert r['round'] == 0 and r['arm'] == 'row'
            references[r['trace']] = signature
        assert signature == references[r['trace']]
        for a in attempts:
            assert r['start_ns'] <= a['cpu_ready_ns'] <= r['drained_ns']
            if a['rejected']:
                assert a['cpu_ready_ns'] <= a['recovery_finished_ns'] <= r['drained_ns']
            else:
                assert a['cpu_ready_ns'] <= a['released_ns'] <= r['drained_ns']
            assert all(math.isfinite(v) and v >= 0 for v in a['stream_interval_ms'].values())
        elapsed = (r['drained_ns']-r['start_ns'])/1e6
        frames = sum(a['frames'] for a in accepted)
        fps = frames/(elapsed/1000.)
        assert math.isclose(elapsed,r['complete_cost_ms'],abs_tol=1e-10)
        assert math.isclose(fps,r['fixed_work_service_fps'],abs_tol=1e-10)
        assert frames == r['accepted_frames'] and len(accepted) == r['accepted_chunks'] and len(rejected) == r['rejected_attempts']
        eligible = r['round'] > 0 and r['window_new_torch_graphs'] == 0 and r['window_new_triton_kernels'] == 0 and all(d['forbidden_bench_calls'] == 0 for d in r['window_attention_delta'])
        assert eligible == r['timing_eligible']
        row = dict(round=r['round'],trace=r['trace'],arm=r['arm'],timing_eligible=eligible,
                   complete_cost_ms=elapsed,fixed_work_service_fps=fps,accepted_frames=frames,
                   accepted_chunks=len(accepted),rejected_attempts=len(rejected),
                   private_snapshot_MiB=max(a['private_KV_copy_bytes']+a['auxiliary_snapshot_bytes'] for a in attempts)/2**20,
                   peak_allocated_GiB=r['peak_allocated_bytes']/2**30,
                   snapshot_KV_payload_GiB=sum(a['private_KV_copy_bytes'] for a in attempts)/2**30,
                   undo_KV_payload_GiB=sum(a.get('recovery_KV_copy_payload_bytes',0) for a in attempts)/2**30,
                   actual_model_calls=sum(sum(n>0 for n in a['policy']['active_tokens']) for a in attempts))
        for component in ['input','snapshot','generation','copy_wait','recovery','maintenance']:
            values = [a['stream_interval_ms'][component] for a in attempts if component in a['stream_interval_ms']]
            row[component+'_stream_mean_ms'] = statistics.mean(values) if values else None
            row[component+'_stream_total_ms'] = sum(values)
        rows.append(row)
        if r['round'] > 0 and not eligible:
            excluded.append(dict(round=r['round'],trace=r['trace'],arm=r['arm'],graphs=r['window_new_torch_graphs'],
                                 triton=r['window_new_triton_kernels'],attention=r['window_attention_delta']))
    assert observed == expected
    pairs = []
    for rnd in range(1,len(x['protocol']['round_orders'])):
        for trace in trace_by_id:
            by_arm = {r['arm']:r for r in rows if r['round']==rnd and r['trace']==trace}
            row,tide = by_arm['row'],by_arm['tide']
            assert all(row[k]==tide[k] for k in ['accepted_frames','accepted_chunks','rejected_attempts','actual_model_calls'])
            if not (row['timing_eligible'] and tide['timing_eligible']):
                continue
            pair = dict(round=rnd,trace=trace,accepted_chunks=row['accepted_chunks'],rejected_attempts=row['rejected_attempts'],
                        row_complete_cost_ms=row['complete_cost_ms'],tide_complete_cost_ms=tide['complete_cost_ms'],
                        saved_total_ms=row['complete_cost_ms']-tide['complete_cost_ms'],
                        fixed_work_FPS_change_pct=(tide['fixed_work_service_fps']/row['fixed_work_service_fps']-1)*100,
                        total_time_change_pct=(tide['complete_cost_ms']/row['complete_cost_ms']-1)*100,
                        allocated_change_MiB=(tide['peak_allocated_GiB']-row['peak_allocated_GiB'])*1024)
            for component in ['input','snapshot','generation','copy_wait','recovery','maintenance']:
                pair[component+'_saved_stream_ms'] = row[component+'_stream_total_ms']-tide[component+'_stream_total_ms']
            pairs.append(pair)
    values=[p['fixed_work_FPS_change_pct'] for p in pairs]
    return dict(schema='external95_fresh_replay_analysis/v1',status='complete_analysis',
                qualification='Source accepted RGB, every attempt policy, RNG, and cross-implementation accepted/rejected RGB and full final state independently rechecked.',
                scope='All unique observed R42 cancellation traces; fixed-work execution cost only. No new actual-arrival response, display, absoluteQ or population-level claim.',
                valid_pairs=len(pairs),positive_pairs=sum(v>0 for v in values),
                median_fixed_work_FPS_change_pct=statistics.median(values) if values else None,
                range_fixed_work_FPS_change_pct=[min(values),max(values)] if values else None,
                rows=rows,pairs=pairs,excluded_runs=excluded,all_timing_windows_eligible=not excluded,
                protocol_sha256=x['protocol_sha256'],traces_sha256=x['traces_sha256'],source_sha256=x['source_sha256'])


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--traces',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    raw=args.source.read_bytes();traces=args.traces.read_bytes();x=json.loads(raw)
    assert hashlib.sha256(traces).hexdigest()==x['traces_sha256']
    result=analyze(x,json.loads(traces))
    result.update(raw_source=str(args.source),raw_source_sha256=hashlib.sha256(raw).hexdigest(),
                  analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    assert not args.output.exists()
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','pairs','source_sha256']},indent=2))
