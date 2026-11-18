"""Summarize a finite network-pair diagnostic without application claims.

R56 completed its frozen core but inherited ShortChunk.init's incompatible
post-rollout report. Keep that failure visible; validate the saved core
instead of rerunning GPU work or changing the original status artifact.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def analyze(state):
    postprocess_failed = False
    if state['status'] != 'completed_shared_pair':
        error = state.get('error', '')
        assert state['status'] == 'failed', state['status']
        assert 'probe_lingbot_short_chunk_01.py\", line 97, in init' in error
        assert error.rstrip().endswith("KeyError: 'rng_before'")
        assert state['active_phase'] == 'network_cost'
        # ShortChunk calls rollout three times; this probe deliberately
        # returns the first result for later trials. They are not replicates.
        assert len(state['rollouts']) == 3
        assert all(r == state['runs'][0] for r in state['rollouts'])
        postprocess_failed = True
    assert len(state['runs'])==1 and state['dependency_qualified']
    row=state['runs'][0]
    assert len(row['bootstrap'])==6 and len(row['cost_pairs'])==6
    q=row['qualifications']
    assert q['eager_serial']['all_equal'] and q['eager_interleaved']['all_equal']
    assert q['compiled_serial']['all_equal']
    indexed={(x['round'],x['arm']):x for x in row['cost_pairs']}
    assert len(indexed)==6
    expected=[(i,arm) for i,order in enumerate(state['protocol']['cost_orders']) for arm in order]
    assert [(x['round'],x['arm']) for x in row['cost_pairs']] == expected
    for x in row['cost_pairs']:
        assert x['eligible'] == (x['new_graphs']==0 and x['new_kernels']==0 and
            all(d['forbidden_bench_calls']==0 for d in x['attention_delta']))
    assert q['compiled_batched']['finite'] and q['compiled_batched']['all_layer_metadata_equal']
    pairs=[]
    for rnd in range(3):
        a=indexed[rnd,'compiled_batched'];b=indexed[rnd,'compiled_serial']
        item=dict(round=rnd,eligible=a['eligible'] and b['eligible'],
            serial_wall_ms=b['host_wall_ms'],batched_wall_ms=a['host_wall_ms'],
            serial_stream_ms=b['stream_interval_ms'],batched_stream_ms=a['stream_interval_ms'],
            allocated_peak_difference_MiB=(a['peak_allocated_bytes']-b['peak_allocated_bytes'])/2**20)
        if item['eligible']:
            item.update(wall_time_change_percent=100*(a['host_wall_ms']/b['host_wall_ms']-1),
                        stream_time_change_percent=100*(a['stream_interval_ms']/b['stream_interval_ms']-1))
        pairs.append(item)
    valid=[p for p in pairs if p['eligible']]
    return dict(schema='external95_shared_pair_analysis/v2',dependency_qualified=True,
        original_status=state['status'], postprocess_failed=postprocess_failed,
        core_experiment_complete=True, original_error=state.get('error'),
        protocol_sha256=state['protocol_sha256'],
        eager_batch_exact=q['eager_batched']['all_equal'],
        eager_split_exact=q.get('eager_split',{}).get('all_equal'),
        compiled_batch_exact=q['compiled_batched']['all_equal'],
        compiled_batch_max_relative_RMS=q['compiled_batched']['max_relative_RMS'],
        compiled_flow_differences=q['compiled_batched']['flows'],
        paired_costs=pairs,valid_pairs=len(valid),
        paired_median_wall_time_change_percent=statistics.median([p['wall_time_change_percent'] for p in valid]) if valid else None,
        paired_median_stream_time_change_percent=statistics.median([p['stream_time_change_percent'] for p in valid]) if valid else None,
        medians={arm:{metric:statistics.median([x[metric] for x in row['cost_pairs'] if x['arm']==arm and x['eligible']])
            for metric in ['host_wall_ms','stream_interval_ms','peak_allocated_bytes']}
            for arm in ['compiled_serial','compiled_batched']
            if any(x['arm']==arm and x['eligible'] for x in row['cost_pairs'])},
        scopes=['One fixed actual parent5/child6, different supplied camera conditions.',
                'Network pair only. No encoder, decoder, independent input latency, full applicationFPS or human-Q claim.',
                'Host full-state snapshots restore inputs outside every timed interval; not an application offload method.',
                'Same-operation eager dependency proof is separate from compiled arithmetic numerical differences.',
                'No rollback qualification under the merged schedule. All applicable baselines must share this common optimization.',
                'Three technical paired samples, not an estimated distribution across scenes or an author runtime reproduction.'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    raw=a.input.read_bytes();result=analyze(json.loads(raw));result['source_sha256']=hashlib.sha256(raw).hexdigest()
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['dependency_qualified','eager_batch_exact','compiled_batch_exact',
        'compiled_batch_max_relative_RMS','valid_pairs','paired_median_wall_time_change_percent']}))
