"""Recompute fixed common-runtime costs and keep semantic/timing gates distinct."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def percentile(values,p):
    a=sorted(values);position=(len(a)-1)*p/100
    lo=int(position);hi=min(lo+1,len(a)-1)
    return a[lo]+(a[hi]-a[lo])*(position-lo)


def signature(row):
    return dict(RGB=[x['RGB_sha256'] for x in row['chunks']],
        policy=[row['attempts'][x['accepted_attempt']]['policy'] for x in row['chunks']],RNG=row['rng_after'])


def analyze(s):
    assert s['status']=='completed_merged_cost'
    arms=s['protocol']['round_orders'][0]
    rows=s['runs'];assert len(rows)==4*len(arms)
    index={(r['round'],r['arm']):r for r in rows};assert len(index)==4*len(arms)
    assert [(r['round'],r['arm']) for r in rows]==[(i,a) for i,order in enumerate(s['protocol']['round_orders']) for a in order]
    for r in rows:
        assert len(r['chunks'])==16 and sum(c['frames'] for c in r['chunks'])==253
        assert r['steady_start_ns']==r['chunks'][7]['published_ns'] and r['steady_end_ns']==r['chunks'][15]['published_ns']
        assert r['merged_pairs']==(0 if r['arm']=='native_serial' else 15) and r['terminal_drains']==1
        assert len(r['attempts'])==(17 if '_cancel_' in r['arm'] else 16)
        for endpoint in ['full','steady']:
            d=r[endpoint+'_counters']
            expected=r['round']>0 and d['new_graphs']==d['new_kernels']==0 and all(a['forbidden_bench_calls']==0 for a in d['attention'])
            assert r[endpoint+'_timing_eligible']==expected
        full=253/((r['full_end_ns']-r['full_start_ns'])/1e9)
        steady=128/((r['steady_end_ns']-r['steady_start_ns'])/1e9)
        assert abs(full-r['full_episode_FPS'])<1e-9 and abs(steady-r['steady_publication_FPS'])<1e-9
    summaries={}
    for arm in arms:
        group=[index[i,arm] for i in range(1,4)]
        summary=dict(valid_full_windows=sum(r['full_timing_eligible'] for r in group),
            valid_steady_windows=sum(r['steady_timing_eligible'] for r in group),
            private_snapshot_MiB=statistics.median(r['peak_private_snapshot_bytes']/2**20 for r in group))
        for endpoint,metric in [('full','full_episode_FPS'),('steady','steady_publication_FPS')]:
            valid=[r for r in group if r[endpoint+'_timing_eligible']]
            summary[metric+'_median']=statistics.median(r[metric] for r in valid) if valid else None
            summary[endpoint+'_allocated_peak_MiB_median']=statistics.median(r[endpoint+'_peak_allocated_bytes']/2**20 for r in valid) if valid else None
        steady_valid=[r for r in group if r['steady_timing_eligible']]
        full_valid=[r for r in group if r['full_timing_eligible']]
        latencies=[a['admission_to_CPU_ms'] for r in steady_valid for a in r['attempts'] if a['accepted'] and a['index']>7]
        summary['accepted_call_to_CPU_ms_median']=statistics.median(latencies) if latencies else None
        summary['accepted_call_to_CPU_ms_min']=min(latencies) if latencies else None
        summary['publication_gap_P95_ms_median']=statistics.median(percentile([(b['published_ns']-a['published_ns'])/1e6 for a,b in zip(r['chunks'][7:15],r['chunks'][8:16])],95) for r in steady_valid) if steady_valid else None
        summary['terminal_drain_ms_median']=statistics.median(r['terminal_drain_ms'] for r in full_valid) if full_valid else None
        summary['mean_accepted_token_steps']=statistics.mean(a['policy']['mean_steps'] for r in group for a in r['attempts'] if a['accepted'] and a['index']>7)
        summary['mean_accepted_executed_steps']=statistics.mean(a['policy']['mean_executed_steps'] for r in group for a in r['attempts'] if a['accepted'] and a['index']>7)
        rejected=[a for r in steady_valid for a in r['attempts'] if not a['accepted']]
        if rejected:
            summary['reject_resolution_stream_ms_median']=statistics.median(a['CUDA_intervals_ms']['resolution'] for a in rejected)
            summary['reject_recovery_KV_copy_payload_values']=sorted({a['recovery_KV_copy_payload_bytes'] for a in rejected})
        summaries[arm]=summary
    comparisons=[]
    for method,baseline,require_equal_trace in [
        ('tide_tf_merged','row_tf_merged',True),('tide_tf_merged','tf_merged',True),
        ('row_tf_merged','tf_merged',True),('tide_cancel_tf_merged','row_cancel_tf_merged',True),
        ('tf_merged','native_merged',False),('native_merged','native_serial',False),
        ('prefix1_merged','native_merged',False)]:
        if method not in arms or baseline not in arms:continue
        pairs=[]
        for rnd in range(1,4):
            a,b=index[rnd,method],index[rnd,baseline]
            sa,sb=signature(a),signature(b)
            equality={k:sa[k]==sb[k] for k in sa}
            pair=dict(round=rnd,output_policy_RNG_equal=equality,
                full_allocated_peak_change_MiB=(a['full_peak_allocated_bytes']-b['full_peak_allocated_bytes'])/2**20,
                steady_allocated_peak_change_MiB=(a['steady_peak_allocated_bytes']-b['steady_peak_allocated_bytes'])/2**20,
                private_snapshot_change_MiB=(a['peak_private_snapshot_bytes']-b['peak_private_snapshot_bytes'])/2**20)
            for endpoint,metric in [('full','full_episode_FPS'),('steady','steady_publication_FPS')]:
                timing=a[endpoint+'_timing_eligible'] and b[endpoint+'_timing_eligible']
                pair[endpoint+'_timing_eligible']=timing
                pair[endpoint+'_same_work_eligible']=timing and (all(equality.values()) if require_equal_trace else True)
                pair[endpoint+'_FPS_change_percent']=100*(a[metric]/b[metric]-1) if timing else None
            pairs.append(pair)
        result=dict(method=method,baseline=baseline,matching_accepted_trace_required=require_equal_trace,pairs=pairs,
            capability_scope=('Both provide matched rollback' if baseline.startswith('row_') else
                              'Protection added to unprotectedTF' if baseline=='tf_merged' else
                              'Different algorithm or common execution comparison'))
        for endpoint in ['full','steady']:
            valid=[p for p in pairs if p[endpoint+'_same_work_eligible']]
            result[endpoint+'_eligible_pairs']=len(valid)
            result[endpoint+'_paired_median_FPS_change_percent']=statistics.median(p[endpoint+'_FPS_change_percent'] for p in valid) if valid else None
        comparisons.append(result)
    return dict(schema='external95_published_cost_analysis/v1',arms=summaries,comparisons=comparisons,
        formal_full_windows=sum(r['full_timing_eligible'] for r in rows),
        formal_steady_windows=sum(r['steady_timing_eligible'] for r in rows),
        scope=['Independent TF adaptation with common merged execution; local24history/FP8/Sage/lightVAE, not authorH100runtime.',
               'CPU publication capacity and prescribed rejection cost; no independent arrival, deadline-success or physical display claim.',
               'Admission-to-CPU may include queued parent clean; it is not measured real user input latency.',
               'Complete episode charges terminal clean; steady publication window contains equal clean/generate counts.',
               'R60 sample inspection is not humanQ. Different algorithms and serial/merged arithmetic need separate quality interpretation.',
               'Three technical pairs on one trajectory; no broad distribution or statistical significance claim.',
               'Same-read-set ordinary minimal backup can also omit dead KV. Large parent-host copies are absent from this cost run.'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    raw=a.input.read_bytes();s=json.loads(raw)
    assert (s['protocol']['window_frames'],s['protocol']['sink_frames'],s['protocol']['latent_frames_per_chunk'])==(18,6,4)
    result=analyze(s)
    result['raw_status_sha256']=hashlib.sha256(raw).hexdigest();result['protocol_sha256']=s['protocol_sha256']
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'formal_full_windows':result['formal_full_windows'],'formal_steady_windows':result['formal_steady_windows'],'comparisons':[{k:v for k,v in c.items() if k!='pairs'} for c in result['comparisons']]}))
