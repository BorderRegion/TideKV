"""Additional decomposition of the frozen R59 measurements, without new GPU work."""
import argparse
import hashlib
import json
import statistics as st
from pathlib import Path

from analyze_merged_cost_95 import analyze


def components(s):
    qualified=analyze(s)
    rows={(r['round'],r['arm']):r for r in s['runs'] if r['round']>0}
    result=dict(schema='external95_shared_cost_components/v1',arms={},comparisons=[])
    for arm in s['protocol']['round_orders'][0]:
        group=[rows[i,arm] for i in range(1,4)]
        full=[a for r in group for a in r['attempts'] if a['accepted']]
        steady=[a for a in full if a['index']>7]
        rejected=[a for r in group for a in r['attempts'] if not a['accepted']]
        out=dict(full_mean_accepted_steps=st.mean(a['policy']['mean_steps'] for a in full),
                 steady_mean_accepted_steps=st.mean(a['policy']['mean_steps'] for a in steady),
                 formal_accepted_chunks=len(full),formal_rejected_chunks=len(rejected))
        for label,items in [('accepted_steady',steady),('rejected',rejected)]:
            if items:
                out[label+'_CUDA_interval_medians_ms']={
                    key:st.median(a['CUDA_intervals_ms'][key] for a in items)
                    for key in items[0]['CUDA_intervals_ms']}
        result['arms'][arm]=out
    for comparison in qualified['comparisons']:
        method,baseline=comparison['method'],comparison['baseline']
        pairs=[]
        for gate in comparison['pairs']:
            a,b=rows[gate['round'],method],rows[gate['round'],baseline]
            row=dict(round=gate['round'])
            for endpoint in ['full','steady']:
                row[endpoint+'_eligible']=gate[endpoint+'_same_work_eligible']
                if row[endpoint+'_eligible']:
                    row[endpoint+'_allocated_saved_MiB']=(b[endpoint+'_peak_allocated_bytes']-a[endpoint+'_peak_allocated_bytes'])/2**20
                    row[endpoint+'_allocated_change_percent']=100*(a[endpoint+'_peak_allocated_bytes']/b[endpoint+'_peak_allocated_bytes']-1)
                    row[endpoint+'_wall_saved_ms']=((b[endpoint+'_end_ns']-b[endpoint+'_start_ns'])-(a[endpoint+'_end_ns']-a[endpoint+'_start_ns']))/1e6
            pairs.append(row)
        result['comparisons'].append(dict(method=method,baseline=baseline,pairs=pairs))
    a=qualified['arms']['tide_cancel_tf_merged'];b=qualified['arms']['row_cancel_tf_merged']
    result['reject_resolution_change_percent']=100*(a['reject_resolution_stream_ms_median']/b['reject_resolution_stream_ms_median']-1)
    result['private_protection_change_percent']=100*(a['private_snapshot_MiB']/b['private_snapshot_MiB']-1)
    result['scope']=[
        'CUDA intervals include host enqueue gaps; accepted generation includes lazy row KV snapshots.',
        'Admission can wait for preceding clean on the same CUDA stream; it is not independent user-input response.',
        'A prescribed full rejected candidate is counted as actual work; it is not a measured online rejection rate.',
        'Steady allocated reduction and full-episode peak are separate. The full peak is unchanged in the matched arms.',
        'No per-operation peak timestamp was saved; identical full peaks do not locate one particular allocation.',
        'Do not add medians of overlapping/differently sampled intervals to claim an exact total decomposition.'
    ]
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    raw=a.input.read_bytes();s=json.loads(raw)
    result=components(s);result['raw_status_sha256']=hashlib.sha256(raw).hexdigest()
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ['reject_resolution_change_percent','private_protection_change_percent']}))
