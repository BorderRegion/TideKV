"""Reuse audited endpoint accounting; separate layout from external TF effects."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
from analyze_external_realtime_95 import summarize


def analyze(state,path):
    assert state['ring_static_qualification']['passed']
    out=summarize(state,path)
    out['schema']='external95_ring_live_summary/v1'
    out['layout_analyzer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out['ring_static_qualification']=state['ring_static_qualification']
    out['comparisons']={}
    for arm in out['arms'].values():
        arm.pop('phase_breakdown',None)
        arm['cycle_scope']='Each chunk has fullclean; all final maintenance/drain included. No P4 phases in this batch.'
    for name,left,right,credit in [
        ('layout_native','native_four','native_four_ring','Common circularV movement optimization under native4steps'),
        ('layout_external','external_tf','external_tf_ring','Common circularV movement optimization on independent externalTF'),
        ('external_effect','native_four','external_tf','External adaptive denoising, not TideKV'),
        ('combined_vs_native','native_four','external_tf_ring','External adaptive denoising plus common Vlayout optimization; notROBexclusive')]:
        pairs=[]
        for i in range(1,4):
            a=next(r for r in state['runs'] if r['round']==i and r['arm']==left)
            b=next(r for r in state['runs'] if r['round']==i and r['arm']==right)
            if not a['timing_eligible'] or not b['timing_eligible']:continue
            def cycle(r):return sum(c['frames'] for c in r['chunks'] if c['input'] is not None)/((r['drained_ns']-r['input_origin_ns'])/1e9)
            pairs.append(dict(round=i,window_FPS_change_percent=100*(b['service_fps']/a['service_fps']-1),
                complete_cycle_FPS_change_percent=100*(cycle(b)/cycle(a)-1),
                P95_hostgap_change_percent=100*(b['release_gap_ms']['p95']/a['release_gap_ms']['p95']-1),
                GPUallocated_GiB_change=(b['peak_allocated_bytes']-a['peak_allocated_bytes'])/2**30,
                response_late_count_change=b['response_misses']-a['response_misses']))
        out['comparisons'][name]=dict(baseline=left,method=right,attribution=credit,pairs=pairs,
            medians={k:statistics.median(x[k] for x in pairs) for k in pairs[0] if k!='round'} if pairs else {})
    out['new_ROB_increment_claim']=False
    out['quality_scope']='Exact paired static output/policy qualification supports representation equivalence; live arrivals differ by runtime speed. Absolute externalTFquality unassessed, no humanQ transfer.'
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=analyze(json.loads(a.input.read_text()),a.input)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(all_timing_rounds_complete=result['all_timing_rounds_complete'],comparisons=result['comparisons']),indent=2))
