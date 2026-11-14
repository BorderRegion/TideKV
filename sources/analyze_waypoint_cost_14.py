"""Disjoint host accounting and separately reported stream-event intervals."""
import hashlib
import json
from pathlib import Path
import statistics

R=Path('/home/ws/work/kv_video_exp');B=R/'runs/waypoint_cost_14';O=R/'reports/Waypoint_Cost_14'
PROTOCOL_SHA='842dc454f8b8c560fb3e3fe440184f15a8070da3b19e9a8792e6869112a79e59'
STAGES=['prepare','denoise','finite','decode','host_copy','maintenance']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def describe(xs):return dict(count=len(xs),mean=statistics.mean(xs),min=min(xs),max=max(xs))


def metric(d):
    assert d['new_graphs']==0 and d['tasks_drained'] and d['private_tasks_created']==0 and d['same_engine_reference_equal']
    assert d['protocol_sha256']==PROTOCOL_SHA and d['final_frame_ts']==153
    rows=d['rows'];assert [r['index'] for r in rows]==list(range(137,153))
    assert d['window_start_ns']<=rows[0]['start_ns'] and rows[-1]['end_ns']<=d['window_end_ns']
    for r in rows:
        assert r['start_ns']<=r['host_ns']<=r['sync_end_ns']<=r['end_ns']
        assert r['maintenance']['parts']==(4 if r['index']%4==0 else 0)
    assert all(a['end_ns']<=b['start_ns'] for a,b in zip(rows,rows[1:]))
    wall=d['window_end_ns']-d['window_start_ns'];active=sum(r['end_ns']-r['start_ns'] for r in rows)
    gap=sum(b['start_ns']-a['end_ns'] for a,b in zip(rows,rows[1:]))
    edges=rows[0]['start_ns']-d['window_start_ns']+d['window_end_ns']-rows[-1]['end_ns']
    assert active+gap+edges==wall
    out=dict(ordinal=d['ordinal'],round=d['round'],mode=d['mode'],blocks=16,window_ms=wall/1e6,
        full_window_fps=64e9/wall,full_window_ms_per_block=wall/16e6,
        host_generation_ms=describe([(r['host_ns']-r['start_ns'])/1e6 for r in rows]),
        host_maintenance_ms={str(k):describe([(r['sync_end_ns']-r['host_ns'])/1e6 for r in rows if r['maintenance']['parts']==k]) for k in [0,4]},
        host_post_journal_ms=describe([(r['end_ns']-r['sync_end_ns'])/1e6 for r in rows]),
        gap_total_ms=gap/1e6,window_edges_ms=edges/1e6,
        allocated_GiB=d['allocated_GiB'],reserved_GiB=d['reserved_GiB'])
    if d['mode']=='staged':
        for r in rows:
            h=r['host_boundaries_ns'];assert len(h)==9 and h[0]==r['start_ns'] and h[5]==r['host_ns'] and h[7]==r['sync_end_ns'] and h[8]==r['end_ns']
            assert all(a<=b for a,b in zip(h,h[1:]))
            assert sum(b-a for a,b in zip(h,h[1:]))==r['end_ns']-r['start_ns']
            assert list(r['stream_stage_ms'])==STAGES and all(x>=0 for x in r['stream_stage_ms'].values())
            assert abs(sum(r['stream_stage_ms'].values())-r['stream_span_ms'])<.02
        out['stream_stage_ms']={k:describe([r['stream_stage_ms'][k] for r in rows]) for k in STAGES}
        out['stream_maintenance_by_parts_ms']={str(k):describe([r['stream_stage_ms']['maintenance'] for r in rows if r['maintenance']['parts']==k]) for k in [0,4]}
        out['host_boundary_ms']={k:describe([(r['host_boundaries_ns'][j+1]-r['host_boundaries_ns'][j])/1e6 for r in rows]) for j,k in enumerate(STAGES+['final_sync','post_journal'])}
        out['stream_span_ms']=describe([r['stream_span_ms'] for r in rows])
    else:assert all(not r['host_boundaries_ns'] and 'stream_stage_ms' not in r for r in rows)
    return out


def main():
    status=json.loads((B/'status.json').read_text());assert status['status']=='completed_cost14' and status['same_engine_all_modes_exact']
    assert sha(B/'sources/Waypoint_Cost_14_protocol.json')==PROTOCOL_SHA
    runs=[];raw=[];reference=None;files=[B/'status.json',B/'source_manifest.json',B/'controls.json',Path(__file__)]
    expected=[(1,m) for m in ['lean','observed','staged']]+[(2,m) for m in ['staged','observed','lean']]
    for i,(round_id,mode) in enumerate(expected):
        p=B/f'run{i}.json';d=json.loads(p.read_text());files.append(p);raw.append(d)
        assert d['ordinal']==i and d['round']==round_id and d['mode']==mode
        key=[d['prefix'],d['prefix_KV'],[r['rgb_sha256'] for r in d['rows']],d['final_KV'],d['final_rng']]
        if reference is None:reference=key
        else:assert reference==key
        if mode!='lean':assert d['all_finite_checked'] and all(r['finite'] for r in d['rows'])
        runs.append(metric(d))
    comparisons=[]
    for round_id in [1,2]:
        mode={r['mode']:r for r in runs if r['round']==round_id}
        comparisons.append(dict(round=round_id,
            observation_full_window_ms_per_block=mode['observed']['full_window_ms_per_block']-mode['lean']['full_window_ms_per_block'],
            observation_percent=100*(mode['observed']['window_ms']/mode['lean']['window_ms']-1),
            stages_full_window_ms_per_block=mode['staged']['full_window_ms_per_block']-mode['observed']['full_window_ms_per_block'],
            stages_percent=100*(mode['staged']['window_ms']/mode['observed']['window_ms']-1)))
    result=dict(status='completed_cost14_analysis',protocol_sha256=PROTOCOL_SHA,runs=runs,comparisons=comparisons,
        exact_replayed_RGB_blocks=96,same_engine_prefix_finalKV_RNG_equal=True,
        parent_cross_process_RGB_observed_equal=[d['cross_process_parent_RGB_equal'] for d in raw],
        scope=['Short fixed-input component diagnostic; not live input-response or presentation measurement.',
               'CPU boundaries and CUDA-stream elapsed are separate overlapping clocks, not additive costs.',
               'Stream elapsed includes possible launch/host idle and is not pure GPU kernel busy time.',
               'Six reverse-order windows measure instrumentation perturbation; no claimed independent workload replication.'])
    O.mkdir(exist_ok=False);(O/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in files]),indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
