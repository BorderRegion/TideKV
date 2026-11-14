"""Analyze every frozen model17 window and both timing directions."""
import hashlib
import json
from pathlib import Path
import statistics

R=Path('/home/ws/work/kv_video_exp');B=R/'runs/waypoint_attention_model_17';O=R/'reports/Waypoint_Attention_Model_17'
PROTOCOL_SHA='f2404c05f00bb61350a9891513c0a6f3c3b0a7e914465e342ff16434a16c89b8'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def desc(xs):return dict(mean=statistics.mean(xs),min=min(xs),max=max(xs),count=len(xs))


def main():
    state=json.loads((B/'status.json').read_text())
    assert state['status']=='completed_attention_model17' and state['sampler_pid'] is None
    assert not Path(f"/proc/{state['pid']}").exists(), 'Inspect exact process before analysis'
    assert sha(B/'sources/Waypoint_Attention_Model_17_protocol.json')==PROTOCOL_SHA
    prefix=None;refs={};metrics=[];raw=[];files=[B/'status.json',B/'source_manifest.json',B/'controls.json',Path(__file__)]
    for i,mode in enumerate(['native','packed','packed','native']):
        p=B/f'run{i}.json';d=json.loads(p.read_text());files.append(p);raw.append(d)
        assert d['ordinal']==i and d['mode']==mode and d['protocol_sha256']==PROTOCOL_SHA
        assert d['new_graphs']==0 and d['private_tasks_created']==0 and d['tasks_drained']
        assert d['final_frame_ts']==153 and [r['index'] for r in d['rows']]==list(range(137,153))
        key=[d['prefix'],d['prefix_KV']]
        if prefix is None:prefix=key
        else:assert prefix==key
        key=[[(r['rgb_sha256'],r['latent_sha256'],r['rng_before'],r['rng_after']) for r in d['rows']],d['final_KV'],d['final_rng'],d['owners']]
        if mode in refs:assert refs[mode]==key
        else:refs[mode]=key
        rows=d['rows'];a=d['window_start_ns'];z=d['window_end_ns']
        assert a<=rows[0]['start_ns'] and rows[-1]['end_ns']<=z
        for row in rows:
            assert row['start_ns']<=row['host_ns']<=row['sync_end_ns']<=row['end_ns'] and row['finite']
            assert row['maintenance']['parts']==(4 if row['index']%4==0 else 0)
            assert row['route_global_write_step']==(row['index']%8==0)
        assert all(x['end_ns']<=y['start_ns'] for x,y in zip(rows,rows[1:]))
        active=sum(r['end_ns']-r['start_ns'] for r in rows)
        gaps=sum(y['start_ns']-x['end_ns'] for x,y in zip(rows,rows[1:]))
        edges=rows[0]['start_ns']-a+z-rows[-1]['end_ns'];assert active+gaps+edges==z-a
        metrics.append(dict(ordinal=i,mode=mode,window_ms=(z-a)/1e6,mean_block_ms=(z-a)/16e6,
            diagnostic_service_fps=64e9/(z-a),generation_ms=desc([(r['host_ns']-r['start_ns'])/1e6 for r in rows]),
            maintenance_ms={str(n):desc([(r['sync_end_ns']-r['host_ns'])/1e6 for r in rows if r['maintenance']['parts']==n]) for n in [0,4]},
            full_cycle_ms=desc([(r['end_ns']-r['start_ns'])/1e6 for r in rows]),
            concentrated_maintenance_cycles_over66ms=sum((r['end_ns']-r['start_ns'])>4e9/60 for r in rows if r['maintenance']['parts']==4),
            post_journal_ms=desc([(r['end_ns']-r['sync_end_ns'])/1e6 for r in rows]),gap_ms=gaps/1e6,
            allocated_GiB=d['allocated_GiB'],reserved_GiB=d['reserved_GiB'],retained_diagnostic_latent_bytes=d['retained_diagnostic_latent_bytes']))
    assert refs['native'][2:]==refs['packed'][2:]
    assert [r[2:] for r in refs['native'][0]]==[r[2:] for r in refs['packed'][0]]
    assert [r for r in refs['native'][1] if not r['name'].endswith('.kv')]==[r for r in refs['packed'][1] if not r['name'].endswith('.kv')]
    assert len({r['retained_diagnostic_latent_bytes'] for r in metrics})==1
    comparisons=[]
    for native,packed in [(metrics[0],metrics[1]),(metrics[3],metrics[2])]:
        comparisons.append(dict(native_ordinal=native['ordinal'],packed_ordinal=packed['ordinal'],
            mean_block_ms_saved=native['mean_block_ms']-packed['mean_block_ms'],
            service_fps_gain_percent=100*(native['window_ms']/packed['window_ms']-1)))
    packed=[r for r in metrics if r['mode']=='packed']
    if not all(c['mean_block_ms_saved']>0 for c in comparisons):decision='stop_no_consistent_net_gain'
    elif not all(r['mean_block_ms']<4000/60 for r in packed):decision='stop_native60_mean_not_consistently_fit'
    else:decision='prepare_two_native60_ordinary_live_qualifications'
    numeric=json.loads((B/'cross_backend_differences.json').read_text());files.append(B/'cross_backend_differences.json')
    assert [c['ordinal'] for c in numeric['comparisons']]==[1,2]
    assert all([r['index'] for r in c['rows']]==list(range(137,153)) for c in numeric['comparisons'])
    out=dict(status='completed_attention_model17_analysis',protocol_sha256=PROTOCOL_SHA,runs=metrics,
        comparisons=comparisons,decision=decision,same_native_prefix_all_windows=True,
        total_timed_blocks=64,same_arm_matching_repeat_pairs=32,cross_backend_differences=numeric,
        ordinary_concentrated_cycles_fit_in_both_short_packed_windows=all(r['concentrated_maintenance_cycles_over66ms']==0 for r in packed),
        scope=['Short fixed-input replay with warmed sharedprocess; no actualinputarrival/presentation orhumanQ claim.',
            'Common backend improvement belongs to allbaselines; zeroROB trials here.',
            'Peaks include bothbackends compiledcaches and16retained latent clones; not independentdeployment minimum.',
            'Every timedcost includes actualpacking; referencecomparisons/serialization occur aftertiming.'])
    O.mkdir(exist_ok=False);(O/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files]),indent=2)+'\n')
    print(json.dumps(dict(status=out['status'],runs=metrics,comparisons=comparisons,decision=decision)))


if __name__=='__main__':main()
