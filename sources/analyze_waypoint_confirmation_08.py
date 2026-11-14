"""Frozen endpoints for confirmation08; correlated input updates are not trials."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics

from analyze_lingbot_continuous_playout_01 import replay
from analyze_lingbot_continuous_control_01 import quantile
from waypoint_timed_inputs_08 import planned_events, audit_admissions

R = Path('/home/ws/work/kv_video_exp')
B = R/'runs/waypoint_confirmation_08'
O = R/'reports/Waypoint_Confirmation_08'
PROTOCOL_SHA = 'b90c1794d76b5e430bad24c5815cec0163b039f1c46351c49e56355c683b0f1b'
ARMS = ['native_P4','split_P4','private_P4','maskedROB_P4']
DEADLINES = [100,150,200,250]
PHASES = [0,1/60]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def describe(xs):
    return dict(count=len(xs), min=min(xs), mean=statistics.mean(xs), p50=statistics.median(xs),
                p95=quantile(xs,.95), max=max(xs)) if xs else None


def overlap(a,b,c,d):
    return max(0,min(b,d)-max(a,c))


def endpoint(records):
    return dict(count=len(records), host_ms=describe([r['host_ms'] for r in records]),
                over_deadline={str(t):sum(r['host_ns']-r['arrived_ns']>t*10**6 for r in records) for t in DEADLINES})


def decision(episode_groups):
    by_arm = {g['arm']:g for g in episode_groups}
    rob = by_arm['maskedROB_P4']
    comparisons = []
    for baseline in ['native_P4','private_P4']:
        ref = by_arm[baseline]
        fewer = rob['eligible']['over_deadline']['200'] < ref['eligible']['over_deadline']['200']
        no_more_repeats = all(a['repeated_slots']<=b['repeated_slots']
                              for a,b in zip(rob['playback'],ref['playback']))
        comparisons.append(dict(baseline=baseline, fewer200=fewer, no_more_FIFO4_repeats=no_more_repeats,
                                host_miss_difference=rob['eligible']['over_deadline']['200']-ref['eligible']['over_deadline']['200'],
                                service_change_percent=100*(rob['service_fps_mean']/ref['service_fps_mean']-1),
                                worst_gap_reduction_percent=100*(1-rob['worst_host_gap_ms']/ref['worst_host_gap_ms']),
                                allocated_extra_MiB=1024*(rob['peak_allocated_GiB']-ref['peak_allocated_GiB'])))
    return dict(continue_workpoint=all(c['fewer200'] and c['no_more_FIFO4_repeats'] for c in comparisons),
                comparisons=comparisons)


def run_metrics(d,gpu):
    rows,events,origin = d['rows'],d['events'],d['origin_ns']
    assert d['protocol_sha256'] == PROTOCOL_SHA and d['tasks_drained'] and d['new_live_graphs']==0
    planned = planned_events(d['episode'])
    assert len(planned)==len(events)==1094
    for p,e in zip(planned,events):
        assert all(e[k]==v for k,v in p.items())
        assert e['scheduled_ns']==origin+e['offset_ns'] and e['arrived_ns']>=e['scheduled_ns']
    assert audit_admissions(events,rows)==d['input_audit']
    assert all(r['input']['admitted_ns']<=r['host_ns']<=r['end_ns'] for r in rows)
    assert all(a['end_ns']<=b['input']['admitted_ns'] for a,b in zip(rows,rows[1:]))
    assert [r['index'] for r in rows]==list(range(137,137+len(rows)))
    assert d['final_frame_ts']==rows[-1]['index']+1
    for r in rows:
        assert r['frame_timestamp']==r['frame_idx']==r['index']
        expected = (1 if r['index']>=140 else 0) if d['arm']=='maskedROB_P4' else (4 if r['index']%4==0 else 0)
        assert r['maintenance']['parts']==expected
    if d['arm'] in ['private_P4','maskedROB_P4']:
        assert rows[-1]['index']%4==3
        expected=[dict(event='commit',parent=i,at=i+3,epoch=1) for i in range(140,rows[-1]['index']+1,4)]
        assert d['publication_events']==expected
    start,end = origin+10**9,origin+24*10**9
    consumed = {eid:r for r in rows for eid in r['input']['consumed_ids']}
    responses = []
    for e in events:
        r = consumed[e['id']]
        a,b,h = e['arrived_ns'],r['input']['admitted_ns'],r['host_ns']
        assert a<=b<=h
        gen = sum(overlap(a,b,x['input']['admitted_ns'],x['host_ns']) for x in rows)
        maint = sum(overlap(a,b,x['host_ns'],x['end_ns']) for x in rows)
        other = b-a-gen-maint
        assert other>=0 and gen+maint+other+h-b==h-a
        responses.append(dict(id=e['id'], kind=e['kind'], macro=e['macro'], batch=r['index'],
                              arrived_ns=a, host_ns=h, host_ms=(h-a)/1e6, admission_ms=(b-a)/1e6,
                              prior_generation_ms=gen/1e6, prior_maintenance_ms=maint/1e6,
                              other_host_wait_ms=other/1e6, current_generation_ms=(h-b)/1e6))
    eligible = [r for r in responses if r['kind'] in ['mouse_delta','keyboard_change']]
    assert len(eligible)==1086
    chunks = [dict(index=136,released_ns=origin-1,frames=1,input={'consumed_ids':[],'admitted_ns':origin-1})]+[
        dict(index=r['index'],released_ns=r['host_ns'],frames=4,input=r['input']) for r in rows]
    playback = []
    full_end = (rows[-1]['end_ns']-origin)/1e9+4/30
    for phase in PHASES:
        outputs,drops,peak = replay(chunks,origin,'fifo4',phase,full_end,30)
        window = [x for x in outputs if start<=x['released_ns']<end]
        assert len(window)==690
        first = {}
        for x in outputs:
            for eid in x['input']['consumed_ids']:
                first.setdefault(eid,x['released_ns'])
        def presentation(rr):
            values=[(first[r['id']]-r['arrived_ns'])/1e6 for r in rr if r['id'] in first]
            return dict(count=len(rr),not_presented=sum(r['id'] not in first for r in rr),
                        arrival_to_first_carrying_batch_ms=describe(values),
                        over_deadline={str(t):sum(r['id'] not in first or first[r['id']]-r['arrived_ns']>t*10**6 for r in rr)
                                       for t in DEADLINES})
        playback.append(dict(fifo=4,phase=phase,slots=690,repeated_slots=sum(x['repeated'] for x in window),
                             dropped_frames=sum(start<=x['at_ns']<end for x in drops),peak_queue=peak,
                             frame_age_from_admission_ms=describe([(x['released_ns']-x['input']['admitted_ns'])/1e6 for x in window]),
                             queue_wait_ms=describe([(x['released_ns']-x['producer_release_ns'])/1e6 for x in window]),
                             eligible=presentation(eligible),
                             mouse_stops=presentation([r for r in responses if r['kind']=='mouse_stop']),
                             macro_transitions=presentation([r for r in responses if r['macro'] is not None]),
                             full_trace_slots=len(outputs),full_trace_repeated_slots=sum(x['repeated'] for x in outputs),
                             full_trace_dropped_frames=len(drops),full_trace_end_seconds=full_end))
    steady = [r for r in rows if start<=r['host_ns']<end]
    gaps = [(b['host_ns']-a['host_ns'])/1e6 for a,b in zip(rows,rows[1:]) if start<=b['host_ns']<end]
    cadence = [(b['input']['admitted_ns']-a['input']['admitted_ns'])/1e6 for a,b in zip(rows,rows[1:]) if start<=b['host_ns']<end]
    anchor=d['clock_anchor'];offset=anchor['unix_ns']-anchor['perf_ns']
    samples=[x for x in gpu if start+offset<=x['unix_ns']<end+offset]
    assert samples, 'No steady telemetry'
    out=dict(ordinal=d['ordinal'],episode=d['episode'],round=d['round'],arm=d['arm'],
             eligible=endpoint(eligible),mouse_stops=endpoint([r for r in responses if r['kind']=='mouse_stop']),
             macro_transitions=endpoint([r for r in responses if r['macro'] is not None]),
             service_fps=4000/statistics.mean(r['active_cycle_ms'] for r in steady),
             cadence_fps=4000/statistics.mean(cadence),
             full_producer_and_drain_fps=4*len(rows)/d['measured_wall_seconds'],
             host_gap_ms=describe(gaps),generation_host_ms=describe([r['generation_host_ms'] for r in steady]),
             maintenance_ms=describe([r['maintenance_ms'] for r in steady]),
             maintenance_by_parts={str(k):describe([r['maintenance_ms'] for r in steady if r['maintenance']['parts']==k]) for k in [0,1,4]},
             wait_means={k:statistics.mean(r[k] for r in eligible) for k in
                         ['prior_generation_ms','prior_maintenance_ms','other_host_wait_ms','current_generation_ms']},
             dispatch_jitter_ms=describe([(e['arrived_ns']-e['scheduled_ns'])/1e6 for e in events]),
             peak_allocated_GiB=d['peak_allocated_GiB'],peak_reserved_GiB=d['peak_reserved_GiB'],
             gpu={k:describe([x[k] for x in samples]) for k in ['active','memory_activity','board_MiB','watts','sm_MHz','mem_MHz']},
             prefill_seconds=d['prefill_seconds'],drain_after_producer_ms=d['drain_after_producer_ms'],
             measured_wall_seconds=d['measured_wall_seconds'],blocks=len(rows),
             maintenance_parts=sum(r['maintenance']['parts'] for r in rows),
             max_owned_MiB=d['max_owned_MiB'],max_scratch_MiB=d['max_scratch_MiB'],playback=playback)
    return out,responses


def main():
    status=json.loads((B/'status.json').read_text())
    assert status['status']=='completed_confirmation08' and status['performance_qualification']
    assert status['same_policy_replays_exact'] and len(status['runs'])==16 and len(status['replays'])==2
    assert sha(B/'sources/Waypoint_Next_08_protocol.json')==PROTOCOL_SHA
    frozen=json.loads((B/'source_manifest.json').read_text())
    # Verify frozen source copies, not mutable research working files.
    for e in frozen['files']:
        p=B/'sources'/Path(e['path']).name
        if p.exists():assert sha(p)==e['sha256']
    gpu=[]
    with (B/'gpu.csv').open() as f:
        for raw in csv.DictReader(f):
            r={k.strip():v.strip() for k,v in raw.items()}
            ts=datetime.datetime.strptime(r['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc)
            gpu.append(dict(unix_ns=round(ts.timestamp()*1e9),
                            **{dest:float(r[key].split()[0]) for dest,key in [
                                ('active','utilization.gpu [%]'),('memory_activity','utilization.memory [%]'),
                                ('board_MiB','memory.used [MiB]'),('watts','power.draw [W]'),
                                ('sm_MHz','clocks.current.sm [MHz]'),('mem_MHz','clocks.current.memory [MHz]')]}))
    protocol=json.loads((B/'sources/Waypoint_Next_08_protocol.json').read_text())
    order=[(episode,rep,arm) for episode in [466,467] for rep in [1,2]
           for arm in protocol['run_budget'][f'order_seed{episode}_round{rep}']]
    runs=[];details=[];files=[B/'status.json',B/'gpu.csv',B/'source_manifest.json',Path(__file__)]
    prefixes={};live_refs={}
    for ordinal,(episode,rep,arm) in enumerate(order):
        p=B/f'run{ordinal}.json';d=json.loads(p.read_text());files.append(p)
        assert (d['ordinal'],d['episode'],d['round'],d['arm'])==(ordinal,episode,rep,arm)
        if episode in prefixes:assert prefixes[episode]==d['prefix']
        else:prefixes[episode]=d['prefix']
        if arm=='maskedROB_P4' and rep==1:live_refs[episode]=d
        result,responses=run_metrics(d,gpu)
        runs.append(result);details.append(dict(ordinal=ordinal,episode=episode,arm=arm,rows=responses))
    for episode in [466,467]:
        p=B/f'replay{episode}.json';d=json.loads(p.read_text());files.append(p)
        ref=live_refs[episode]
        assert all(d['checks'].values()) and d['new_replay_graphs']==0 and d['tasks_drained']
        for k in ['prefix','final_KV','owners','publication_events','final_frame_ts','frozen_flag']:
            assert d[k]==ref[k],(episode,k)
        assert len(d['rows'])==len(ref['rows'])
        for a,b in zip(d['rows'],ref['rows']):
            for k in ['index','rgb_sha256','rng_before','rng_after','frame_idx','frame_timestamp']:assert a[k]==b[k]
            for k in ['buttons','mouse_dx','mouse_dy','consumed_ids','latest_id']:assert a['input'][k]==b['input'][k]
    groups=[];decisions=[]
    for episode in [466,467]:
        episode_groups=[]
        for arm in ARMS:
            rr=[r for r in runs if r['episode']==episode and r['arm']==arm];assert len(rr)==2
            records=[r for d in details if d['episode']==episode and d['arm']==arm for r in d['rows']
                     if r['kind'] in ['mouse_delta','keyboard_change']]
            g=dict(episode=episode,arm=arm,technical_repeats=2,eligible=endpoint(records),
                   service_fps_mean=statistics.mean(r['service_fps'] for r in rr),
                   cadence_fps_mean=statistics.mean(r['cadence_fps'] for r in rr),
                   worst_host_gap_ms=max(r['host_gap_ms']['max'] for r in rr),
                   peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in rr),
                   peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in rr),
                   sampled_board_max_MiB=max(r['gpu']['board_MiB']['max'] for r in rr),
                   playback=[dict(phase=phase,repeated_slots=sum(p['repeated_slots'] for r in rr for p in r['playback'] if p['phase']==phase),
                                  slots=1380,dropped_frames=sum(p['dropped_frames'] for r in rr for p in r['playback'] if p['phase']==phase),
                                  over200=sum(p['eligible']['over_deadline']['200'] for r in rr for p in r['playback'] if p['phase']==phase))
                             for phase in PHASES])
            groups.append(g);episode_groups.append(g)
        decisions.append(dict(episode=episode,**decision(episode_groups)))
    summary=dict(status='completed_confirmation08_analysis',protocol_sha256=PROTOCOL_SHA,
                 created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 runs=runs,groups=groups,decisions=decisions,
                 continuation_supported=all(d['continue_workpoint'] for d in decisions),
                 exact_same_policy_replays=2,live_runs=16,independent_episode_seed_pairs=2,
                 exact_input_accounting_checks=sum(len(d['rows']) for d in details),
                 quality_followup_pairs_budget=2 if all(d['continue_workpoint'] for d in decisions) else 0,
                 limits=['Same initial scene; two new input/seed episodes and technical repeats, no cross-scene or event-independent inference.',
                         'Input propagation into first consuming host batch is not a verified visible action response.',
                         'Playback is a causal FIFO4 trace reconstruction, not measured local presentation.',
                         'Native model time uses60fps, playback30Hz; neither native60FPS realtime nor calibrated1x simulation is established.',
                         'No formal Q, internal-signal advantage or total-goal completion follows from this continuation screen.'])
    O.mkdir(exist_ok=False)
    (O/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (O/'event_waits.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files]),indent=2)+'\n')
    print(json.dumps(dict(status=summary['status'],continuation_supported=summary['continuation_supported'],
                         decisions=decisions,groups=groups),allow_nan=False))


if __name__=='__main__':
    main()
