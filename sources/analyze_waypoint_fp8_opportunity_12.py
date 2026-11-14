"""Common FP8 native60 baseline qualification, with all pacing/IPC costs retained."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics

from analyze_lingbot_continuous_playout_01 import replay
from analyze_lingbot_continuous_control_01 import quantile
from waypoint_timed_inputs_08 import planned_events,audit_admissions

R=Path('/home/ws/work/kv_video_exp')
B=R/'runs/waypoint_fp8_opportunity_12'
O=R/'reports/Waypoint_FP8_Opportunity_12'
PROTOCOL_SHA='d411188203489312b4c4126f7aa164e950a154faae67effec3bedd84cd04f537'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def describe(xs):
    return dict(count=len(xs),min=min(xs),mean=statistics.mean(xs),p50=statistics.median(xs),
                p95=quantile(xs,.95),max=max(xs)) if xs else None


def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))


def metrics(d,gpu):
    assert d['model_fps']==60 and d['ts_mult']==1
    assert d['quant']=='fp8w8a8' and d['final_KV_finite'] and d['finite_latent_checks']==len(d['rows'])
    assert d['new_live_graphs']==0 and d['tasks_drained'] and d['private_tasks_created']==0
    assert d['source_pid']!=d['consumer_pid'] and d['protocol_sha256']==PROTOCOL_SHA
    rows,events,origin=d['rows'],d['events'],d['origin_ns']
    assert [r['index'] for r in rows]==list(range(137,137+len(rows)))
    assert d['final_frame_ts']==rows[-1]['index']+1
    planned=planned_events(466);assert len(planned)==len(events)==1094
    for p,e,span in zip(planned,events,d['emission_intervals'],strict=True):
        assert all(e[k]==v for k,v in p.items())
        assert e['scheduled_ns']==origin+e['offset_ns']
        assert e['scheduled_ns']<=e['arrived_ns']==span['send_begin_ns']<=span['send_end_ns']
        assert e['arrived_ns']<=e['received_ns'] and e['source_pid']==d['source_pid']
    assert audit_admissions(events,rows)==d['input_audit']
    for j,r in enumerate(rows):
        assert r['frame_idx']==r['index'] and r['frame_timestamp']==r['index']
        assert r['maintenance']['parts']==(4 if r['index']%4==0 else 0)
        assert r['scheduled_admission_ns']==origin+500_000+round(j*4/60*10**9)
        assert r['wait_start_ns']<=r['wait_end_ns']<=r['input']['admitted_ns']<=r['host_ns']<=r['end_ns']
        assert all(events[eid]['received_ns']<=r['input']['admitted_ns'] for eid in r['input']['consumed_ids'])
    assert all(a['end_ns']<=b['wait_start_ns'] for a,b in zip(rows,rows[1:]))
    start,end=origin+10**9,origin+24*10**9
    steady=[r for r in rows if start<=r['host_ns']<end];assert len(steady)>2
    a,b=steady[0],steady[-1]
    nominal_seconds=(b['frame_timestamp']-a['frame_timestamp'])/15
    wall_seconds=(b['host_ns']-a['host_ns'])/1e9
    ratio=nominal_seconds/wall_seconds
    responses=[];consumed={eid:r for r in rows for eid in r['input']['consumed_ids']}
    for e in events:
        r=consumed[e['id']];a,b,h=e['arrived_ns'],r['input']['admitted_ns'],r['host_ns']
        gen=sum(overlap(a,b,x['input']['admitted_ns'],x['host_ns']) for x in rows)
        maint=sum(overlap(a,b,x['host_ns'],x['end_ns']) for x in rows)
        pacing=sum(overlap(a,b,x['wait_start_ns'],x['wait_end_ns']) for x in rows)
        other=b-a-gen-maint-pacing
        assert other>=0 and gen+maint+pacing+other+h-b==h-a
        responses.append(dict(id=e['id'],kind=e['kind'],macro=e['macro'],host_ns=h,arrived_ns=a,
                              host_ms=(h-a)/1e6,prior_generation_ms=gen/1e6,prior_maintenance_ms=maint/1e6,
                              prior_pacing_ms=pacing/1e6,other_wait_ms=other/1e6,current_generation_ms=(h-b)/1e6,
                              IPC_receipt_ms=(e['received_ns']-a)/1e6))
    def endpoint(rr):
        return dict(count=len(rr),host_ms=describe([r['host_ms'] for r in rr]),
                    over_deadline={str(t):sum(r['host_ns']-r['arrived_ns']>t*10**6 for r in rr) for t in [100,150,200,250]})
    eligible=[r for r in responses if r['kind'] in ['mouse_delta','keyboard_change']];assert len(eligible)==1086
    chunks=[dict(index=136,released_ns=origin-1,frames=1,input={'consumed_ids':[],'admitted_ns':origin-1})]+[
        dict(index=r['index'],released_ns=r['host_ns'],frames=4,input=r['input']) for r in rows]
    playback=[]
    for phase in [0,1/120]:
        outputs,drops,peak=replay(chunks,origin,'fifo4',phase,(rows[-1]['end_ns']-origin)/1e9+4/60,60)
        window=[x for x in outputs if start<=x['released_ns']<end];assert len(window)==1380
        first={}
        for x in outputs:
            for eid in x['input']['consumed_ids']:first.setdefault(eid,x['released_ns'])
        delays=[(first[e['id']]-e['arrived_ns'])/1e6 for e in eligible if e['id'] in first]
        playback.append(dict(phase=phase,slots=1380,repeated_slots=sum(x['repeated'] for x in window),
                             dropped_frames=sum(start<=x['at_ns']<end for x in drops),peak_queue=peak,
                             arrival_to_first_carrying_batch_ms=describe(delays),
                             over_deadline={str(t):sum(e['id'] not in first or first[e['id']]-e['arrived_ns']>t*10**6 for e in eligible) for t in [100,150,200,250]},
                             not_presented=sum(e['id'] not in first for e in eligible),
                             frame_age_from_admission_ms=describe([(x['released_ns']-x['input']['admitted_ns'])/1e6 for x in window]),
                             all_trace_repeated_slots=sum(x['repeated'] for x in outputs),all_trace_dropped_frames=len(drops)))
    gap=[(b['host_ns']-a['host_ns'])/1e6 for a,b in zip(rows,rows[1:]) if start<=b['host_ns']<end]
    cadence=[(b['input']['admitted_ns']-a['input']['admitted_ns'])/1e6 for a,b in zip(rows,rows[1:]) if start<=b['host_ns']<end]
    offset=d['clock_anchor']['unix_ns']-d['clock_anchor']['perf_ns']
    samples=[x for x in gpu if start+offset<=x['unix_ns']<end+offset];assert samples
    active=[r['active_cycle_ms'] for r in steady]
    result=dict(ordinal=d['ordinal'],method='native_P4',model_fps=60,ts_mult=1,
                nominal_model_time_per_wall_second=ratio,nominal_time_within1percent=abs(ratio-1)<=.01,
                nominal_interval_seconds=nominal_seconds,wall_interval_seconds=wall_seconds,
                full_nominal_seconds=len(rows)/15,full_wall_seconds=d['measured_wall_seconds'],
                full_wall_fps=4*len(rows)/d['measured_wall_seconds'],
                service_fps=4000/statistics.mean(active),admission_cadence_fps=4000/statistics.mean(cadence),
                active_cycle_ms=describe(active),generation_host_ms=describe([r['generation_host_ms'] for r in steady]),
                maintenance_ms=describe([r['maintenance_ms'] for r in steady]),
                maintenance_by_parts={str(k):describe([r['maintenance_ms'] for r in steady if r['maintenance']['parts']==k]) for k in [0,4]},
                scheduler_wait_ms=describe([r['scheduler_wait_ms'] for r in steady]),
                admission_lateness_ms=describe([r['admission_lateness_ms'] for r in steady]),host_gap_ms=describe(gap),
                all_observed_active_cycles_fit66ms=all(r['end_ns']-r['input']['admitted_ns']<=4/60*10**9 for r in steady),
                minimum_active_cycle_headroom_ms=4000/60-max(active),
                eligible=endpoint(eligible),mouse_stops=endpoint([r for r in responses if r['kind']=='mouse_stop']),
                macro_transitions=endpoint([r for r in responses if r['macro'] is not None]),
                input_wait_means={k:statistics.mean(r[k] for r in eligible) for k in
                                  ['prior_generation_ms','prior_maintenance_ms','prior_pacing_ms','other_wait_ms','current_generation_ms','IPC_receipt_ms']},
                dispatch_jitter_ms=describe([(e['arrived_ns']-e['scheduled_ns'])/1e6 for e in events]),
                IPC_receipt_ms=describe([(e['received_ns']-e['arrived_ns'])/1e6 for e in events]),
                send_call_ms=describe([(e['send_end_ns']-e['send_begin_ns'])/1e6 for e in d['emission_intervals']]),
                peak_allocated_GiB=d['peak_allocated_GiB'],peak_reserved_GiB=d['peak_reserved_GiB'],
                gpu={k:describe([x[k] for x in samples]) for k in ['active','board_MiB','watts','sm_MHz']},
                drain_after_producer_ms=d['drain_after_producer_ms'],blocks=len(rows),playback=playback)
    budget=4000/60
    pairs=[(a,b) for a,b in zip(rows,rows[1:]) if start<=a['host_ns']<end]
    margins=[(b['scheduled_admission_ns']-a['end_ns'])/1e6 for a,b in pairs]
    blocked_full=sum(a['maintenance']['parts']==4 and a['end_ns']>b['scheduled_admission_ns'] for a,b in pairs)
    generation_fits=all(r['generation_host_ms']<=budget for r in steady)
    average_fits=statistics.mean(active)<budget
    decision=('too_slow' if not generation_fits or not average_fits else
              'ordinary_already_fits' if blocked_full==0 else 'potential_ROB_window_only')
    result['opportunity']=dict(decision=decision,generation_fits=generation_fits,mean_active_fits=average_fits,
        full_maintenance_blocked_next_targets=blocked_full,minimum_margin_before_next_target_ms=min(margins),
        mean_active_headroom_ms=budget-statistics.mean(active),
        final_admission_lateness_ms=rows[-1]['admission_lateness_ms'],all_measured_generation_max_ms=max(r['generation_host_ms'] for r in rows))
    return result,responses


def main():
    status=json.loads((B/'status.json').read_text())
    assert status['status']=='completed_fp8_opportunity12' and status['measurement_qualification'] and len(status['runs'])==2
    assert status['native_prefix_RGB_RNG_equal'] and status['native_prefix_fullKV_equal']
    assert sha(B/'sources/Waypoint_FP8_Opportunity_12_protocol.json')==PROTOCOL_SHA
    config=json.loads((B/'resolved_config.json').read_text());assert config['inference_fps']==60
    gpu=[]
    with (B/'gpu.csv').open() as f:
        for raw in csv.DictReader(f):
            row={k.strip():v.strip() for k,v in raw.items()}
            dt=datetime.datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc)
            gpu.append(dict(unix_ns=round(dt.timestamp()*1e9),**{k:float(row[n].split()[0]) for k,n in [
                ('active','utilization.gpu [%]'),('board_MiB','memory.used [MiB]'),('watts','power.draw [W]'),('sm_MHz','clocks.current.sm [MHz]')]}))
    runs=[];details=[];prefix=None;prefix_KV=None;files=[B/'status.json',B/'gpu.csv',B/'source_manifest.json',B/'resolved_config.json',B/'quantization_inventory.json',Path(__file__)]
    for ordinal in range(2):
        p=B/f'run{ordinal}.json';d=json.loads(p.read_text());files.append(p)
        assert d['ordinal']==ordinal
        if prefix is None:prefix=d['prefix']
        else:assert prefix==d['prefix']
        if prefix_KV is None:prefix_KV=d['prefix_KV']
        else:assert prefix_KV==d['prefix_KV']
        out,responses=metrics(d,gpu);runs.append(out);details.append(dict(ordinal=ordinal,events=responses))
    result=dict(status='completed_fp8_opportunity12_analysis',protocol_sha256=PROTOCOL_SHA,runs=runs,
                time_qualified=all(r['nominal_time_within1percent'] for r in runs),
                ordinary_active_work_fits_frame_budget=all(r['all_observed_active_cycles_fit66ms'] for r in runs),
                extra_ROB_runs=0,potential_ROB_window=all(r['opportunity']['decision']=='potential_ROB_window_only' for r in runs),
                opportunity_decisions=[r['opportunity']['decision'] for r in runs],exact_input_accounting_checks=sum(len(r['events']) for r in details),
                scope=['Two ordinary FP8 baseline qualifications at native60; not a ROB performance comparison or BF16-matched speedup experiment.',
                       'Nominal timestamps/wallclock do not prove physical-motion speed or image quality.',
                       'Playback is trace reconstruction, not correct-visible local presentation.',
                       'Pacing, IPC and full drain are charged; no future action prediction, extra load or deadline change.'])
    O.mkdir(exist_ok=False)
    (O/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (O/'event_waits.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files]),indent=2)+'\n')
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':main()
