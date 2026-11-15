"""Fixed three-step native60 qualification; complete work and maintenance exposure."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics

from analyze_lingbot_continuous_playout_01 import replay
from analyze_lingbot_continuous_control_01 import quantile
from waypoint_timed_inputs_08 import planned_events,audit_admissions
from waypoint_freshness_calendar_49 import target_ns,release_ns,deadline_ns,cost_ns,GENERATION_NS,expected_parts

R=Path('/home/ws/work/kv_video_exp')
B=R/'runs/waypoint_freshness_repeat_52'
O=R/'reports/Waypoint_Freshness_Repeat_52'
PROTOCOL_SHA='74e266713d1c05cd884999077f8f19e7415d9d548a7e3dc7a6bded17f11ebe1b'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def describe(xs):
    return dict(count=len(xs),min=min(xs),mean=statistics.mean(xs),p50=statistics.median(xs),
                p95=quantile(xs,.95),max=max(xs)) if xs else None


def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))


def metrics(d,gpu):
    assert d['model_fps']==60 and d['ts_mult']==1
    assert d['effective_sigmas']==[1.,.75,.30078125,0.] and d['denoise_model_calls_per_block']==3
    assert d['cached_conditioning_unchanged'] and d['episode'] in (466,467)
    assert d['arm']==('native_P8' if d['policy']=='ordinary' else 'liveness_P8') and d['global_window']==256
    assert d['quant']=='fp8w8a8' and d['final_KV_finite'] and d['finite_latent_checks']==len(d['rows'])
    assert d['new_live_graphs']==0 and d['tasks_drained']
    parents=sum(r['index']%8==0 for r in d['rows'])
    assert d['private_tasks_created']==(0 if d['policy']=='ordinary' else parents)
    if d['policy']=='rob':
        assert [(e['parent'],e['at'],e['part']) for e in d['pool_events']]==[(p,p+k,k) for p in range(144,d['rows'][-1]['index']+1,8) for k in range(4)]
        assert d['dead_tail_advances']==parents*4 and d['elided_tail_scratch_bytes']==parents*48*2**20
    assert d['source_pid']!=d['consumer_pid'] and d['protocol_sha256']==PROTOCOL_SHA
    rows,events,origin=d['rows'],d['events'],d['origin_ns']
    assert [r['index'] for r in rows]==list(range(137,137+len(rows)))
    assert d['final_frame_ts']==rows[-1]['index']+1
    planned=planned_events(d['episode']);assert len(planned)==len(events)==1094
    for p,e,span in zip(planned,events,d['emission_intervals'],strict=True):
        assert all(e[k]==v for k,v in p.items())
        assert e['scheduled_ns']==origin+e['offset_ns']
        assert e['scheduled_ns']<=e['arrived_ns']==span['send_begin_ns']<=span['send_end_ns']
        assert e['arrived_ns']<=e['received_ns'] and e['source_pid']==d['source_pid']
    assert audit_admissions(events,rows)==d['input_audit']
    for j,r in enumerate(rows):
        assert r['frame_idx']==r['index'] and r['frame_timestamp']==r['index']
        assert r['maintenance']['parts']==expected_parts(r['index'],d['policy'])
        assert r['scheduled_admission_ns']==target_ns(origin,j,d['policy'])
        p=r['publication']
        assert p['index']==r['index'] and p['ready_ns']==r['host_ns']
        assert p['earliest_ns']==release_ns(origin,j)
        assert p['published_ns']>=max(p['submitted_ns'],p['ready_ns'],p['earliest_ns'])
        assert p['submit_begin_ns']<=p['submitted_ns']<=r['publisher_submit_end_ns']<=r['maintenance_end_ns']
        assert r['input']['admitted_ns']<=r['output_wait_start_ns']<=r['output_wait_end_ns']<=r['host_ns']
        assert r['wait_start_ns']<=r['wait_end_ns']<=r['input']['admitted_ns']<=r['host_ns']<=r['maintenance_end_ns']<=r['end_ns']
        assert all(events[eid]['received_ns']<=r['input']['admitted_ns'] for eid in r['input']['consumed_ids'])
        assert r['active_cycle_ms']==(r['end_ns']-r['wait_end_ns'])/1e6
        assert r['generation_total_host_ms']==(r['host_ns']-r['wait_end_ns'])/1e6
        assert r['maintenance_ms']==(r['maintenance_end_ns']-r['host_ns'])/1e6
        assert r['bookkeeping_ms']==(r['end_ns']-r['maintenance_end_ns'])/1e6
    assert all(a['end_ns']<=b['wait_start_ns'] for a,b in zip(rows,rows[1:]))
    start,end=origin+9*10**9,origin+24*10**9
    steady=[r for r in rows if start<=r['host_ns']<end];assert len(steady)>2
    a,b=steady[0],steady[-1]
    nominal_seconds=(b['frame_timestamp']-a['frame_timestamp'])/15
    wall_seconds=(b['host_ns']-a['host_ns'])/1e9
    ratio=nominal_seconds/wall_seconds
    responses=[];consumed={eid:r for r in rows for eid in r['input']['consumed_ids']}
    for e in events:
        r=consumed[e['id']];a,b,h=e['arrived_ns'],r['input']['admitted_ns'],r['host_ns']
        gen=sum(overlap(a,b,x['input']['admitted_ns'],x['host_ns']) for x in rows)
        maint=sum(overlap(a,b,x['host_ns'],x['maintenance_end_ns']) for x in rows)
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
        dict(index=r['index'],released_ns=r['publication']['published_ns'],frames=4,input=r['input']) for r in rows]
    playback=[]
    for phase in [0,1/120]:
        outputs,drops,peak=replay(chunks,origin,'fifo4',phase,(rows[-1]['end_ns']-origin)/1e9+4/60,60)
        window=[x for x in outputs if start<=x['released_ns']<end];assert len(window)==900
        first={}
        for x in outputs:
            for eid in x['input']['consumed_ids']:first.setdefault(eid,x['released_ns'])
        delays=[(first[e['id']]-e['arrived_ns'])/1e6 for e in eligible if e['id'] in first]
        playback.append(dict(phase=phase,slots=900,repeated_slots=sum(x['repeated'] for x in window),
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
    # Charge loop housekeeping between row-end and the next wait to the prior block.
    next_wait={a['index']:b['wait_start_ns'] for a,b in zip(rows,rows[1:])}
    loop_gaps=[(next_wait.get(r['index'],r['end_ns'])-r['end_ns'])/1e6 for r in steady]
    active=[r['active_cycle_ms']+g for r,g in zip(steady,loop_gaps,strict=True)]
    result=dict(ordinal=d['ordinal'],episode=d['episode'],policy=d['policy'],denoise_steps=3,method=d['arm'],model_fps=60,ts_mult=1,
                nominal_model_time_per_wall_second=ratio,nominal_time_within1percent=abs(ratio-1)<=.01,
                nominal_interval_seconds=nominal_seconds,wall_interval_seconds=wall_seconds,
                full_nominal_seconds=len(rows)/15,full_wall_seconds=d['measured_wall_seconds'],
                full_wall_fps=4*len(rows)/d['measured_wall_seconds'],
                service_fps=4000/statistics.mean(active),admission_cadence_fps=4000/statistics.mean(cadence),
                active_cycle_ms=describe(active),loop_housekeeping_ms=describe(loop_gaps),generation_host_ms=describe([r['generation_host_ms'] for r in steady]),
                maintenance_ms=describe([r['maintenance_ms'] for r in steady]),
                maintenance_by_parts={str(k):describe([r['maintenance_ms'] for r in steady if r['maintenance']['parts']==k]) for k in [0,1,4]},
                scheduler_wait_ms=describe([r['scheduler_wait_ms'] for r in steady]),
                admission_lateness_ms=describe([r['admission_lateness_ms'] for r in steady]),host_gap_ms=describe(gap),
                all_observed_active_cycles_fit66ms=all(x<=4000/60 for x in active),
                minimum_active_cycle_headroom_ms=4000/60-max(active),
                eligible=endpoint(eligible),mouse_stops=endpoint([r for r in responses if r['kind']=='mouse_stop']),
                macro_transitions=endpoint([r for r in responses if r['macro'] is not None]),
                input_wait_means={k:statistics.mean(r[k] for r in eligible) for k in
                                  ['prior_generation_ms','prior_maintenance_ms','prior_pacing_ms','other_wait_ms','current_generation_ms','IPC_receipt_ms']},
                dispatch_jitter_ms=describe([(e['arrived_ns']-e['scheduled_ns'])/1e6 for e in events]),
                IPC_receipt_ms=describe([(e['received_ns']-e['arrived_ns'])/1e6 for e in events]),
                send_call_ms=describe([(e['send_end_ns']-e['send_begin_ns'])/1e6 for e in d['emission_intervals']]),
                pool_retained_bytes=d['max_owned_bytes'],pool_scratch_counter_bytes=d['max_scratch_bytes'],
                peak_allocated_GiB=d['peak_allocated_GiB'],peak_reserved_GiB=d['peak_reserved_GiB'],
                gpu={k:describe([x[k] for x in samples]) for k in ['active','board_MiB','watts','sm_MHz']},
                drain_after_producer_ms=d['drain_after_producer_ms'],blocks=len(rows),playback=playback)
    budget=4000/60
    pairs=[(a,b) for a,b in zip(rows,rows[1:]) if start<=a['host_ns']<end]
    margins=[(b['scheduled_admission_ns']-a['end_ns'])/1e6 for a,b in pairs]
    blocked_full=sum(a['maintenance']['parts']==4 and a['host_ns']<=b['scheduled_admission_ns']<a['maintenance_end_ns'] for a,b in pairs)
    generation_fits=all(r['generation_total_host_ms']<=budget for r in steady)
    average_fits=statistics.mean(active)<budget
    decision=('too_slow' if not generation_fits or not average_fits else
              'ordinary_already_fits' if blocked_full==0 else 'potential_ROB_window_only')
    result['opportunity']=dict(decision=decision,generation_fits=generation_fits,mean_active_fits=average_fits,
        full_maintenance_blocked_next_targets=blocked_full,minimum_margin_before_next_target_ms=min(margins),
        mean_active_headroom_ms=budget-statistics.mean(active),
        generation_total_host_ms=describe([r['generation_total_host_ms'] for r in steady]),
        bookkeeping_ms=describe([r['bookkeeping_ms'] for r in steady]),
        final_admission_lateness_ms=rows[-1]['admission_lateness_ms'],all_measured_generation_max_ms=max(r['generation_total_host_ms'] for r in rows))
    assert d['publisher_peak_pending']==1 and d['publication_count']==len(rows)
    assert all(a['publication']['published_ns']<=b['output_wait_end_ns'] for a,b in zip(rows,rows[1:]))
    result['publication']=dict(
        staging_ms=describe([(r['publication']['published_ns']-r['host_ns'])/1e6 for r in steady]),
        submission_ms=describe([(r['publisher_submit_end_ns']-r['host_ns'])/1e6 for r in steady]),
        backpressure_ms=describe([(r['output_wait_end_ns']-r['output_wait_start_ns'])/1e6 for r in steady]),
        late_publications_steady=sum(r['publication']['published_ns']>deadline_ns(origin,r['index']-137) for r in steady),
        late_publications_all=sum(r['publication']['published_ns']>deadline_ns(origin,r['index']-137) for r in rows),
        peak_CPU_staged_batches=d['publisher_peak_pending'],FIFO_capacity=4)
    result['guards']=dict(
        generation_over_budget_all=[r['index'] for r in rows if r['generation_total_host_ms']>GENERATION_NS/1e6],
        complete_over_budget_all=[dict(index=r['index'],relative_seconds=(r['host_ns']-origin)/1e9,
            actual_ms=(next_wait.get(r['index'],r['end_ns'])-r['wait_end_ns'])/1e6,
            guard_ms=cost_ns(r['index']-137,d['policy'])/1e6) for r in rows
            if next_wait.get(r['index'],r['end_ns'])-r['wait_end_ns']>cost_ns(r['index']-137,d['policy'])],
        one_time_history_audit_retained=True)
    return result,responses


def main():
    import gc
    import torch
    from probe_waypoint_consumer_deferral_19 import tensor_sha, tree_signature, digest
    assert not torch.cuda.is_initialized()
    status=json.loads((B/'status.json').read_text())
    assert status['status']=='completed_repeat52' and status['measurement_qualification']
    assert status['sampler_pid'] is None and len(status['runs'])==4
    proc=Path(f"/proc/{status['pid']}/stat")
    assert not proc.exists() or proc.read_text().split(') ',1)[1].split()[19]!=status['proc_start_ticks']
    assert status['cached_conditioning_unchanged'] and status['fourstep_schedule_restored']
    assert sha(B/'sources/Waypoint_Freshness_Repeat_52_protocol.json')==PROTOCOL_SHA
    source=json.loads((B/'source_manifest.json').read_text())
    for item in source['files']:
        p=Path(item['path']);assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],str(p)
    gate=json.loads((B/'review50_acceptance_at_launch.json').read_text())
    from waypoint_review50_gate_52 import validate
    validate(gate['acceptance'])
    launch=json.loads((R/'runs/waypoint_freshness_repeat_52.launch.json').read_text())
    assert gate['acceptance_sha256']==launch['review50_acceptance_sha256']
    runtime=json.loads((B/'runtime.json').read_text())
    assert runtime['configured_sigmas']==[1.,.9,.75,.3,0.]
    assert runtime['three_BF16_sigmas']==[1.,.75,.30078125,0.]
    config=json.loads((B/'resolved_config.json').read_text())
    assert config['global_window']==256 and config['global_pinned_dilation']==8
    assert config['inference_fps']==60 and config['scheduler_sigmas']==[1.,.9,.75,.3,0.]
    inventory=json.loads((B/'quantization_inventory.json').read_text())
    assert inventory['KV_bytes']==1008*2**20
    installation=json.loads((B/'compact_installation.json').read_text())
    assert len(installation)==6 and all(c['num_buckets']==32 and c['pinned_dilation']==8 for c in installation)
    assert inventory['argument']=='fp8w8a8' and inventory['modules'] and len(inventory['KV'])==24
    assert all(x['dtype']=='torch.bfloat16' for x in inventory['KV'])
    gpu=[]
    with (B/'gpu.csv').open() as f:
        for raw in csv.DictReader(f):
            row={k.strip():v.strip() for k,v in raw.items()}
            dt=datetime.datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc)
            gpu.append(dict(unix_ns=round(dt.timestamp()*1e9),**{k:float(row[n].split()[0]) for k,n in [
                ('active','utilization.gpu [%]'),('board_MiB','memory.used [MiB]'),('watts','power.draw [W]'),('sm_MHz','clocks.current.sm [MHz]')]}))
    runs=[];details=[];raw_artifacts=[];checked_frames=0
    files=[B/'review50_acceptance_at_launch.json',R/'runs/waypoint_freshness_repeat_52.launch.json',B/'status.json',B/'gpu.csv',B/'source_manifest.json',B/'runtime.json',B/'resolved_config.json',B/'quantization_inventory.json',Path(__file__)]
    for ordinal,(episode,policy) in enumerate(((467,'ordinary'),(467,'rob'),(466,'rob'),(466,'ordinary'))):
        p=B/f'run{ordinal}.json';d=json.loads(p.read_text());files.append(p)
        assert len(d['history_checks'])==1 and d['history_checks'][0]['frame']==256
        for layer in d['history_checks'][0]['layers']:
            expected=32 if layer['layer'] in [3,7,11,15,19,23] else 16
            assert layer['persistent_blocks']==layer['attended_including_tail']==expected
        assert d['ordinal']==ordinal and d['episode']==episode and d['policy']==policy and 375<=len(d['rows'])<=405
        assert d['conditioning_sha256']==digest(runtime['conditioning'])
        assert d['measured_end_ns']>=d['rows'][-1]['end_ns']
        assert d['measured_wall_seconds']==(d['measured_end_ns']-d['origin_ns'])/1e9
        for key in ('prefix_state','raw_frames'):
            a=d[key];p=Path(a['path']);assert p.stat().st_size==a['bytes'] and sha(p)==a['sha256'];raw_artifacts.append(a)
        saved=torch.load(d['prefix_state']['path'],map_location='cpu',weights_only=True,mmap=True)
        assert saved['episode']==episode and saved['active_schedule']=='four' and saved['runtime']==runtime
        sig=tree_signature(saved['snapshot'])
        assert sig==d['prefix_state_signature'] and digest(sig)==d['prefix_state_sha256']
        for item in d['prefix_KV']:
            tensor=saved['snapshot']['cache'][item['name']]
            assert list(tensor.shape)==item['shape'] and str(tensor.dtype)==item['dtype'] and tensor_sha(tensor)==item['sha256']
        assert int(saved['snapshot']['frame_ts'].item())==137 and saved['snapshot']['pool']['latest']==136
        assert tensor_sha(saved['snapshot']['cuda_rng'])==d['rows'][0]['rng_before']
        del saved,sig,tensor;gc.collect()
        frames=torch.load(d['raw_frames']['path'],map_location='cpu',weights_only=True,mmap=True)
        assert len(frames)==len(d['rows'])
        for rgb,row in zip(frames,d['rows'],strict=True):
            assert rgb.shape==(4,512,1024,3) and rgb.dtype==torch.uint8 and tensor_sha(rgb)==row['rgb_sha256']
            checked_frames+=4
        assert all(a['rng_after']==b['rng_before'] for a,b in zip(d['rows'],d['rows'][1:]))
        out,responses=metrics(d,gpu);runs.append(out);details.append(dict(ordinal=ordinal,episode=episode,events=responses))
        del frames,rgb,d;gc.collect()
    pairs=[]
    for episode in (466,467):
        arm={r['policy']:r for r in runs if r['episode']==episode}
        fixed,calendar=arm['ordinary'],arm['rob']
        phases=[]
        for a,b in zip(fixed['playback'],calendar['playback'],strict=True):
            assert a['phase']==b['phase']
            phases.append(dict(phase=a['phase'],ordinary_repeat=a['repeated_slots'],rob_repeat=b['repeated_slots'],
                ordinary_drop=a['dropped_frames'],rob_drop=b['dropped_frames'],
                rob_minus_ordinary_mean_admission_age_ms=b['frame_age_from_admission_ms']['mean']-a['frame_age_from_admission_ms']['mean'],
                rob_minus_ordinary_mean_arrival_to_carrying_frame_ms=b['arrival_to_first_carrying_batch_ms']['mean']-a['arrival_to_first_carrying_batch_ms']['mean'],
                rob_minus_ordinary_p95_arrival_to_carrying_frame_ms=b['arrival_to_first_carrying_batch_ms']['p95']-a['arrival_to_first_carrying_batch_ms']['p95']))
        pairs.append(dict(episode=episode,phases=phases,rob_service_fps_percent=(calendar['service_fps']/fixed['service_fps']-1)*100))
    result=dict(status='completed_repeat52_analysis',protocol_sha256=PROTOCOL_SHA,runs=runs,pairs=pairs,
        exact_input_accounting_checks=sum(len(r['events']) for r in details),raw_RGB_frames_hashchecked=checked_frames,
        prefix_restore_audits=4,distinct_prefixes=2,
        complete_P8_work_per_run=[sum(expected_parts(i,r['policy']) for i in range(137,137+r['blocks'])) for r in runs],
        raw_artifacts=list({a['path']:a for a in raw_artifacts}.values()),
        new_raw_artifact_bytes=sum(a['bytes'] for a in raw_artifacts if '/waypoint_freshness_repeat_52/' in a['path']),
        extra_ROB_runs=2,new_quality_scores=0,CUDA_initialized=False,
        all_policies_steady_phases_lossless=all(not p['repeated_slots'] and not p['dropped_frames'] for r in runs for p in r['playback']),
        scope=['Actual causal ordinary calendar vs one-parent progressive ROB; no predicted user controls.',
               'Both arms share same one CPU batch staging and FIFO4; input source/admission times differ causally with scheduling.',
               'ServiceFPS includes the output-slot gate inside generation; gate waiting may overlap already launched GPU work. Wall pacing is separate; not displayFPS or speedup.',
               'Carrying-frame latency is trace reconstruction, not verified semantic/physical visible action response.',
               'Ordinary guards identical46; ROB guard costs frozen from48 one-parent calibration. No guard search or retrospective rescheduling.',
               'Preserved fulltrace frame256 synchronous history audit and allcosts; steady window9to24s predefined.',
               'New FP8/extended history outputs not human certified; review32 scores not transferred.',
               'One balanced pair per trajectory, one initial scene; no inference of statistical stability.'])
    assert not torch.cuda.is_initialized()
    O.mkdir(exist_ok=False)
    (O/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (O/'event_waits.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files],raw_artifacts=raw_artifacts),indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='raw_artifacts'},allow_nan=False))


if __name__=='__main__':main()

