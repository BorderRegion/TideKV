"""Independent causal admission, cancellation-cost boundary and response audit."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path
from lingbot_irregular_inputs_01 import timeline as irregular_timeline


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root):
    batch=json.loads((root/'status.json').read_text())
    assert batch['status']=='completed_actual_arrival_cancellation_batch'
    runs=[];sources={}
    for scene in ['00','01']:
        path=root/f'scene{scene}'/'status.json';data=json.loads(path.read_text())
        assert data['status']=='completed_actual_arrival_cancellation_screen'
        sources[str(path)]=sha(path)
        for name,digest in data['source_sha256'].items():assert sha(path.parent/'sources'/name)==digest
        rows=data['policy_runs'];assert len(rows)==54
        schedule=data.get('input_schedule','periodic')
        assert schedule in ['periodic','irregular']
        ids=[0.0,.125,.25,.375] if schedule=='periodic' else [0,1,2,3]
        def schedule_key(row):return row['phase_offset_seconds'] if schedule=='periodic' else row['trace_id']
        expected={(rnd,p,m,ph) for rnd in range(3) for p in ['one_retain_p4','one_retain_p8']
                  for m in ['ordinary','snapshot_only','cancel_stale']
                  for ph in ([ids[0]] if rnd==0 else ids)}
        assert {(r['round'],r['policy'],r['mode'],schedule_key(r)) for r in rows}==expected
        reference=rows[0]
        for r in rows:
            assert r['host_copy_before_finalize'] and not r['actual_display_measured'] and not r['independent_quality_accepted']
            assert r['rng_before']==reference['rng_before'] and r['rng_after']==reference['rng_after']
            assert [c['sha256'] for c in r['chunks'][:18]]==[c['sha256'] for c in reference['chunks'][:18]]
            assert r['timing_eligible']==(r['round']>0)
            if r['round']:assert r['newly_compiled_graphs']==0
            chunks=r['chunks'];events=r['input_events'];attempts=r['attempts'];checks=r['predecode_checks']
            assert [c['index'] for c in chunks]==list(range(48))
            assert [c['frames'] for c in chunks]==[1]+[4]*47
            assert [e['input_id'] for e in events]==list(range(6))
            origin=r['input_clock_origin_ns']
            if schedule=='irregular':
                timeline=irregular_timeline(r['trace_id'])
                assert r['input_schedule']==schedule and r['phase_offset_seconds'] is None
                assert r['input_timeline_seconds_yaw']==[list(v) for v in timeline]
            else:
                timeline=tuple((i*.5+(r['phase_offset_seconds'] if i else 0),y)
                    for i,y in enumerate([0,.12,.24,.12,-.12,0]))
            for i,e in enumerate(events):
                assert e['scheduled_ns']==origin+round(timeline[i][0]*1e9)
                assert e['yaw_radians']==timeline[i][1]
                assert e['arrived_ns']>=e['scheduled_ns']
            def verify_observation(o):
                latest=max((e for e in events if e['arrived_ns']<=o['admitted_ns']),key=lambda e:e['input_id'])
                assert all(o[k]==v for k,v in latest.items())
                assert o['scheduled_ns']<=o['arrived_ns']<=o['admitted_ns']
            for i,c in enumerate(chunks):
                aa=[a for a in attempts if a['index']==i]
                assert len(aa) in [1,2] and [a['attempt'] for a in aa]==list(range(len(aa)))
                assert not aa[-1]['cancelled'] and c['accepted_attempt']==aa[-1]['attempt']
                assert aa[-1]['generate_returned_ns']<=c['released_ns']<=c['finalized_ns']
                if i<18:
                    assert len(aa)==1 and aa[0]['input'] is None
                    continue
                for a in aa:
                    verify_observation(a['input']);assert a['input']['admitted_ns']<=a['started_ns']
                    assert chunks[i-1]['finalized_ns']<=a['input']['admitted_ns']
                assert c['input']==aa[-1]['input']
                if len(aa)==2:
                    assert r['mode']=='cancel_stale' and aa[0]['cancelled']
                    assert aa[0]['recovery_done_ns']<=aa[1]['input']['admitted_ns']
                cc=[v for v in checks if v['index']==i]
                if r['mode']=='ordinary':assert not cc
                else:
                    assert len(cc)==len(aa)
                    for a,v in zip(aa,cc,strict=True):
                        verify_observation(v['observed'])
                        assert v['attempt']==a['attempt'] and v['original_input_id']==a['input']['input_id']
                        assert a['started_ns']<=v['observed']['admitted_ns']
                        assert v['stale']==(v['observed']['input_id']!=a['input']['input_id'])
                        assert v['cancel']==(r['mode']=='cancel_stale' and v['stale'] and a['attempt']==0)
                        assert a['cancelled']==v['cancel']
                        end=a['recovery_done_ns'] if a['cancelled'] else a['generate_returned_ns']
                        assert v['observed']['admitted_ns']<=end
            cancelled=[a for a in attempts if a['cancelled']]
            assert len(cancelled)==len(r['abort_rows'])
            for a,b in zip(cancelled,r['abort_rows'],strict=True):
                assert a['index']==b['index'] and b['decoder_skipped'] and not b['finalized'] and b['private_rng_restored']
            period=4 if r['policy']=='one_retain_p4' else 8;positions=[]
            assert len(r['policy_rows'])==48
            for i,p in enumerate(r['policy_rows']):
                refresh=i<18 or (i-18)%period==0
                if refresh:
                    if len(positions)==18:positions.pop(6)
                    positions.append(i)
                assert p['index']==i and p['steps']==(4 if i<18 else 1)
                assert p['kv_transition']==('clean' if refresh else 'retain_prior_clean_history')
                assert p['committed_key_positions']==positions
            responses=[]
            for e,stored in zip(events[1:],r['input_responses'],strict=True):
                match=[c for c in chunks[18:] if c['input']['input_id']==e['input_id']]
                first=min(match,key=lambda c:c['released_ns']) if match else None
                latency=(first['released_ns']-e['arrived_ns'])/1e6 if first else None
                scheduled=(first['released_ns']-e['scheduled_ns'])/1e6 if first else None
                assert stored['arrival_to_conditioned_host_frame_ms']==latency
                assert stored['scheduled_to_conditioned_host_frame_ms']==scheduled
                assert stored['missing_conditioned_output']==(first is None)
                miss=first is None or latency>200
                assert stored['arrival_budget_exceeded']==miss
                responses.append(dict(input_id=e['input_id'],missing=first is None,latency_ms=latency,
                    scheduled_latency_ms=scheduled,miss_200ms=miss,scheduled_miss_200ms=first is None or scheduled>200))
            frames=sum(c['frames'] for c in chunks[18:] if c['released_ns']<=origin+3_000_000_000)
            assert frames==r['host_frames_ready_in_request_window']
            assert chunks[-1]['released_ns']-origin>=3_000_000_000
            assert r['final_work_done_ns']==chunks[-1]['finalized_ns']
            if r['timing_eligible']:
                runs.append(dict(scene=scene,round=r['round'],policy=r['policy'],mode=r['mode'],phase=r['phase_offset_seconds'],
                    input_schedule=schedule,trace_id=r.get('trace_id'),
                    responses=responses,cancellations=len(cancelled),frames_in_3s=frames,
                    peak_allocated_bytes=r['peak_allocated_bytes'],
                    max_host_chunk_gap_ms=max((c['released_ns']-chunks[c['index']-1]['released_ns'])/1e6 for c in chunks[18:]),
                    whole_runtime_through_finalization_seconds=(r['final_work_done_ns']-r['run_origin_ns'])/1e9,
                    discarded_attempt_and_recovery_ms=sum((a['recovery_done_ns']-a['started_ns'])/1e6 for a in cancelled)))
    groups=[]
    for policy in ['one_retain_p4','one_retain_p8']:
        for mode in ['ordinary','snapshot_only','cancel_stale']:
            rr=[r for r in runs if r['policy']==policy and r['mode']==mode];assert len(rr)==16
            ee=[e for r in rr for e in r['responses']];assert len(ee)==80
            lat=[e['latency_ms'] for e in ee if not e['missing']]
            groups.append(dict(policy=policy,mode=mode,events=80,missing=sum(e['missing'] for e in ee),
                misses_200ms=sum(e['miss_200ms'] for e in ee),
                scheduled_misses_200ms=sum(e['scheduled_miss_200ms'] for e in ee),
                median_latency_ms=statistics.median(lat) if lat else None,max_latency_ms=max(lat) if lat else None,
                cancellations=sum(r['cancellations'] for r in rr),
                frames_in_3s_values=sorted(set(r['frames_in_3s'] for r in rr)),
                max_host_chunk_gap_ms=max(r['max_host_chunk_gap_ms'] for r in rr),
                max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rr)))
    return dict(status='completed_independent_actual_arrival_cancellation_analysis',runs=runs,groups=groups,
        source_sha256=sources,auditor_sha256=sha(Path(__file__)),goal_complete=False,
        limits=['Host conditioned-output readiness only; visual response, Q and actual presentation unverified.',
                'Single-slot cancellation is an ordinary scheduling baseline; no ROB parallelism or speculation-feature gain attributed.',
                'Fixed phase sweep or frozen nonperiodic traces, dependent events within runs; no independent-event confidence intervals.'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=audit(a.root);assert not a.output.exists();a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],groups=report['groups'])))
