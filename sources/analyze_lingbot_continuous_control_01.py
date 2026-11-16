"""Wall-clock host cadence and semantic conditioning lag for continuous input."""
import argparse
import bisect
import collections
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
from lingbot_continuous_control_01 import timeline


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values,p):
    values=sorted(values);x=(len(values)-1)*p;lo=math.floor(x);hi=math.ceil(x)
    return values[lo]+(values[hi]-values[lo])*(x-lo)


def weighted_quantile(rows,p):
    total=sum(weight for _,weight in rows);acc=0
    for value,weight in sorted(rows):
        acc+=weight
        if acc>=p*total:return value
    raise AssertionError('Empty weighted sample')


def linear_age_quantile(segments,p):
    """Time quantile of zero mass or linearly growing state-staleness ages."""
    total=sum(width for _,_,width in segments)
    low=0.;high=max(b for _,b,_ in segments)
    for _ in range(50):
        mid=(low+high)/2;below=0.
        for a,b,width in segments:
            below+=width*(float(mid>=a) if a==b else max(0.,min(1.,(mid-a)/(b-a))))
        if below>=p*total:high=mid
        else:low=mid
    return high


def conditioning_lag(events,chunks,start,end):
    event_times=[e['arrived_ns'] for e in events];output_times=[c['released_ns'] for c in chunks]
    assert event_times[0]<=start and output_times[0]<=start<end
    boundaries=sorted({start,end}|{t for t in event_times+output_times if start<t<end})
    angle_area=0.;lag_area=0.;mismatch_ns=0;lag_distribution=[];angle_distribution=[];age_segments=[];age_area=0.
    for left,right in zip(boundaries,boundaries[1:]):
        latest=events[bisect.bisect_right(event_times,left)-1]
        published=chunks[bisect.bisect_right(output_times,left)-1]['input']
        assert published['input_id']<=latest['input_id']
        error=abs(latest['yaw_radians']-published['yaw_radians'])
        different=error>1e-10
        lag=(latest['arrived_ns']-published['arrived_ns'])/1e6 if different else 0.
        assert lag>=0
        width=right-left
        angle_area+=error*width;lag_area+=lag*width;mismatch_ns+=width*int(different)
        lag_distribution.append((lag,width));angle_distribution.append((error*180/math.pi,width))
        if different:
            # A pose can remain valid throughout a long hold. Its original
            # receipt is not the moment it became stale. Find the most recent
            # actual departure from this published conditioning state.
            latest_index=latest['input_id']
            matching=max(i for i in range(latest_index) if abs(events[i]['yaw_radians']-published['yaw_radians'])<=1e-10)
            departed=events[matching+1]['arrived_ns']
            assert departed<=left
            age_left=(left-departed)/1e6;age_right=(right-departed)/1e6
        else:age_left=age_right=0.
        age_area+=(age_left+age_right)/2*width
        age_segments.append((age_left,age_right,width))
    duration=end-start
    return dict(mean_condition_angle_error_deg=angle_area/duration*180/math.pi,
                p95_condition_angle_error_deg=weighted_quantile(angle_distribution,.95),
                mean_condition_receipt_lag_ms=lag_area/duration,
                p95_condition_receipt_lag_ms=weighted_quantile(lag_distribution,.95),
                mean_state_staleness_ms=age_area/duration,
                p95_state_staleness_ms=linear_age_quantile(age_segments,.95),
                max_state_staleness_ms=max(b for _,b,_ in age_segments),
                condition_mismatch_time_fraction=mismatch_ns/duration)


def audit_run(run,protocol):
    assert run['timing_eligible'] and run['newly_compiled_graphs']==0
    assert not run['actual_display_measured'] and not run['independent_quality_accepted']
    begin=protocol['input_start_index'];count=protocol['blocks']
    events=run['input_events'];origin=run['input_clock_origin_ns']
    assert len(events)==151
    for index,(event,(seconds,yaw)) in enumerate(zip(events,timeline(),strict=True)):
        assert event['input_id']==index and event['yaw_radians']==yaw
        assert event['scheduled_ns']==origin+round(seconds*1e9) and event['arrived_ns']>=event['scheduled_ns']
        if index:assert event['arrived_ns']>events[index-1]['arrived_ns']
    event_times=[e['arrived_ns'] for e in events]
    def check_receipt(receipt):
        i=bisect.bisect_right(event_times,receipt['admitted_ns'])-1
        assert i>=0
        assert {k:receipt[k] for k in events[i]}==events[i]
    chunks=run['chunks'];attempts=run['attempts'];policies=run['policy_rows']
    assert len(chunks)==len(attempts)==len(policies)==count
    post={r['index']:r['observed'] for r in run['post_release_observations']}
    dynamic=run['arm']=='p4_defer';decisions=run['decisions']
    assert len(decisions)==(count if dynamic else 0)
    period=8 if run['arm']=='p8_fixed' else 4
    positions=[];repair=False
    for i,(chunk,attempt,policy) in enumerate(zip(chunks,attempts,policies,strict=True)):
        assert chunk['index']==attempt['index']==policy['index']==i
        assert attempt['input']==chunk['input']
        assert attempt['started_ns']<=chunk['released_ns']<=chunk['finalized_ns']
        assert chunk['frames']==(1 if i==0 else 4)
        if i:assert chunks[i-1]['finalized_ns']<=attempt['started_ns']
        if i==begin:
            assert run['positions_at_source_start']==positions and min(positions[6:])>=18
            assert origin>=chunks[i-1]['finalized_ns']
        if i>=begin:
            check_receipt(chunk['input']);check_receipt(post[i])
            assert chunks[i-1]['finalized_ns']<=chunk['input']['admitted_ns']<=attempt['started_ns']
            assert chunk['released_ns']<=post[i]['admitted_ns']<=chunk['finalized_ns']
        planned=i<18 or (i-18)%period==0 or repair
        stale=i>=18 and post[i]['input_id']>chunk['input']['input_id']
        defer=dynamic and planned and not repair and stale
        clean=planned and not defer
        if dynamic:
            decision=decisions[i]
            assert decision['planned_refresh']==planned and decision['forced_refresh']==repair
            assert decision['deferred']==defer and decision['actual_refresh']==clean
            if i>=18:assert decision['observed']['admitted_ns']==post[i]['admitted_ns']
        assert policy['steps']==(4 if i<18 else 1)
        assert policy['kv_transition']==('clean' if clean else 'retain_prior_clean_history')
        if clean:
            if len(positions)==18:positions.pop(6)
            positions.append(i)
        assert policy['committed_key_positions']==positions
        repair=defer
    assert chunks[-1]['released_ns']>=origin+round(protocol['input_seconds']*1e9)
    start,end=[origin+round(t*1e9) for t in protocol['evaluation_seconds']]
    duration=(end-start)/1e9
    measured=[c for c in chunks[begin:] if start<=c['released_ns']<end]
    assert measured
    budget=4/30*1000
    gaps=[];overdue_ns=0
    for i in range(begin+1,count):
        previous=chunks[i-1];current=chunks[i];attempt=attempts[i]
        left=previous['released_ns'];right=current['released_ns']
        overdue_ns+=max(0,min(right,end)-max(start,left+round(4/30*1e9)))
        if not start<=right<end:continue
        finalize=(previous['finalized_ns']-left)/1e6
        admission=(attempt['started_ns']-previous['finalized_ns'])/1e6
        generate=(right-attempt['started_ns'])/1e6
        gap=(right-left)/1e6
        assert abs(gap-finalize-admission-generate)<1e-6
        gaps.append(dict(index=i,gap_ms=gap,previous_transition=policies[i-1]['kv_transition'],
                         previous_finalize_ms=finalize,admission_ms=admission,generation_decode_copy_ms=generate,
                         excess_ms=max(0,gap-budget)))
    stages={}
    for transition in ['clean','retain_prior_clean_history']:
        selected=[g for g in gaps if g['previous_transition']==transition]
        assert selected
        stages[transition]=dict(gaps=len(selected),over_budget=sum(g['gap_ms']>budget for g in selected),
            total_excess_ms=sum(g['excess_ms'] for g in selected),
            median_gap_ms=statistics.median(g['gap_ms'] for g in selected),
            median_previous_finalize_ms=statistics.median(g['previous_finalize_ms'] for g in selected),
            median_generation_decode_copy_ms=statistics.median(g['generation_decode_copy_ms'] for g in selected))
    measured_indices={c['index'] for c in measured}
    used_ids={c['input']['input_id'] for c in chunks[begin:]}
    sampled_events=sum(e['input_id'] in used_ids for e in events)
    row=dict(round=run['round'],arm=run['arm'],frames=sum(c['frames'] for c in measured),
             fps=sum(c['frames'] for c in measured)/duration,output_blocks=len(measured),
             gap_mean_ms=statistics.mean(g['gap_ms'] for g in gaps),gap_p95_ms=quantile([g['gap_ms'] for g in gaps],.95),
             gap_max_ms=max(g['gap_ms'] for g in gaps),gap_over_budget_fraction=sum(g['gap_ms']>budget for g in gaps)/len(gaps),
             producer_gap_overdue_time_fraction=overdue_ns/(end-start),gap_budget_ms=budget,
             gap_excess_stages=stages,
             clean_refreshes_in_window=sum(policies[i]['kv_transition']=='clean' for i in measured_indices),
             deferrals_in_window=sum(d['deferred'] for d in decisions if d['index'] in measured_indices),
             forced_refreshes_in_window=sum(d['forced_refresh'] for d in decisions if d['index'] in measured_indices),
             input_changes_admitted=sampled_events,input_changes_coalesced=len(events)-sampled_events,
             dispatch_lag_p95_ms=quantile([(e['arrived_ns']-e['scheduled_ns'])/1e6 for e in events],.95),
             dispatch_lag_max_ms=max((e['arrived_ns']-e['scheduled_ns'])/1e6 for e in events),
             peak_allocated_bytes=run['peak_allocated_bytes'],peak_reserved_bytes=run['peak_reserved_bytes'],
             **conditioning_lag(events,chunks[begin:],start,end))
    return row


def main(root,output):
    batch=json.loads((root/'status.json').read_text());assert batch['status']=='completed_continuous_control_batch'
    protocol_path=root/'scene00'/'Lingbot_Continuous_Control_01_protocol.json'
    protocol=json.loads(protocol_path.read_text());rows=[];sources=[]
    for scene in protocol['scenes']:
        path=root/f'scene{scene}'/'status.json';d=json.loads(path.read_text())
        assert d['status']=='completed_continuous_control_qualification' and d['protocol_sha256']==sha(protocol_path)
        sources.append(dict(path=str(path),sha256=sha(path)))
        assert len(d['runs'])==9
        for run in d['runs']:
            if run['round']>0:rows.append(dict(scene=scene,**audit_run(run,protocol)))
    assert len(rows)==12
    scalar_metrics=['fps','gap_mean_ms','gap_p95_ms','gap_max_ms','gap_over_budget_fraction','producer_gap_overdue_time_fraction',
        'mean_condition_angle_error_deg','p95_condition_angle_error_deg','mean_condition_receipt_lag_ms','p95_condition_receipt_lag_ms',
        'mean_state_staleness_ms','p95_state_staleness_ms','max_state_staleness_ms',
        'condition_mismatch_time_fraction','clean_refreshes_in_window','deferrals_in_window','forced_refreshes_in_window',
        'dispatch_lag_p95_ms','dispatch_lag_max_ms']
    groups=[];paired=[]
    for scene in protocol['scenes']:
        for arm in protocol['arms']:
            selected=[r for r in rows if r['scene']==scene and r['arm']==arm];assert len(selected)==2
            groups.append(dict(scene=scene,arm=arm,runs=2,
                means={k:statistics.mean(r[k] for r in selected) for k in scalar_metrics},
                max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in selected),
                gap_excess_stages={key:{'gaps':sum(r['gap_excess_stages'][key]['gaps'] for r in selected),
                    'over_budget':sum(r['gap_excess_stages'][key]['over_budget'] for r in selected),
                    'total_excess_ms':sum(r['gap_excess_stages'][key]['total_excess_ms'] for r in selected),
                    'mean_run_median_gap_ms':statistics.mean(r['gap_excess_stages'][key]['median_gap_ms'] for r in selected)}
                    for key in ['clean','retain_prior_clean_history']}))
        for rnd in [1,2]:
            ref=next(r for r in rows if (r['scene'],r['round'],r['arm'])==(scene,rnd,'p4_fixed'))
            for arm in ['p4_defer','p8_fixed']:
                alt=next(r for r in rows if (r['scene'],r['round'],r['arm'])==(scene,rnd,arm))
                paired.append(dict(scene=scene,round=rnd,arm=arm,reference='p4_fixed',
                    fps_ratio=alt['fps']/ref['fps'],gap_over_budget_fraction_delta=alt['gap_over_budget_fraction']-ref['gap_over_budget_fraction'],
                    condition_angle_error_ratio=alt['mean_condition_angle_error_deg']/ref['mean_condition_angle_error_deg'],
                    condition_receipt_lag_ratio=alt['mean_condition_receipt_lag_ms']/ref['mean_condition_receipt_lag_ms'],
                    state_staleness_ratio=alt['mean_state_staleness_ms']/ref['mean_state_staleness_ms']))
    result=dict(status='completed_continuous_control_analysis',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(protocol_path),analyzer_sha256=sha(Path(__file__)),sources=sources,runs=rows,groups=groups,paired=paired,
        metrics_scope='Host publication and exact received-conditioning metadata only; no physical display or visualQ inference.',
        semantic_age_definition='Age starts when the actually delivered state most recently departed from the currently published pose, not at the original receipt of that pose. Receipt lag is retained only as the preregistered timestamp-difference diagnostic.',
        limits=['Two timed repeats per scene/arm qualify a workload, not independent population-level evidence.',
                'All groups use latest-state coalescing; coalesced inputs are not failed requests.',
                'Angular/receipt lag is zero when current and published conditioning poses match, including holds and returns.',
                'Host-gap thresholds are four-frame30FPS producer budgets; a real display buffer could change visible gaps and latency.',
                'P4/P8 and deferral retain different historical states; this is not an equal-Q method comparison.'])
    output.mkdir(parents=True,exist_ok=False)
    (output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    summary={k:result[k] for k in result if k!='runs'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


def check():
    second=10**9
    events=[dict(input_id=i,arrived_ns=i*second,yaw_radians=yaw) for i,yaw in enumerate([0.,.1,0.])]
    chunks=[dict(released_ns=0,input=events[0]),dict(released_ns=3*second,input=events[2])]
    result=conditioning_lag(events,chunks,0,3*second)
    assert abs(result['mean_condition_angle_error_deg']-(.1/3)*180/math.pi)<1e-9
    assert abs(result['mean_condition_receipt_lag_ms']-1000/3)<1e-9
    assert result['condition_mismatch_time_fraction']==1/3
    assert result['p95_condition_receipt_lag_ms']==1000
    assert abs(result['mean_state_staleness_ms']-500/3)<1e-9
    assert abs(result['p95_state_staleness_ms']-850)<1e-6
    assert result['max_state_staleness_ms']==1000
    print('CPU semantic lag check passed: same-pose holds/returns are fresh; onset age begins at departure, not original receipt')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--cpu-check',action='store_true')
    a=p.parse_args()
    if a.cpu_check:check()
    else:assert a.root and a.output;main(a.root,a.output)
