"""Hand-computable accepted-work accounting and corruption checks, without CUDA."""
import copy
import json
from analyze_fresh_replay_95 import analyze


def fixture():
    logical=[dict(index=1,attempt=0,rejected=False,input_id=0,yaw_radians=0.),
             dict(index=2,attempt=0,rejected=True,input_id=0,yaw_radians=0.),
             dict(index=2,attempt=1,rejected=False,input_id=1,yaw_radians=.1)]
    policies=[dict(active_tokens=[1,0]) for _ in logical]
    hashes=['accepted1','discarded2','accepted2']
    traces=dict(warmup_chunks=1,traces=[dict(id='trace01',attempts=logical,
        expected_attempt_policies=policies,expected_accepted=[dict(index=a['index'],sha256=h,policy=p)
        for a,h,p in zip(logical,hashes,policies) if not a['rejected']],rng_after='rng')])
    x=dict(status='completed_fresh_replay',warmup_qualification_passed=True,protocol=dict(round_orders=[
        [dict(trace='trace01',arm=a) for a in ['row','tide']],
        [dict(trace='trace01',arm=a) for a in ['tide','row']]]),runs=[],
        protocol_sha256='protocol',traces_sha256='traces',source_sha256={})
    for rnd,order in enumerate(x['protocol']['round_orders']):
        for task in order:
            elapsed=100. if task['arm']=='row' else 80.
            r=dict(round=rnd,trace='trace01',arm=task['arm'],attempts=[],rng_after='rng',accepted_TF_rows=3,
                state_hashes={'all':'equal'},start_ns=1_000_000_000,drained_ns=1_000_000_000+int(elapsed*1e6),
                complete_cost_ms=elapsed,fixed_work_service_fps=8/(elapsed/1000),accepted_frames=8,accepted_chunks=2,
                rejected_attempts=1,window_new_torch_graphs=0,window_new_triton_kernels=0,
                window_attention_delta=[dict(forbidden_bench_calls=0)],timing_eligible=rnd>0,
                peak_allocated_bytes=1000,peak_reserved_bytes=1000)
            for i,(a,h,p) in enumerate(zip(logical,hashes,policies)):
                e=dict(a,sha256=h,policy=p,cpu_ready_ns=1_000_000_000+(i+1)*10_000_000,
                    private_KV_copy_bytes=200 if task['arm']=='row' else 0,auxiliary_snapshot_bytes=100,
                    stream_interval_ms=dict(input=0.,snapshot=1.,generation=8.,copy_wait=1.))
                if a['rejected']:
                    e.update(recovery_finished_ns=e['cpu_ready_ns']+1_000_000,recovery_KV_copy_payload_bytes=1000)
                    e['stream_interval_ms']['recovery']=1.
                else:
                    e.update(released_ns=e['cpu_ready_ns']+1_000_000,frames=4)
                    e['stream_interval_ms']['maintenance']=1.
                r['attempts'].append(e)
            x['runs'].append(r)
    return x,traces


if __name__=='__main__':
    x,t=fixture();a=analyze(x,t)
    assert a['valid_pairs']==1 and a['median_fixed_work_FPS_change_pct']==25.
    assert a['pairs'][0]['saved_total_ms']==20.
    assert all(r['actual_model_calls']==3 and r['accepted_frames']==8 for r in a['rows'])
    excluded=copy.deepcopy(x);r=next(r for r in excluded['runs'] if r['round']==1 and r['arm']=='tide')
    r.update(window_new_triton_kernels=1,timing_eligible=False)
    b=analyze(excluded,t);assert b['valid_pairs']==0 and len(b['excluded_runs'])==1
    detected=[]
    for name in ['FPS','logical_input','discarded_RGB','state','policy']:
        y=copy.deepcopy(x);r=y['runs'][-1]
        if name=='FPS':r['fixed_work_service_fps']+=1
        elif name=='logical_input':r['attempts'][0]['input_id']=99
        elif name=='discarded_RGB':r['attempts'][1]['sha256']='changed'
        elif name=='state':r['state_hashes']['all']='changed'
        else:r['attempts'][0]['policy']['active_tokens']=[1,1]
        try:analyze(y,t)
        except AssertionError:detected.append(name)
        else:raise AssertionError('Corruption was not detected: '+name)
    print(json.dumps(dict(schema='external95_replay_metrics_checks/v1',passed=True,
        hand_computed_fixed_work_FPS_change_percent=25.,saved_ms=20.,discarded_work_counted_but_not_output=True,
        compilation_exclusion=True,detected_corruptions=detected,CUDA_used=False)))
