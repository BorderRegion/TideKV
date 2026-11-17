"""Hand-computable checks for accepted frames, drain, cancellation and exclusions."""
import copy
import json
from analyze_fresh_live_95 import analyze


def fixture():
    arms=['native_four','external_tf','row_protected','tide_protected','row_cancel','tide_cancel']
    runs=[]
    for rnd in range(4):
        for arm in arms:
            inputs=[dict(input_id=0,arrived_ns=0,admitted_ns=100000000),
                    dict(input_id=1,arrived_ns=500000000,admitted_ns=600000000)]
            chunks=[dict(index=i,frames=4,input=inputs[min(i,1)],cpu_ready_ns=t-10000000,
                         released_ns=t,attempts=1) for i,t in enumerate([200000000,650000000,1100000000])]
            attempts=[dict(index=i,attempt=0,input=c['input'],cpu_ready_ns=c['cpu_ready_ns'],
                rejected=False,policy=dict(active_tokens=[1,0,0,0]),private_KV_copy_bytes=0,
                auxiliary_snapshot_bytes=0,stream_interval_ms=dict(snapshot=.1)) for i,c in enumerate(chunks)]
            if arm.endswith('cancel'):
                chunks[1]['attempts']=2;attempts[1]['attempt']=1
                attempts.insert(1,dict(index=1,attempt=0,input=inputs[0],cpu_ready_ns=570000000,
                    rejected=True,observed_new_input=inputs[1],policy=dict(active_tokens=[1,0,0,0]),
                    private_KV_copy_bytes=0,auxiliary_snapshot_bytes=0,
                    stream_interval_ms=dict(snapshot=.1,recovery=.2),recovery_KV_copy_payload_bytes=0))
            runs.append(dict(round=rnd,arm=arm,input_origin_ns=0,drained_ns=1200000000,
                chunks=chunks,attempts=attempts,input_events=inputs,service_fps=8.,complete_cycle_fps=10.,
                response_misses=0,observed_cancellations=int(arm.endswith('cancel')),
                window_new_torch_graphs=0,window_new_triton_kernels=0,
                window_attention_delta=[dict(forbidden_bench_calls=0)],timing_eligible=rnd>0,
                peak_allocated_bytes=1024,peak_private_snapshot_bytes=0,
                snapshot_KV_payload_bytes=0,undo_KV_payload_bytes=0,model_calls_per_accepted_chunk=len(attempts)/3))
    return dict(status='completed_fresh_live',protected_warmup_qualification_passed=True,
        protocol=dict(arm_config={a:{} for a in arms},window_seconds=1,response_budget_ms=200,round_orders=[arms]*4),
        source_sha256={},protocol_sha256='synthetic',runs=runs)


def main():
    x=fixture();out=analyze(x)
    for arm in out['arms'].values():
        assert arm['valid_runs']==3
        assert arm['median']['fps']==8 and arm['median']['complete_cycle_fps']==10
        assert arm['median']['response_p95_ms']==150 and arm['response_misses']==0
    assert out['arms']['tide_cancel']['observed_cancellations']==3
    assert out['arms']['tide_cancel']['median']['model_calls_per_accepted_chunk']==4/3
    # Rejected drafts and the post-window accepted chunk must not inflate fixed-windowFPS.
    assert out['arms']['tide_cancel']['median']['fps']==out['arms']['external_tf']['median']['fps']
    polluted=copy.deepcopy(x);r=next(r for r in polluted['runs'] if r['round']==1 and r['arm']=='tide_protected')
    r.update(window_new_torch_graphs=1,timing_eligible=False)
    y=analyze(polluted);assert len(y['excluded_runs'])==1 and y['arms']['tide_protected']['valid_runs']==2
    missing=copy.deepcopy(x);r=next(r for r in missing['runs'] if r['round']==1 and r['arm']=='native_four')
    for c in r['chunks']:c['input']=r['input_events'][0]
    for a in r['attempts']:a['input']=r['input_events'][0]
    r['response_misses']=1
    z=analyze(missing);assert z['arms']['native_four']['missing_outputs']==1
    corrupted=copy.deepcopy(x);corrupted['runs'][0]['service_fps']=12.
    try:analyze(corrupted)
    except AssertionError:pass
    else:raise AssertionError('Inflated fixed-windowFPS accepted')
    print(json.dumps(dict(status='passed_hand_computable_metrics',cases=[
        '8 accepted fixed-windowFPS vs10 complete-cycleFPS',
        'Rejected work counted in calls but never outputframes',
        '150ms response and200msdeadline',
        'Compilation-contaminated window excluded with smaller pairing count',
        'Unrepresented input counted missing/late',
        'Inflated storedFPS rejected'])))


if __name__=='__main__':main()
