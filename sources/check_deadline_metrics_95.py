"""Independent hand-worked timing and decision checks; no GPU/model execution."""
import copy
import json
from analyze_deadline_live_95 import analyze


def fixture():
    arms = ['native_four', 'external_tf', 'row_greedy', 'tide_greedy',
            'row_deadline', 'tide_deadline']
    config = {a: dict(policy='deadline' if a.endswith('deadline') else
                     'greedy' if a.endswith('greedy') else 'none',
                     protection='tide' if a.startswith('tide') else
                     'row' if a.startswith('row') else 'none') for a in arms}
    calibration = {key: dict(initial_clean_ms=60., recovery_ms=recovery,
                             retained_roll_saving_ms=saving)
                   for key, recovery, saving in [('none', 0., 0.), ('row', 16., 0.), ('tide', 1., 10.)]}
    runs = []
    for rnd in range(4):
        for arm in arms:
            spec = config[arm]
            cost = calibration[spec['protection']]
            inputs = [dict(input_id=0, arrived_ns=0, admitted_ns=100_000_000),
                      dict(input_id=1, arrived_ns=500_000_000, admitted_ns=560_000_000)]
            chunks = [dict(index=i, frames=4, input=inputs[min(i, 1)],
                           cpu_ready_ns=t-10_000_000, released_ns=t, attempts=1,
                           clean_enqueue_started_ns=t+1_000_000,
                           clean_enqueue_finished_ns=t+10_000_000,
                           publication_fence_retired=True)
                      for i, t in enumerate([200_000_000, 700_000_000, 1_100_000_000])]
            attempts = []

            def attempt(index, number, held, latest, ready, started, reject=False):
                # Hand calculation, deliberately not calling the policy implementation.
                age = (ready-latest['arrived_ns'])/1e6
                duration = (ready-started)/1e6
                reason = ('superseded' if spec['policy']=='greedy' else
                          'retry_predicted_to_rescue_deadline') if reject else (
                          'no_cancellation' if spec['policy']=='none' else 'input_current')
                decision = dict(reject=reject, reason=reason, mode=spec['policy'],
                    latest_input_id=latest['input_id'], input_age_ms=age, deadline_ms=200.,
                    predicted_normal_response_ms=age+60.+duration,
                    predicted_retry_response_ms=age+cost['recovery_ms']+max(0.,duration-cost['retained_roll_saving_ms']),
                    current_attempt_ms=duration, clean_estimate_ms=60.,
                    recovery_estimate_ms=cost['recovery_ms'],
                    retained_roll_saving_estimate_ms=cost['retained_roll_saving_ms'])
                item = dict(index=index, attempt=number, input=held, observed_latest_input=latest,
                    cpu_ready_ns=ready, attempt_started_ns=started, decision_observed_ns=ready,
                    rejected=reject, decision=decision, policy=dict(active_tokens=[1,0,0,0]),
                    private_KV_copy_bytes=0, auxiliary_snapshot_bytes=0,
                    stream_interval_ms=dict(snapshot=.1))
                if reject:
                    item.update(observed_new_input=latest, recovery_KV_copy_payload_bytes=0)
                    item['stream_interval_ms']['recovery']=cost['recovery_ms']
                return item

            for i, c in enumerate(chunks):
                number = 0
                if i==1 and spec['policy']!='none':
                    attempts.append(attempt(i, 0, inputs[0], inputs[1], 570_000_000, 460_000_000, True))
                    c['attempts']=2
                    number=1
                ready=c['cpu_ready_ns']
                attempts.append(attempt(i, number, c['input'], c['input'], ready,
                                        max(c['input']['admitted_ns'], ready-110_000_000)))
            runs.append(dict(round=rnd, arm=arm, input_origin_ns=0, drained_ns=1_200_000_000,
                chunks=chunks, attempts=attempts, input_events=inputs,
                service_fps=8., complete_cycle_fps=10., response_misses=0,
                observed_cancellations=int(spec['policy']!='none'),
                window_new_torch_graphs=0, window_new_triton_kernels=0,
                window_attention_delta=[dict(forbidden_bench_calls=0)], timing_eligible=rnd>0,
                peak_allocated_bytes=1024, peak_private_snapshot_bytes=0,
                snapshot_KV_payload_bytes=0, undo_KV_payload_bytes=0,
                model_calls_per_accepted_chunk=len(attempts)/3))
    return dict(status='completed_deadline_live', protected_warmup_qualification_passed=True,
        protocol=dict(arm_config=config, cost_calibration=calibration, window_seconds=1,
                      response_budget_ms=200, round_orders=[arms]*4,
                      comparisons=[['row_deadline','tide_deadline','Synthetic matched comparison']]),
        source_sha256={}, protocol_sha256='synthetic', runs=runs)


def checks():
    x=fixture()
    out=analyze(x)
    for arm in out['arms'].values():
        assert arm['valid_runs']==3
        assert arm['median']['fps']==8 and arm['median']['complete_cycle_fps']==10
        assert arm['median']['response_p95_ms']==200 and arm['response_misses']==0
    for name in ['row_deadline', 'tide_deadline']:
        assert out['arms'][name]['predicted_deadline_rescue_attempts']==3
        assert out['arms'][name]['predicted_rescues_actually_on_time']==3
        assert out['arms'][name]['median']['model_calls_per_accepted_chunk']==4/3
    assert out['comparisons'][0]['median']['complete_cycle_FPS_change_pct']==0
    for corrupt in ['fps', 'callback_order', 'prediction', 'fence']:
        y=copy.deepcopy(x); r=y['runs'][0]
        if corrupt=='fps':r['service_fps']=12.
        elif corrupt=='callback_order':r['chunks'][0]['clean_enqueue_started_ns']=1
        elif corrupt=='prediction':r['attempts'][0]['decision']['predicted_retry_response_ms']+=1
        elif corrupt=='fence':r['chunks'][0]['publication_fence_retired']=False
        try:analyze(y)
        except AssertionError:pass
        else:raise AssertionError('Corruption accepted: '+corrupt)
    y=copy.deepcopy(x); r=next(r for r in y['runs'] if r['round']==1 and r['arm']=='tide_deadline')
    r.update(window_new_triton_kernels=1,timing_eligible=False)
    z=analyze(y)
    assert len(z['excluded_runs'])==1 and z['comparisons'][0]['matched_rounds']==2
    return dict(schema='external95_deadline_metrics_CPU/v1', passed=True,
        checks=['8 fixed-windowFPS and10 complete-cycleFPS',
                'Rejected draft costs count; rejected frames do not',
                '200ms equality is on time; manual rescue estimates196ms and171ms',
                'Stored FPS, publication order, prediction and fence corruption rejected',
                'Triton-contaminated window excluded from paired estimate'], CUDA_used=False)


if __name__=='__main__':
    print(json.dumps(checks(),indent=2))
