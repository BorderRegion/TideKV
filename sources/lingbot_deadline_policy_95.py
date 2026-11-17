"""Shared current-input deadline gate and irreversible publication fence.

Cost estimates describe observed computation, never future user controls.
Predicted deadline feasibility is a heuristic to measure, not a guarantee.
"""
import math


def choose(*,mode,attempt,current_input_id,latest_input_id,arrived_ns,now_ns,
           deadline_ms,current_attempt_ms,clean_ms,recovery_ms,retained_roll_saving_ms):
    assert mode in {'none','greedy','deadline'} and attempt in (0,1)
    assert latest_input_id >= current_input_id and arrived_ns <= now_ns
    values=[deadline_ms,current_attempt_ms,clean_ms,recovery_ms,retained_roll_saving_ms]
    assert all(math.isfinite(v) and v>=0 for v in values) and deadline_ms>0
    age=(now_ns-arrived_ns)/1e6
    normal=age+clean_ms+current_attempt_ms
    retry=age+recovery_ms+max(0.,current_attempt_ms-retained_roll_saving_ms)
    superseded=latest_input_id!=current_input_id
    if mode=='none':reject=False;reason='no_cancellation'
    elif not superseded:reject=False;reason='input_current'
    elif attempt:reject=False;reason='one_retry_limit'
    elif mode=='greedy':reject=True;reason='superseded'
    elif normal<=deadline_ms:reject=False;reason='normal_completion_predicted_on_time'
    elif retry>deadline_ms:reject=False;reason='neither_path_predicted_on_time'
    else:reject=True;reason='retry_predicted_to_rescue_deadline'
    return dict(reject=reject,reason=reason,mode=mode,latest_input_id=latest_input_id,
                input_age_ms=age,deadline_ms=deadline_ms,predicted_normal_response_ms=normal,
                predicted_retry_response_ms=retry,current_attempt_ms=current_attempt_ms,
                clean_estimate_ms=clean_ms,recovery_estimate_ms=recovery_ms,
                retained_roll_saving_estimate_ms=retained_roll_saving_ms)


class PublicationFence:
    """Accepted RGB may publish before clean work; rollback then becomes illegal."""
    def __init__(self,checkpoint):
        self.checkpoint=checkpoint
        self.state='unpublished'

    def abort(self):
        assert self.state=='unpublished' and self.checkpoint is not None
        self.checkpoint.abort()
        self.state='aborted'

    def publish(self):
        assert self.state=='unpublished'
        self.state='published_waiting_clean'

    def retire_after_clean_enqueue(self):
        assert self.state=='published_waiting_clean'
        if self.checkpoint is not None:
            self.checkpoint.commit()
        self.state='retired'
        self.checkpoint=None


def checks():
    common=dict(mode='deadline',attempt=0,current_input_id=0,latest_input_id=1,
                arrived_ns=0,now_ns=40_000_000,deadline_ms=200.,current_attempt_ms=110.,
                clean_ms=60.,recovery_ms=1.,retained_roll_saving_ms=10.)
    decision=choose(**common)
    assert decision['reject'] and decision['predicted_normal_response_ms']==210. and decision['predicted_retry_response_ms']==141.
    # Equality at the normal deadline preserves the already completed output.
    assert not choose(**(common|dict(now_ns=30_000_000)))['reject']
    # Equality at the retry deadline permits the bounded retry.
    assert choose(**(common|dict(now_ns=99_000_000)))['reject']
    assert not choose(**(common|dict(now_ns=100_000_000)))['reject']
    assert not choose(**(common|dict(attempt=1)))['reject']
    assert not choose(**(common|dict(latest_input_id=0)))['reject']
    assert choose(**(common|dict(mode='greedy',now_ns=1_000_000)))['reject']
    assert not choose(**(common|dict(mode='none')))['reject']
    class Checkpoint:
        def __init__(self):self.aborted=self.committed=0
        def abort(self):self.aborted+=1
        def commit(self):self.committed+=1
    cp=Checkpoint();f=PublicationFence(cp);f.publish()
    try:f.abort()
    except AssertionError:pass
    else:raise AssertionError('Published output was rolled back')
    assert cp.aborted==cp.committed==0
    f.retire_after_clean_enqueue();assert cp.committed==1 and f.state=='retired'
    for op in [f.publish,f.abort,f.retire_after_clean_enqueue]:
        try:op()
        except AssertionError:pass
        else:raise AssertionError('Resolved publication was reused')
    cp=Checkpoint();f=PublicationFence(cp);f.abort();assert cp.aborted==1 and cp.committed==0
    try:f.publish()
    except AssertionError:pass
    else:raise AssertionError('Rejected output was published')
    f=PublicationFence(None);f.publish();f.retire_after_clean_enqueue()
    return dict(schema='external95_deadline_policy_CPU_checks/v1',passed=True,
                deadline_boundary_cases=True,one_retry_bound=True,published_output_cannot_abort=True,
                no_checkpoint_control_supported=True,CUDA_used=False)


if __name__=='__main__':
    import json
    print(json.dumps(checks()))
