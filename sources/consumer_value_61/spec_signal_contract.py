"""Causal, version-bound auxiliary signals. Scores are not quality guarantees."""
from dataclasses import dataclass, asdict
import time


@dataclass(frozen=True)
class SignalIdentity:
    session_id: str
    candidate_id: str
    chunk: int
    history_epoch: int
    parent_version: str
    input_watermark: int
    model_fingerprint: str
    feature_version: str = 'self_draft_signal_v1'


class SignalMailbox:
    def __init__(self, session_id, epoch=0):
        self.session_id=session_id;self.epoch=epoch;self.pending={}

    def put(self, identity, phase, host, event, names):
        self._check(identity)
        key=(identity.candidate_id,phase)
        if key in self.pending:raise ValueError('duplicate signal')
        if phase not in ('draft','refinement'):raise ValueError('unknown signal phase')
        self.pending[key]=(identity,host,event,tuple(names),time.perf_counter_ns())

    def _check(self, identity):
        if identity.session_id!=self.session_id or identity.history_epoch!=self.epoch:
            raise ValueError('stale or foreign history')

    def read(self, identity, phase, *, input_watermark, wait=False):
        self._check(identity)
        if identity.input_watermark>input_watermark:raise ValueError('future input dependency')
        saved,host,event,names,enqueued=self.pending[(identity.candidate_id,phase)]
        if saved!=identity:raise ValueError('candidate identity mismatch')
        if wait:event.synchronize()
        if not event.query():return None
        return dict(identity=asdict(identity),phase=phase,features=dict(zip(names,host.tolist())),
            observed_ready_host_ns=time.perf_counter_ns(),enqueued_host_ns=enqueued,
            readiness_scope='Host observation of completed event; upper bound on availability, not exact GPU completion time.',
            acceptance_probability=None,quality_estimate=None)

    def invalidate(self, new_epoch):
        if new_epoch<=self.epoch:raise ValueError('epoch must increase')
        self.epoch=new_epoch
        # Ownership must stay with the producer until outstanding GPU writes finish.
        # Invalidation forbids reads; it does NOT free or recycle pending buffers.

