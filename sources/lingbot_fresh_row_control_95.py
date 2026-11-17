"""Conventional protected TF control using an evicted-row undo journal.

This is an internal implementation control, not an external author's system.
It shares the exact auxiliary-state and TF-history handling with FreshRetry.
Only the treatment of physical self-KV history differs. A control granted the
same retry read-set can elide these rows too and becomes FreshRetry itself.
"""
from lingbot_fresh_retry_95 import FreshRetryCheckpoint
from lingbot_candidate_checkpoint_01 import FinalizableRowJournal


class FreshRowCheckpoint(FreshRetryCheckpoint):
    def __init__(self,pipeline,cache,method,index,registry):
        assert getattr(cache,'_tidekv_retry_position',None) is None
        super().__init__(pipeline,cache,method,index)
        self.journals=[FinalizableRowJournal(registry,k,index) for k in self.kvs]
        self.private_KV_copy_bytes=sum(j.saved_bytes for j in self.journals)
        self.recovery_KV_copy_bytes=0

    def abort(self,*,poison_dead_tail=False):
        self.validate()
        for j in self.journals:j.validate()
        # Restore all shared auxiliary state exactly as in the elided arm.
        # The inherited metadata-only finalize leaves each journal in its
        # supported finalized-before-next-update state for inverse rolling.
        super().abort(poison_dead_tail=poison_dead_tail)
        for j in self.journals:
            if j.shift:
                # Count copy payload, including clone and copy_ separately.
                length=j.total-j.shift-j.cache.sink_size
                self.recovery_KV_copy_bytes+=2*length//j.cache.chunk_size*j.saved_bytes
            self.recovery_KV_copy_bytes+=j.saved_bytes
            j.abort_finalized()
        del self.cache._tidekv_retry_position

    def commit(self):
        self.validate()
        for j in self.journals:j.validate(finished=True)
        for j in self.journals:j.finish_clean_commit()
        super().commit()
