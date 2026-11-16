"""One uncommitted input, two retirement slots: do not snapshot dead KV.

Both protected arms release rollback payload immediately after successful
commit. Retirement still waits for all canonical writers and output readers.
"""
from matrix_immediate_commit_70 import MatrixImmediateCommit70
from matrix_replay_live_journal_76 import ReplayController, replay_live_journals


class MatrixLiveImmediate77(MatrixImmediateCommit70):
    def __init__(self,stream,gen,arm,*,reject_once=()):
        assert arm in ('ordinary','wavefront','borrowed_eager','live_eager')
        self.variant=arm
        self.controller=ReplayController(False,bool(reject_once))
        self.snapshot_payloads=[]
        super().__init__(stream,gen,'borrowed' if arm.endswith('_eager') else arm,reject_once=reject_once)

    def initialize(self):
        super().initialize()
        if self.pool is None:return
        if self.variant=='live_eager':
            self.stack.enter_context(replay_live_journals(self.controller))
        begin=self.capture.begin
        def begin_checked():
            # The new ticket is writing; every predecessor has already
            # committed. Two retiring slots are not two speculative inputs.
            assert sum(e.state=='writing' for e in self.pool.entries)==1
            assert not any(e.state=='submitted' for e in self.pool.entries)
            return begin()
        self.capture.begin=begin_checked
        commit=self.pool.commit
        def commit_and_release(ticket,**kwargs):
            accepted=commit(ticket,**kwargs)
            if accepted:
                journal=self.pool.entry(ticket).payload['journal']
                journal.complete()
                self.snapshot_payloads.append(dict(index=self.s.index,bytes=journal.bytes,
                    KV_bytes=sum(p.bytes for p in journal.parts)))
                # All snapshot writes precede the finished current denoise /
                # decode. Pending clean writers use canonical model storage,
                # never these private rollback copies. No rollback after commit.
                journal.parts.clear();journal.encoder.clear();journal.decoder_tensors.clear()
                assert journal.bytes==0
            return accepted
        self.pool.commit=commit_and_release
