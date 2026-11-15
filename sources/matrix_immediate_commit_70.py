"""Single-input immediate publication with bounded retirement of KV writers.

No action prediction, perceptual acceptance or delayed two-output commit.
Forced rejection is an offline qualification hook, before external publication.
"""
from contextlib import ExitStack
import time
from types import SimpleNamespace
import torch
from matrix_wavefront_stream_01 import WavefrontStreamDispatcher
from matrix_wavefront_rob_journal_01 import PhasedJournalCapture, writer_fences
from matrix_borrowed_tail_journal_58 import borrowed_tail_journals
from rob_pool_publish_v3 import ROBPool


class MatrixImmediateCommit70:
    def __init__(self, stream, gen, arm, *, reject_once=()):
        assert arm in ('ordinary', 'wavefront', 'private', 'borrowed')
        assert not reject_once or arm in ('private', 'borrowed')
        self.s, self.gen, self.arm = stream, gen, arm
        self.original_push = stream.push
        self.stack = ExitStack()
        self.manager = self.capture = self.pool = None
        self.rows, self.rejections = [], []
        self.reject_once = set(reject_once)
        self.rejected = set()
        self.peak_journal_bytes = self.peak_live_slots = 0
        self.closed = False

    def initialize(self):
        assert self.s.index == 32 and self.manager is None
        mode = 'whole_stack_parallel_prepare' if self.arm == 'ordinary' else 'wavefront'
        self.manager = WavefrontStreamDispatcher(self.gen, self.s, mode, 10)
        self.stack.enter_context(self.manager.install(self.s))
        if self.arm in ('private', 'borrowed'):
            if self.arm == 'borrowed':
                self.stack.enter_context(borrowed_tail_journals())
            self.capture = PhasedJournalCapture(self.s, self.gen, self.manager)
            self.stack.enter_context(self.capture.install())
            self.pool = ROBPool([{}, {}], next_position=32, history='31')

    def reap(self, *, drain=False):
        if self.pool is None:
            return
        # Payloads survive every writer and reader, not just RGB publication.
        if drain:
            for entry in self.pool.entries:
                if entry.state == 'retiring':
                    for event in entry.events:
                        if not event.query():
                            event.synchronize()
        self.pool.reap()
        for entry in self.pool.entries:
            if entry.state == 'free':
                entry.payload.clear()

    @torch.no_grad()
    def push(self, pixels, *, frame_start, initial_noise=None, on_rgb=None):
        assert not self.closed and callable(on_rgb), 'Requires original early RGB callback'
        if self.s.index < 32:
            return self.original_push(pixels, frame_start=frame_start,
                initial_noise=initial_noise, on_rgb=on_rgb)
        if self.manager is None:
            self.initialize()
        index = self.s.index
        while True:
            started = time.perf_counter_ns()
            reject = index in self.reject_once and index not in self.rejected
            ticket = lease = journal = None
            slot_wait_ns = 0
            if self.pool is not None:
                self.reap()
                if not any(e.state == 'free' for e in self.pool.entries):
                    wait_started = time.perf_counter_ns()
                    self.reap(drain=True)
                    slot_wait_ns = time.perf_counter_ns() - wait_started
                ticket, payload = self.pool.admit(index, parent=str(index - 1))
                journal = self.capture.begin()
                payload['journal'] = journal
            callbacks = []

            def ready(rgb):
                nonlocal lease
                assert self.s.index == index and not callbacks
                callback_ns = time.perf_counter_ns()
                clean_ready = None
                if self.pool is not None:
                    self.capture.end()
                    publication, clean = writer_fences(self.manager, SimpleNamespace(rgb=rgb))
                    self.pool.seal(ticket, [publication, clean], publication_events=[publication])
                    lease, _, _ = self.pool.lease(ticket)
                    clean_ready = clean.query()
                    live = [e for e in self.pool.entries if e.state != 'free']
                    self.peak_live_slots = max(self.peak_live_slots, len(live))
                    self.peak_journal_bytes = max(self.peak_journal_bytes,
                        sum(e.payload['journal'].bytes for e in live))
                    if not reject:
                        assert self.pool.commit(ticket, accept=lambda _: True, new_history=str(index))
                # The sole publication is in the original push's RGB callback;
                # it never waits for a successor input or a pending clean pass.
                if not reject:
                    on_rgb(rgb)
                    if self.pool is not None:
                        self.pool.release(ticket, lease, publication)
                callbacks.append(dict(callback_ns=callback_ns,
                    external_callback_end_ns=time.perf_counter_ns(),
                    clean_ready_at_publication=clean_ready))

            chunk = self.original_push(pixels, frame_start=frame_start,
                initial_noise=initial_noise, on_rgb=ready)
            returned = time.perf_counter_ns()
            assert len(callbacks) == 1 and self.s.index == index + 1
            row = dict(index=index, started_ns=started, returned_ns=returned,
                slot_wait_ns=slot_wait_ns, rejected=reject, **callbacks[0])
            self.rows.append(row)
            if not reject:
                assert self.pool is None or self.pool.next_position == index + 1
                self.reap()
                return chunk
            # Retry only this actual input. It has not reached the publisher.
            journal.restore()
            restored = torch.cuda.Event(); restored.record()
            self.pool.cancel(ticket)
            self.pool.release(ticket, lease, restored)
            self.pool.advance_epoch()
            self.rejected.add(index)
            self.rejections.append(dict(index=index, epoch=self.pool.epoch,
                restored_ns=time.perf_counter_ns(), no_external_publication=True))
            assert self.s.index == index and self.s.frame == frame_start
            self.reap(drain=True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.manager is not None:
            self.manager.finish()
        self.reap(drain=True)
        assert self.pool is None or all(e.state == 'free' and not e.payload for e in self.pool.entries)
        self.stack.close()
        if self.manager is not None:
            self.manager.clear()

