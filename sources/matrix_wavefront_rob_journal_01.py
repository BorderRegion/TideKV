"""Phased rollback journals for the exact causal wavefront adapter.

This is a recovery mechanism, not a perceptual scorer or input predictor.
Each B group snapshots its parent's authoritative rows after the corresponding
A event and before its own ring update. Codec/RNG state has its original owner.
"""
from contextlib import contextmanager
import torch
from rob_multistep_journal import CompactKVJournal


class PhasedStreamJournal:
    @torch.no_grad()
    def __init__(self, stream, gen, manager):
        self.s, self.gen, self.manager = stream, gen, manager
        self.root = torch.cuda.current_stream()
        self.side = stream._side
        assert stream.index >= 32 and stream.vae_backend == 'taehv'
        assert len(stream.steps) == 2 and all(c['is_init'] for c in stream.xc)
        self.base = stream.vae.base
        self.decoder = self.base._streaming_decoder
        assert self.decoder is not None and not self.decoder.decoder_work_queue
        self.parts = []
        self.groups = []
        self.covered_layers = set()
        self.context = stream.context
        self.metadata = dict(index=stream.index, frame=stream.frame,
            encode_frames=self.base._streaming_encode_frames,
            encode_batch=self.base._streaming_encode_batch,
            decode_frames=self.decoder.n_frames_decoded, failed=stream.failed)
        self.rng = [(g, g.get_state().clone()) for g in
                    (stream.initial_rng, stream.racing_rng, stream.renoise_rng)]
        with torch.cuda.stream(self.side):
            self.encoder = [(k, v, v.clone()) for k, v in
                            self.base._streaming_encode_memory.items()]
        self.decoder_memory = list(self.decoder.decoder_memory)
        self.decoder_tensors = [(v, v.clone()) for v in self.decoder_memory
                               if isinstance(v, torch.Tensor)]
        self.deferred = manager is not None and manager.pending is not None
        if not self.deferred:
            self.capture(0, len(stream.kv), 'root_before_push')

    def capture(self, lo, hi, owner):
        assert not self.covered_layers.intersection(range(lo, hi))
        self.parts.append(CompactKVJournal(self.gen, self.s.kv[lo:hi]))
        self.covered_layers.update(range(lo, hi))
        self.groups.append(dict(lo=lo, hi=hi, owner=owner))

    def complete(self):
        assert self.covered_layers == set(range(len(self.s.kv)))

    @property
    def bytes(self):
        return (sum(x.bytes for x in self.parts)
                + sum(v.numel()*v.element_size() for _, _, v in self.encoder)
                + sum(v.numel()*v.element_size() for _, v in self.decoder_tensors))

    @torch.no_grad()
    def restore(self):
        self.complete()
        assert torch.cuda.current_stream() == self.root
        assert self.s.context is self.context, 'Dynamic prompt unsupported'
        self.root.wait_stream(self.side)
        if self.manager is not None:
            for work in self.manager.executor.streams.values():
                self.root.wait_stream(work)
            self.manager.pending = None
        # Snapshots may have been allocated on B and outlive that allocation
        # stream. Retain them until the restoration copy on root has finished.
        for part in self.parts:
            for target, saved in part.records:
                target.record_stream(self.root)
                saved.record_stream(self.root)
            part.restore()
        self.base._streaming_encode_memory.clear()
        for key, target, saved in self.encoder:
            target.record_stream(self.root); saved.record_stream(self.root)
            target.copy_(saved)
            self.base._streaming_encode_memory[key] = target
        for target, saved in self.decoder_tensors:
            target.record_stream(self.root); saved.record_stream(self.root)
            target.copy_(saved)
        self.decoder.decoder_memory[:] = self.decoder_memory
        m = self.metadata
        self.base._streaming_encode_frames = m['encode_frames']
        self.base._streaming_encode_batch = m['encode_batch']
        self.decoder.n_frames_decoded = m['decode_frames']
        self.s.index, self.s.frame, self.s.failed = m['index'], m['frame'], m['failed']
        for generator, state in self.rng:
            generator.set_state(state)
        self.side.wait_stream(self.root)


class PhasedJournalCapture:
    def __init__(self, stream, gen, manager):
        self.s, self.gen, self.manager = stream, gen, manager
        self.active = None
        self.original_group = None

    @contextmanager
    def install(self):
        if self.manager is not None:
            self.original_group = self.manager.executor.group
            self.manager.executor.group = self.group
        try:
            yield self
        finally:
            assert self.active is None
            if self.manager is not None:
                self.manager.executor.group = self.original_group

    def group(self, role, g, state):
        if role == 'B':
            assert self.active is not None and self.active.deferred
            lo, hi = self.manager.executor.ranges[g]
            # Dispatcher has already enqueued B.wait_event(A[g]). The row
            # clones go before group() plans and overwrites this layer range.
            self.active.capture(lo, hi, 'B_after_parent_group_event')
        return self.original_group(role, g, state)

    def begin(self):
        assert self.active is None
        self.active = PhasedStreamJournal(self.s, self.gen, self.manager)
        return self.active

    def end(self):
        assert self.active is not None
        self.active.complete()
        self.active = None


class CompletedHostCopy:
    """FastStream.push already synchronized this owned host RGB download."""
    def query(self):
        return True


def writer_fences(manager, chunk):
    """Unique per-candidate events on actual owners; no whole-A root barrier."""
    root = torch.cuda.current_stream()
    assert chunk.rgb is not None and chunk.rgb.device.type == 'cpu'
    output = CompletedHostCopy()
    owner = root if manager is None else manager.executor.streams['A']
    clean = torch.cuda.Event(); clean.record(owner)
    return output, clean
