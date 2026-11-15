"""Borrow the ring's existing tail copy for bounded two-entry rollback.

Only full 21-block Matrix rings and the existing youngest-first recovery
contract are supported. The canonical history slot remains an owned model
allocation; borrowing it does not create private snapshot storage.
"""

from contextlib import contextmanager

import torch
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS


class BorrowedTailKVJournal:
    def __init__(self, gen, caches):
        self.records = []
        self.metadata = []
        self.windows = []
        self.borrowed = []
        self.restored = False
        for cache in caches:
            capacity = cache['k'].shape[1]
            block = FRAME_TOKENS
            assert capacity == 21 * block and cache['local_end_index'] == capacity
            assert cache['v'].shape == cache['k'].shape
            slot = cache['ring_slot'] or 0
            assert 0 <= slot < 19
            target = block + slot * block
            assert target < capacity - block
            for name, starts in (('k', {0, target}), ('v', {target})):
                for start in sorted(starts):
                    tensor = cache[name][:, start:start + block]
                    self.records.append((tensor, tensor.clone()))
                tail = cache[name][:, capacity - block:capacity]
                moved_tail = cache[name][:, target:target + block]
                self.borrowed.append((cache, cache['global_end_index'], tail, moved_tail))
            self.metadata.append((cache, {k: v for k, v in cache.items()
                                          if not isinstance(v, torch.Tensor)}))
            window = gen._windows[id(cache['k'])]
            assert window.vperm is not None
            self.windows.append(window)
        self.bytes = sum(v.numel() * v.element_size() for _, v in self.records)
        self.borrowed_bytes = sum(v.numel() * v.element_size() for _, _, _, v in self.borrowed)

    def restore(self):
        assert not self.restored, 'Journal restoration is one-shot'
        # The enclosing PhasedStreamJournal first waits for all owner streams.
        # Copy the borrowed value BEFORE restoring the old ring destination.
        for cache, before, tail, moved_tail in self.borrowed:
            advanced = cache['global_end_index'] - before
            assert advanced in (FRAME_TOKENS, 2 * FRAME_TOKENS), 'Two-entry lifetime exceeded'
            if tail.device.type == 'cuda':
                owner = torch.cuda.current_stream()
                tail.record_stream(owner)
                moved_tail.record_stream(owner)
            tail.copy_(moved_tail)
        for target, saved in self.records:
            target.copy_(saved)
        for cache, metadata in self.metadata:
            cache.update(metadata)
        for window in self.windows:
            window.valid = False
        self.restored = True


@contextmanager
def borrowed_tail_journals():
    """Install only around the isolated probe's phased-journal execution."""
    import matrix_wavefront_rob_journal_01 as phased
    original = phased.CompactKVJournal
    phased.CompactKVJournal = BorrowedTailKVJournal
    try:
        yield
    finally:
        phased.CompactKVJournal = original
