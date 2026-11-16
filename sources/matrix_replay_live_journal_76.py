"""Save only history that can be read before its next write after bounded retry.

Contract: two adjacent candidates, youngest-first rollback, then replay the
oldest candidate before any model/cache consumer. This is logical retry
equivalence, not byte-exact physical checkpoint materialization at rollback.
The younger candidate's eviction is live for its parent's replay and MUST be
saved. Once its parent commits that backup dies and can be released. Rotated
sink keys are deterministically overwritten on replay; absolute sinks never
change. The prior tail is borrowed from its existing ring destination.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS


@dataclass
class ReplayController:
    has_uncommitted_parent: bool = False
    poison_dead_rows: bool = False


_controller = None


class ReplayLiveKVJournal:
    def __init__(self,gen,caches):
        assert _controller is not None
        self.records=[];self.metadata=[];self.windows=[];self.borrowed=[]
        self.targets=[];self.restored=False
        self.poison_dead_rows=_controller.poison_dead_rows
        self.parent_protected=_controller.has_uncommitted_parent
        block=FRAME_TOKENS
        for cache in caches:
            capacity=cache['k'].shape[1]
            assert capacity==21*block and cache['local_end_index']==capacity
            assert cache['k'].shape==cache['v'].shape
            slot=cache['ring_slot'] or 0;assert 0<=slot<19
            target=block+slot*block
            for name in ('k','v'):
                old=cache[name][:,target:target+block]
                self.targets.append(old)
                if self.parent_protected:self.records.append((old,old.clone()))
                self.borrowed.append((cache,cache['global_end_index'],
                    cache[name][:,capacity-block:capacity],old))
            self.metadata.append((cache,{k:v for k,v in cache.items() if not isinstance(v,torch.Tensor)}))
            window=gen._windows[id(cache['k'])];assert window.vperm is not None
            self.windows.append(window)

    @property
    def bytes(self):return sum(x.numel()*x.element_size() for _,x in self.records)

    @property
    def borrowed_bytes(self):return sum(x.numel()*x.element_size() for _,_,_,x in self.borrowed)

    def parent_committed(self):
        assert not self.restored
        self.records.clear();self.parent_protected=False

    def restore(self):
        assert not self.restored
        for cache,before,tail,moved in self.borrowed:
            assert cache['global_end_index']-before in (FRAME_TOKENS,2*FRAME_TOKENS)
            tail.record_stream(torch.cuda.current_stream());moved.record_stream(torch.cuda.current_stream())
            tail.copy_(moved)
        for target,saved in self.records:target.copy_(saved)
        if self.poison_dead_rows and not self.parent_protected:
            # These rows must be overwritten by the retry's eviction before
            # even a derived-cache rebuild reads them. A NaN makes leaks loud.
            for target in self.targets:target.fill_(float('nan'))
        for cache,meta in self.metadata:cache.update(meta)
        for window in self.windows:window.valid=False
        self.restored=True


def release_promoted_head(queue):
    if queue:
        for part in queue[0]['journal'].parts:part.parent_committed()


@contextmanager
def replay_live_journals(controller):
    global _controller
    import matrix_wavefront_rob_journal_01 as phased
    assert _controller is None
    original=phased.CompactKVJournal
    _controller=controller;phased.CompactKVJournal=ReplayLiveKVJournal
    try:yield
    finally:phased.CompactKVJournal=original;_controller=None
