"""Retain already-rolled history while presenting native new-chunk bookkeeping.

Native KV writers have different compiled branches for curr==prev and
curr==prev+1. In a full cache both address the same tail. Skip the duplicate
roll outside the compiled network and keep its normal metadata relation.
No kernel, precision, threshold or cache layout is changed.
"""
import weakref
from flashdreams.core.attention import BlockKVCache
from lingbot_fresh_retry_95 import FreshRetryCheckpoint


_active=None


class RetainedRollRegistry:
    def __init__(self):
        self.pending={}

    def __enter__(self):
        global _active
        assert _active is None
        self.original=BlockKVCache.before_update
        registry=self
        def begin(cache,index):
            entry=registry.pending.get(id(cache))
            if entry is None:return registry.original(cache,index)
            owner,expected=entry
            assert owner() is cache and index==expected
            assert cache._curr_chunk_idx is None and cache._prev_chunk_idx==index-1
            assert cache._n_cached==cache._k.shape[cache.seq_dim]
            assert index*cache.chunk_size>=cache.sink_size
            cache._curr_chunk_idx=index
            del registry.pending[id(cache)]
        BlockKVCache.before_update=begin
        _active=self
        return self

    def retain(self,cache,index):
        assert id(cache) not in self.pending
        assert cache._curr_chunk_idx is None and cache._prev_chunk_idx==index
        assert cache._n_cached==cache._k.shape[cache.seq_dim]
        cache._prev_chunk_idx=index-1
        self.pending[id(cache)]=(weakref.ref(cache),index)

    def __exit__(self,typ,value,tb):
        global _active
        BlockKVCache.before_update=self.original
        _active=None
        unresolved=len(self.pending)
        self.pending.clear()
        if typ is None:assert unresolved==0,'Retained history requires same-position retry'


class NativePositionRetryCheckpoint(FreshRetryCheckpoint):
    def __init__(self,*args,**kwargs):
        assert _active is not None
        self.roll_registry=_active
        super().__init__(*args,**kwargs)

    def abort(self,*,poison_dead_tail=False):
        assert _active is self.roll_registry
        super().abort(poison_dead_tail=poison_dead_tail)
        for k in self.kvs:self.roll_registry.retain(k,self.index)
        del self.cache._tidekv_retry_position

    def commit(self):
        assert all(id(k) not in self.roll_registry.pending for k in self.kvs)
        super().commit()
