"""Opt-in row journals for serial aligned BlockKVCache transactions.

This restores self-attention KV storage and its local bookkeeping only.
It is not a whole-model rollback or a concurrent ROB implementation.
"""
import weakref
import torch
from flashdreams.core.attention.kvcache import BlockKVCache


class JournalRegistry:
    def __init__(self):
        self.entries={}
        self.enabled=False

    def entry(self,cache):
        key=id(cache)
        if key not in self.entries:
            self.entries[key]=dict(owner=weakref.ref(cache,lambda _,k=key:self.entries.pop(k,None)),
                serial=0,token=None)
        entry=self.entries[key]
        assert entry['owner']() is cache
        return entry

    def __enter__(self):
        assert not self.enabled
        self.original_begin=BlockKVCache.before_update
        self.original_reset=BlockKVCache.reset
        assert not getattr(self.original_begin,'_row_journal_hook',False),'Nested registries are unsupported'
        registry=self
        def before_update(cache,index):
            result=registry.original_begin(cache,index)
            registry.entry(cache)['serial']+=1
            return result
        def reset(cache):
            entry=registry.entry(cache)
            entry['serial']+=1;entry['token']=None
            return registry.original_reset(cache)
        before_update._row_journal_hook=True
        BlockKVCache.before_update=before_update
        BlockKVCache.reset=reset
        self.enabled=True
        return self

    def __exit__(self,typ,value,tb):
        BlockKVCache.before_update=self.original_begin
        BlockKVCache.reset=self.original_reset
        pending=any(e['token'] is not None for e in self.entries.values())
        self.enabled=False
        for entry in self.entries.values():entry['token']=None
        self.entries.clear()
        if typ is None:assert not pending,'Unresolved KV transaction at registry exit'

    def capture(self,cache,index):
        assert self.enabled
        return KVRowJournal(self,cache,index)


class KVRowJournal:
    def __init__(self,registry,cache,index):
        assert cache._curr_chunk_idx is None
        assert index==cache._prev_chunk_idx+1
        # The first implementation covers the len1 Lingbot screen. Partial
        # sink/chunk overlaps need their own tests before extending scope.
        assert cache.sink_size%cache.chunk_size==0
        assert cache.window_size%cache.chunk_size==0 and cache.window_size>=cache.chunk_size
        assert cache._n_cached%cache.chunk_size==0
        entry=registry.entry(cache)
        assert entry['token'] is None,'An earlier transaction is unresolved'
        self.registry=registry;self.cache=cache;self.index=index
        self.old_n=cache._n_cached;self.old_prev=cache._prev_chunk_idx
        self.addresses=(cache._k.data_ptr(),cache._v.data_ptr())
        self.stream=torch.cuda.current_stream(cache._k.device).cuda_stream if cache._k.is_cuda else None
        self.total=cache._k.shape[cache.seq_dim]
        self.shift=max(0,self.old_n+cache.chunk_size-self.total)
        if index*cache.chunk_size<cache.sink_size:self.shift=0
        assert self.shift in (0,cache.chunk_size)
        if self.shift:
            assert self.old_n==self.total
            begin=cache.sink_size
        else:
            begin=min(self.old_n,self.total-cache.chunk_size)
        self.saved_range=(begin,begin+cache.chunk_size)
        selection=cache._seq_slice(*self.saved_range)
        self.saved=[tensor[selection].clone() for tensor in [cache._k,cache._v]]
        self.saved_bytes=sum(t.numel()*t.element_size() for t in self.saved)
        self.expected_serial=entry['serial']+1
        self.token=object();entry['token']=self.token
        self.status='pending'
        self.storage_restored=False

    def validate(self,*,finished=False):
        assert self.status=='pending','Transaction already resolved'
        assert self.registry.enabled,'Registry closed'
        entry=self.registry.entry(self.cache)
        assert entry['token'] is self.token and entry['serial']==self.expected_serial,'Stale journal generation'
        assert self.addresses==(self.cache._k.data_ptr(),self.cache._v.data_ptr()),'KV storage was replaced'
        if self.stream is not None:
            assert torch.cuda.current_stream(self.cache._k.device).cuda_stream==self.stream,'Cross-stream restore is unsupported'
        if finished:
            assert self.cache._curr_chunk_idx is None and self.cache._prev_chunk_idx==self.index
        else:
            assert self.cache._curr_chunk_idx==self.index and self.cache._prev_chunk_idx==self.old_prev

    def restore_storage(self):
        self.validate()
        assert not self.storage_restored,'Storage already restored'
        cache=self.cache
        for tensor,saved in zip([cache._k,cache._v],self.saved,strict=True):
            if self.shift:
                src=cache._seq_slice(cache.sink_size,self.total-self.shift)
                dst=cache._seq_slice(cache.sink_size+self.shift,self.total)
                tensor[dst].copy_(tensor[src].clone())
            tensor[cache._seq_slice(*self.saved_range)].copy_(saved)
        self.storage_restored=True

    def resolve(self,status):
        entry=self.registry.entry(self.cache)
        assert entry['token'] is self.token
        entry['token']=None;self.saved.clear();self.status=status

    def finish_clean_commit(self):
        self.validate(finished=True)
        self.resolve('clean_committed')

    def abort(self):
        """Undo storage and local metadata; no logical-time advancement."""
        self.restore_storage()
        self.cache._n_cached=self.old_n
        self.cache._prev_chunk_idx=self.old_prev
        self.cache._curr_chunk_idx=None
        self.resolve('aborted')

    def retain_clean_history(self):
        """Keep prior physical keys/positions, advance only this cache's time."""
        assert self.old_n>0 and self.old_n>=self.cache.sink_size,'Bootstrap clean history first'
        self.restore_storage()
        # Preserve the native index transition, then restore the committed
        # count: no noisy candidate row becomes newly valid history.
        self.cache.after_update(self.index)
        self.cache._n_cached=self.old_n
        self.resolve('retained_prior_history')

    def discard_invalidated(self):
        """Release a snapshot invalidated by reset, without touching storage."""
        assert self.status=='pending'
        entry=self.registry.entry(self.cache) if self.registry.enabled else None
        assert entry is None or entry['token'] is not self.token or entry['serial']>self.expected_serial
        if entry is not None and entry['token'] is self.token:entry['token']=None
        self.saved.clear();self.status='discarded_invalidated'


def bit_equal(a,b):
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
