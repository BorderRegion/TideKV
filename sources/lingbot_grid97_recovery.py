"""Read-set-aware rollback for a mature P4 candidate cancelled before decoder execution."""
import contextlib
from unittest.mock import patch

import torch

import lingbot_cancellable_control_01 as control
from lingbot_candidate_checkpoint_01 import FinalizableRowJournal, MutableTreeSnapshot
from lingbot_kv_restore_kernel_01 import optimized_restoration
from lingbot_retry_position_95 import RetainedRollRegistry


class GridCheckpoint:
    def __init__(self, owner, pipeline, cache, registry, index):
        self.owner, self.pipeline, self.cache, self.index = owner, pipeline, cache, index
        self.tc=cache.transformer_cache
        self.kvs=[b.self_attn for b in self.tc.network_cache.block_caches]
        assert index>=18 and cache.autoregressive_index==self.tc.autoregressive_index==index-1
        assert self.tc.network_cache_uncond is None and cache.event_profiler is None
        assert all(k._curr_chunk_idx is None and k._prev_chunk_idx==index-1 and k.size==k._k.shape[k.seq_dim] for k in self.kvs)
        self.refresh=(index-18)%4==0
        retry=owner.retry
        owner.retry=None
        self.abortable=retry is None
        if retry is not None:assert retry[0]==index
        borrow=retry is not None and owner.kind=='tide'
        if borrow:
            self.journals=retry[1]
        elif not self.refresh or (self.abortable and owner.kind=='row'):
            self.journals=[FinalizableRowJournal(registry,k,index) for k in self.kvs]
        else:
            self.journals=[]
        # Predecode rollback cannot observe decoder writes. Both controls
        # capture mutable encoder state and recompute camera modulation on retry.
        self.aux=MutableTreeSnapshot(cache.encoder_cache) if self.abortable else None
        self.rng=pipeline.diffusion_model.rng
        self.rng_state=self.rng.get_state().clone() if self.abortable else None
        self.final=cache.final_state
        self.rope=self.tc.rope_freqs
        kv_bytes=sum(j.saved_bytes for j in self.journals)
        self.saved_bytes=kv_bytes+(self.aux.bytes+self.rng_state.numel()*self.rng_state.element_size() if self.abortable else 0)
        owner.snapshots.append(dict(index=index,retry=not self.abortable,refresh=self.refresh,
            owned_KV_bytes=kv_bytes,new_KV_copy_bytes=0 if borrow else kv_bytes,total_private_bytes=self.saved_bytes))

    def abort(self):
        assert self.abortable and self.owner.retry is None
        assert self.cache.autoregressive_index==self.tc.autoregressive_index==self.index
        assert all(k._curr_chunk_idx==self.index for k in self.kvs)
        for j in self.journals:j.validate()
        if self.owner.kind=='row':
            for j in self.journals:j.abort()
            borrowed=[]
        else:
            if self.owner.poison:
                for k in self.kvs:
                    start,end=k._current_write_bounds()
                    for tensor in (k._k,k._v):tensor[k._seq_slice(start,end)].fill_(float('nan'))
            self.tc.finalize(self.index)
            for k in self.kvs:self.owner.roll.retain(k,self.index)
            # On a retain block acceptance must restore the old clean history.
            # Keep the original evicted-row journal across retry for that later read.
            borrowed=self.journals
        self.aux.restore()
        self.cache.autoregressive_index=self.tc.autoregressive_index=self.index-1
        self.cache.final_state=self.final
        self.tc.rope_freqs=self.rope
        self.tc.camera_cache_chunk_idx=-1
        self.rng.set_state(self.rng_state)
        self.owner.retry=(self.index,borrowed)
        self.release()

    def release(self):
        if self.aux is not None:self.aux.release()
        self.aux=self.final=self.rope=self.rng_state=None

    def commit(self):
        assert self.refresh
        assert all(k._curr_chunk_idx is None and k._prev_chunk_idx==self.index for k in self.kvs)
        for j in self.journals:j.finish_clean_commit()
        self.release()

    def commit_retained_history(self):
        assert not self.refresh and len(self.journals)==len(self.kvs)
        for j in self.journals:j.validate()
        for j in self.journals:j.retain_clean_history()
        self.release()


class GridRecovery:
    def __init__(self, kind, hook, *, poison=False):
        assert kind in ['row','tide']
        self.kind,self.poison=kind,poison
        self.control=control.CancellableControl('one_retain_p4',snapshots=True,hook=hook)
        self.roll=RetainedRollRegistry()
        self.retry=None
        self.snapshots=[]

    @contextlib.contextmanager
    def install(self, pipeline):
        def checkpoint(*args):
            return GridCheckpoint(self,*args)
        with optimized_restoration(),patch.object(control,'RetainableCheckpoint',checkpoint),self.control.install(pipeline),self.roll:
            yield self
            assert self.retry is None
