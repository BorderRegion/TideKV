"""One unpublished candidate after a merged accepted-parent clean pass.

Parent clean is committed progress, not part of the rejected child's state.
Ordinary undo journals are therefore captured per layer after parent clean
and before child rolling. Tide retains the already rolled clean history.
Both restore encoder/decoder, TF history and RNG at child admission.

This supports mature single-candidate, same-position retry after a complete
generate. It does not support mid-layer cancellation or arbitrary rollback.
"""
import torch
from lingbot_candidate_checkpoint_01 import MutableTreeSnapshot
from lingbot_chunk_retry_95 import FreshRetryCheckpoint, MatureRowJournal
from lingbot_clean_first_split_95 import CleanFirstSplit
from prepared_lingbot_image_01 import PreparedImageEncoder


class LayerBoundaryPair(CleanFirstSplit):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.on_parent_ready = None

    def __call__(self,parent_x,child_x,parent_timestep,child_timestep,
                 cache,parent_rope,child_rope,child_plucker,parent_index):
        p,pe,ph,c,ce,ch,camera=self.prepare(parent_x,child_x,parent_timestep,
                                          child_timestep,child_plucker)
        for i,(before,after) in enumerate(zip(self.before,self.after)):
            bc=cache[i]
            assert bc.self_attn._curr_chunk_idx==parent_index
            carry=before(p,c,pe,ce,bc,parent_rope,child_rope)
            bc.after_update(parent_index)
            if self.on_parent_ready is not None:
                self.on_parent_ready(i,bc)
            bc.before_update(parent_index+1)
            p,c=after(p,c,pe,ce,bc,camera,*carry)
        return self.head(p,ph,c,ch)


class MergedRetryCheckpoint(FreshRetryCheckpoint):
    @torch.no_grad()
    def __init__(self,merged,method,index,*,kind,row_registry,roll_registry):
        assert kind in {'row','tide'}
        self.merged,self.kind=merged,kind
        self.pipeline,self.cache,self.method,self.index=merged.pipe,merged.cache,method,index
        self.tc=self.cache.transformer_cache
        assert self.cache.autoregressive_index==self.tc.autoregressive_index==index-1
        assert self.cache.event_profiler is None and self.tc.network_cache_uncond is None
        assert isinstance(self.pipeline.encoder.i2v_encoder,PreparedImageEncoder)
        assert method.active is None and not method.audit_teacher
        self.kvs=[b.self_attn for b in self.tc.network_cache.block_caches]
        assert all(k.size==k._k.shape[k.seq_dim] for k in self.kvs)
        assert index>0 and all(index*k.chunk_size>=k.sink_size for k in self.kvs)
        pending=merged.pending is not None
        if pending:
            assert merged.pending.autoregressive_index==index-1
            assert all(k._curr_chunk_idx==index-1 for k in self.kvs)
        else:
            assert all(k._curr_chunk_idx is None and k._prev_chunk_idx==index-1 for k in self.kvs)
        self.stream=(torch.cuda.current_stream(self.kvs[0]._k.device).cuda_stream
                     if self.kvs[0]._k.is_cuda else None)
        self.rng=self.pipeline.diffusion_model.rng
        self.rng_state=self.rng.get_state().clone()
        self.aux=MutableTreeSnapshot([self.cache.encoder_cache,self.cache.decoder_cache])
        self.previous_final=self.cache.final_state
        self.previous_rope=self.tc.rope_freqs
        self.noise_bank=self.tc.reference_noise_bank
        self.history=list(method.history)
        self.reference,self.last_clean,self.last_cache=method.reference,method.last_clean,method.last_cache
        self.row_count=len(method.rows)
        self.private_KV_copy_bytes=0
        self.auxiliary_snapshot_bytes=self.aux.bytes
        self.rng_snapshot_bytes=self.rng_state.numel()*self.rng_state.element_size()
        self.status='pending'
        self.row_registry,self.roll_registry=row_registry,roll_registry
        self.journals=[]
        self.boundaries=[]
        self.recovery_KV_copy_bytes=0
        if not pending:
            for i,b in enumerate(self.tc.network_cache.block_caches):
                self.parent_ready(i,b)

    def parent_ready(self,layer,block):
        assert self.status=='pending' and layer==len(self.boundaries)
        k=block.self_attn
        assert k is self.kvs[layer] and k._curr_chunk_idx is None and k._prev_chunk_idx==self.index-1
        if self.kind=='row':
            j=MatureRowJournal(self.row_registry,k,self.index)
            self.journals.append(j)
            self.private_KV_copy_bytes+=j.saved_bytes
        self.boundaries.append(layer)

    def validate(self):
        super().validate()
        assert self.merged.pending is None, 'The accepted parent clean must have completed'
        assert self.boundaries==list(range(len(self.kvs)))

    def abort(self,*,poison_dead_tail=False):
        self.validate()
        for j in self.journals:j.validate()
        super().abort(poison_dead_tail=poison_dead_tail)
        if self.kind=='row':
            for j in self.journals:
                if j.shift:
                    length=j.total-j.shift-j.cache.sink_size
                    self.recovery_KV_copy_bytes+=2*length*j.saved_bytes//j.cache.chunk_size
                self.recovery_KV_copy_bytes+=j.saved_bytes
                j.abort_finalized()
        else:
            for k in self.kvs:self.roll_registry.retain(k,self.index)
        del self.cache._tidekv_retry_position

    def commit(self):
        # Visible publication resolves child rollback before its own later
        # clean pass. No published chunk can be revoked by this checkpoint.
        self.validate()
        assert all(k._curr_chunk_idx==self.index for k in self.kvs)
        assert all(id(k) not in self.roll_registry.pending for k in self.kvs)
        for j in self.journals:j.validate()
        for j in self.journals:j.resolve('published_before_clean')
        self.release('published_before_clean')
