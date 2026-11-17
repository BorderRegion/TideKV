"""One unpublished P1 candidate: restore live auxiliary state, retain rolled KV.

Qualified separately from ring-V storage. This controller neither changes TF
thresholds nor defers clean maintenance. A rejected, fully generated candidate
must retry the same position from a dense first step before anything is
published. It is not an arbitrary checkpoint or multi-candidate ROB.
"""
import torch
from lingbot_candidate_checkpoint_01 import MutableTreeSnapshot
from prepared_lingbot_image_01 import PreparedImageEncoder
from lingbot_candidate_checkpoint_01 import FinalizableRowJournal
import lingbot_retry_position_95 as positions

RetainedRollRegistry = positions.RetainedRollRegistry


class MatureRowJournal(FinalizableRowJournal):
    """Evicted-row undo for a full cache, including unaligned sink boundaries.

    Only the already-full case is supported. There is no initial-fill or
    partial-roll claim. Save exactly one chunk at the rolling-window head.
    """
    def __init__(self, registry, cache, index):
        assert cache._curr_chunk_idx is None and index == cache._prev_chunk_idx + 1
        self.total = cache._k.shape[cache.seq_dim]
        assert cache._n_cached == self.total
        assert index * cache.chunk_size >= cache.sink_size
        assert cache.window_size >= cache.chunk_size
        entry = registry.entry(cache)
        assert entry['token'] is None
        self.registry, self.cache, self.index = registry, cache, index
        self.old_n, self.old_prev = cache._n_cached, cache._prev_chunk_idx
        self.addresses = (cache._k.data_ptr(), cache._v.data_ptr())
        self.stream = torch.cuda.current_stream(cache._k.device).cuda_stream if cache._k.is_cuda else None
        self.shift = cache.chunk_size
        self.saved_range = (cache.sink_size, cache.sink_size + self.shift)
        selection = cache._seq_slice(*self.saved_range)
        self.saved = [tensor[selection].clone() for tensor in [cache._k, cache._v]]
        self.saved_bytes = sum(t.numel()*t.element_size() for t in self.saved)
        self.expected_serial = entry['serial'] + 1
        self.token = object()
        entry['token'] = self.token
        self.status = 'pending'
        self.storage_restored = False


class FreshRetryCheckpoint:
    @torch.no_grad()
    def __init__(self, pipeline, cache, method, index):
        self.pipeline, self.cache, self.method, self.index = pipeline, cache, method, index
        self.tc = cache.transformer_cache
        assert index > 0, 'A committed parent is required; full-cache guards below define maturity'
        assert cache.autoregressive_index == self.tc.autoregressive_index == index-1
        assert cache.event_profiler is None and self.tc.network_cache_uncond is None
        assert isinstance(pipeline.encoder.i2v_encoder, PreparedImageEncoder)
        assert self.tc.reference_noise_bank is not None
        assert method.active is None and not method.audit_teacher
        self.kvs = [b.self_attn for b in self.tc.network_cache.block_caches]
        retrying = getattr(cache, '_tidekv_retry_position', None) == index
        expected_prev = index if retrying else index-1
        assert all(k._curr_chunk_idx is None and k._prev_chunk_idx == expected_prev
                   and k.size == k._k.shape[k.seq_dim] for k in self.kvs)
        self.stream = (torch.cuda.current_stream(self.kvs[0]._k.device).cuda_stream
                       if self.kvs[0]._k.is_cuda else None)
        self.rng = pipeline.diffusion_model.rng
        assert self.rng is not None
        self.rng_state = self.rng.get_state().clone()
        # Encoder counters/camera anchor and causal decoder state are live.
        # Preserve their original objects and backing addresses on restoration.
        self.aux = MutableTreeSnapshot([cache.encoder_cache, cache.decoder_cache])
        self.previous_final = cache.final_state
        self.previous_rope = self.tc.rope_freqs
        self.noise_bank = self.tc.reference_noise_bank
        self.history = list(method.history)
        self.reference, self.last_clean, self.last_cache = (
            method.reference, method.last_clean, method.last_cache)
        self.row_count = len(method.rows)
        self.private_KV_copy_bytes = 0
        self.auxiliary_snapshot_bytes = self.aux.bytes
        self.rng_snapshot_bytes = self.rng_state.numel()*self.rng_state.element_size()
        self.status = 'pending'

    def validate(self):
        assert self.status == 'pending'
        assert self.cache.transformer_cache is self.tc
        assert self.pipeline.diffusion_model.rng is self.rng
        assert self.tc.reference_noise_bank is self.noise_bank
        assert self.cache.autoregressive_index == self.tc.autoregressive_index == self.index
        assert self.method.active is None
        if self.stream is not None:
            assert torch.cuda.current_stream(self.kvs[0]._k.device).cuda_stream == self.stream
        self.aux.validate()

    @torch.no_grad()
    def abort(self, *, poison_dead_tail=False):
        self.validate()
        assert all(k._curr_chunk_idx == self.index for k in self.kvs), (
            'Abort requires completed generate, before clean finalize/publication')
        if poison_dead_tail:
            for k in self.kvs:
                start, end = k._current_write_bounds()
                k._k[k._seq_slice(start,end)].fill_(float('nan'))
                k._v[k._seq_slice(start,end)].fill_(float('nan'))
        # Metadata only: prevent the retry from rolling already retained
        # committed history for a second time. No clean model forward here.
        self.tc.finalize(self.index)
        self.aux.restore()
        self.cache.autoregressive_index = self.tc.autoregressive_index = self.index-1
        self.cache.final_state = self.previous_final
        self.tc.rope_freqs = self.previous_rope
        # The retry may carry a newer ALREADY ARRIVED camera input. Recompute
        # its modulation; never reuse the failed candidate's conditioning.
        self.tc.camera_cache_chunk_idx = -1
        self.method.history = list(self.history)
        self.method.reference = self.reference
        self.method.last_clean, self.method.last_cache = self.last_clean, self.last_cache
        del self.method.rows[self.row_count:]
        self.rng.set_state(self.rng_state)
        self.cache._tidekv_retry_position = self.index
        self.release('aborted_for_same_position_retry')

    def commit(self):
        self.validate()
        assert all(k._curr_chunk_idx is None and k._prev_chunk_idx == self.index
                   for k in self.kvs), 'P1 clean finalize must precede commit'
        if hasattr(self.cache, '_tidekv_retry_position'):
            del self.cache._tidekv_retry_position
        self.release('committed')

    def release(self, status):
        self.aux.release()
        self.rng_state = self.previous_final = self.previous_rope = None
        self.noise_bank = self.history = self.reference = self.last_clean = self.last_cache = None
        self.status = status


class FreshRowCheckpoint(FreshRetryCheckpoint):
    def __init__(self,pipeline,cache,method,index,registry):
        assert getattr(cache,'_tidekv_retry_position',None) is None
        super().__init__(pipeline,cache,method,index)
        self.journals=[MatureRowJournal(registry,k,index) for k in self.kvs]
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
                self.recovery_KV_copy_bytes+=2*length*j.saved_bytes//j.cache.chunk_size
            self.recovery_KV_copy_bytes+=j.saved_bytes
            j.abort_finalized()
        del self.cache._tidekv_retry_position

    def commit(self):
        self.validate()
        for j in self.journals:j.validate(finished=True)
        for j in self.journals:j.finish_clean_commit()
        super().commit()


class NativePositionRetryCheckpoint(FreshRetryCheckpoint):
    def __init__(self,*args,**kwargs):
        assert positions._active is not None
        self.roll_registry=positions._active
        super().__init__(*args,**kwargs)

    def abort(self,*,poison_dead_tail=False):
        assert positions._active is self.roll_registry
        super().abort(poison_dead_tail=poison_dead_tail)
        for k in self.kvs:self.roll_registry.retain(k,self.index)
        del self.cache._tidekv_retry_position

    def commit(self):
        assert all(id(k) not in self.roll_registry.pending for k in self.kvs)
        super().commit()
