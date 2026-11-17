"""One unpublished P1 candidate: restore live auxiliary state, retain rolled KV.

Qualified separately from ring-V storage. This controller neither changes TF
thresholds nor defers clean maintenance. A rejected, fully generated candidate
must retry the same position from a dense first step before anything is
published. It is not an arbitrary checkpoint or multi-candidate ROB.
"""
import torch
from lingbot_candidate_checkpoint_01 import MutableTreeSnapshot
from prepared_lingbot_image_01 import PreparedImageEncoder


class FreshRetryCheckpoint:
    @torch.no_grad()
    def __init__(self, pipeline, cache, method, index):
        self.pipeline, self.cache, self.method, self.index = pipeline, cache, method, index
        self.tc = cache.transformer_cache
        assert index >= 18, 'Initial implementation covers mature continuous history'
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
