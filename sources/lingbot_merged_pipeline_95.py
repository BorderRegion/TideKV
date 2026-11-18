"""Common clean/first scheduling for sequential, accepted Lingbot chunks.

Current input is supplied before each generate call. Only an already emitted
parent's clean-cache work is deferred. This does not predict actions and does
not implement rejection/rollback. The serial variant is an integration
control; batched execution uses the R56-qualified dependency ordering.
"""
import contextlib
import torch
from lingbot_clean_first_pair_95 import serial_pair
from lingbot_clean_first_split_95 import CleanFirstSplit


class MergedPipeline:
    def __init__(self, pipeline, cache, *, mode='batched', pair=None):
        assert mode in {'serial', 'batched'}
        self.pipe, self.cache, self.mode = pipeline, cache, mode
        self.t = pipeline.diffusion_model.transformer
        self.tc = cache.transformer_cache
        assert pipeline.diffusion_model.config.context_noise == 0
        assert self.tc.network_cache_uncond is None
        assert not self.t._use_cuda_graph and not self.t.config.stamp_image_latent
        self.raw = getattr(self.t.network, '_orig_mod', self.t.network)
        self.pair = pair if pair is not None else (
            CleanFirstSplit(self.raw, dynamic=self.t.config.compile_dynamic)
            if mode == 'batched' else None)
        self.pending = None
        self.parent_rope = None
        self.original_predict = self.t.predict_flow
        self.original_start = self.tc.start
        self.merged_pairs = 0
        self.drains = 0
        self.installed = False

    def defer(self):
        assert self.installed and self.pending is None
        final = self.cache.final_state
        assert final is not None and final.cache is self.tc
        assert final.autoregressive_index == self.cache.autoregressive_index
        assert self.tc.autoregressive_index == final.autoregressive_index
        assert all(b.self_attn._curr_chunk_idx == final.autoregressive_index
                   for b in self.tc.network_cache.block_caches)
        self.pending = final
        # shift_t may return a reusable view. Retain the parent's actual RoPE.
        self.parent_rope = self.tc.rope_freqs.detach().clone()

    def start(self, index):
        if self.pending is None:
            return self.original_start(index)
        assert index == self.pending.autoregressive_index + 1
        self.tc.rope_freqs = self.tc.rope_adapter.shift_t(index)
        self.tc.autoregressive_index = index
        # The parent still needs the old history. Each pair layer performs
        # native after_update(parent), before_update(child) after that read.

    def predict(self, noisy_latent, timestep, cache, input):
        if self.pending is None:
            return self.original_predict(noisy_latent=noisy_latent, timestep=timestep,
                                         cache=cache, input=input)
        parent = self.pending
        assert cache is self.tc
        assert cache.autoregressive_index == parent.autoregressive_index + 1
        kwargs = dict(parent_x=self.t._build_network_input(parent.clean_latent, parent.input.i2v),
            child_x=self.t._build_network_input(noisy_latent, input.i2v),
            parent_timestep=torch.tensor(0., device=self.t.device, dtype=self.t.dtype),
            child_timestep=timestep, cache=cache.network_cache,
            parent_rope=self.parent_rope, child_rope=cache.rope_freqs,
            child_plucker=input.plucker.to(dtype=self.t.dtype),
            parent_index=parent.autoregressive_index)
        if self.mode == 'serial':
            _, flow = serial_pair(self.t.network, **kwargs)
        else:
            _, flow = self.pair(**kwargs)
        cache.camera_cache_chunk_idx = cache.autoregressive_index
        self.pending = self.parent_rope = None
        self.merged_pairs += 1
        return flow

    def drain(self):
        assert self.installed and self.pending is not None
        parent = self.pending
        assert parent is self.cache.final_state
        assert self.tc.autoregressive_index == parent.autoregressive_index
        self.pending = self.parent_rope = None
        self.pipe.finalize(parent.autoregressive_index, self.cache)
        self.drains += 1

    @contextlib.contextmanager
    def install(self):
        assert not self.installed
        # Restore instance dictionaries exactly; diagnostics must not leave
        # a bound start method as a new persistent cache field.
        saved_start = vars(self.tc).get('start')
        had_start = 'start' in vars(self.tc)
        saved_predict = vars(self.t).get('predict_flow')
        had_predict = 'predict_flow' in vars(self.t)
        self.tc.start = self.start
        self.t.predict_flow = self.predict
        self.installed = True
        try:
            yield self
        finally:
            if had_start:
                self.tc.start = saved_start
            else:
                del self.tc.start
            if had_predict:
                self.t.predict_flow = saved_predict
            else:
                del self.t.predict_flow
            self.installed = False
