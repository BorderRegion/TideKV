"""Independent training-free Speculative Forcing adaptation, arXiv:2610.22347v1.

No author code/weights are implied. Existing low-latency Lingbot configuration
is retained. Dense mode is a correctness reference, never a speed baseline.
"""
import contextlib
import copy
import types
import torch
import torch.nn.functional as F


class SelectedKV:
    def __init__(self, base, active, dense):
        self.base = base
        self.active = active
        self.dense = dense
        start, end = base._current_write_bounds()
        assert end - start == base.chunk_size
        assert base.seq_dim == 1
        self.positions = active + start

    def update(self, k, v):
        if self.dense:
            k = k.index_select(1, self.active)
            v = v.index_select(1, self.active)
        self.base._k.index_copy_(1, self.positions, k)
        self.base._v.index_copy_(1, self.positions, v)

    def cached_k(self):
        return self.base.cached_k()

    def cached_v(self):
        return self.base.cached_v()


class SelectedCache:
    def __init__(self, original, active, dense):
        self.block_caches = []
        for block in original.block_caches:
            selected = copy.copy(block)
            selected.self_attn = SelectedKV(block.self_attn, active, dense)
            # The original shortcut adds only freshly projected keys. It would
            # omit committed keys in the current chunk during a sparse pass.
            selected.reuse_key_history = False
            if not dense:
                selected.camera_scale = block.camera_scale.index_select(-2, active)
                selected.camera_shift = block.camera_shift.index_select(-2, active)
            self.block_caches.append(selected)

    def __getitem__(self, index):
        return self.block_caches[index]


def smooth_scores(score, frames, height, width):
    grid = score.reshape(frames, 1, height, width)
    axis = torch.arange(-4, 5, device=score.device, dtype=torch.float32)
    weights = torch.exp(-axis.square() / 2)
    weights = weights / weights.sum()
    kernel = (weights[:, None] * weights[None, :]).reshape(1, 1, 9, 9)
    spatial = F.conv2d(F.pad(grid, (4, 4, 4, 4), mode='reflect'), kernel)
    temporal = []
    for t in range(frames):
        distance = torch.arange(frames - t, device=score.device, dtype=torch.float32)
        w = torch.exp(-distance.square() / 2)
        temporal.append((spatial[t:] * w[:, None, None, None]).sum(0) / w.sum())
    return torch.stack(temporal).flatten()


def nearest_clean(draft, bank):
    # Bounded temporary distance tiles, not an N x history x channels tensor.
    a, b = draft[0].float(), bank[0].float()
    out = []
    for start in range(0, len(a), 256):
        q = a[start:start + 256]
        distance2 = (q.square().sum(-1)[:, None] + b.square().sum(-1)[None, :]
                     - 2 * q @ b.T)
        out.append(distance2.clamp_min_(0).amin(-1).sqrt())
    return torch.cat(out)


class SpeculativeForcing:
    def __init__(self, transformer, scheduler, mode='paper', dense=False,
                 frames=1, height=30, width=52):
        assert mode in {'all_active', 'forced', 'paper'}
        self.transformer, self.scheduler = transformer, scheduler
        self.mode, self.dense = mode, dense
        self.frames, self.height, self.width = frames, height, width
        self.active = None
        self.history = []
        self.reference = None
        self.rows = []
        self.last_clean = None
        self.native_predict = transformer._predict_flow
        self.native_sample = scheduler.sample
        self.native_flow = getattr(transformer, 'predict_flow', None)

    def capture_reference(self, noisy_latent, timestep, cache, input=None,
                          network_extra_kwargs=None):
        if self.reference is None and input is not None and cache.autoregressive_index == 0:
            self.reference = input.latent[..., :self.height * self.width, :].detach()
        return self.native_flow(noisy_latent=noisy_latent, timestep=timestep,
            cache=cache, input=input, network_extra_kwargs=network_extra_kwargs)

    def predict(self, *, network_input, timestep, cache, autoregressive_index,
                network_extra_kwargs, uncond):
        assert not uncond
        if self.active is None or self.active.numel() == network_input.shape[-2]:
            return self.native_predict(network_input=network_input, timestep=timestep,
                cache=cache, autoregressive_index=autoregressive_index,
                network_extra_kwargs=network_extra_kwargs, uncond=uncond)
        active = self.active
        selected = SelectedCache(cache.network_cache, active, self.dense)
        x = network_input if self.dense else network_input.index_select(-2, active)
        rope = cache.rope_freqs if self.dense else cache.rope_freqs.index_select(0, active)
        network = self.transformer._select_network(autoregressive_index, uncond=False)
        flow = network(x=x, timesteps=timestep, cache=selected, rope_freqs=rope,
                       current_chunk_idx=autoregressive_index, eager_mode=False,
                       **network_extra_kwargs)
        if self.dense:
            return flow
        result = flow.new_zeros((*network_input.shape[:-1], flow.shape[-1]))
        result.index_copy_(-2, active, flow)
        return result

    def sample(self, initial_noise, predict_flow, rng=None):
        s = self.scheduler
        assert s.config.reference_sampling
        n = initial_noise.shape[-2]
        assert initial_noise.shape[0] == 1 and n == self.frames * self.height * self.width
        active = torch.arange(n, device=initial_noise.device)
        clean = previous = None
        counts, score_rows = [], []
        try:
            for k, timestep in enumerate(s.denoising_step_list):
                sigma = s.denoising_sigmas[k]
                noisy = initial_noise if k == 0 else (
                    (1.0 - sigma) * clean + sigma * torch.empty_like(clean).normal_(generator=rng)
                ).to(clean.dtype)
                counts.append(active.numel())
                if active.numel() == 0:
                    # Still consume the native RNG draws; no model forward.
                    continue
                self.active = active
                flow = predict_flow(noisy, timestep)
                estimate = (noisy - sigma * flow).to(flow.dtype)
                if clean is None:
                    clean = estimate
                else:
                    clean = clean.clone()
                    clean.index_copy_(-2, active, estimate.index_select(-2, active))
                if k == len(s.denoising_step_list) - 1:
                    continue
                if self.mode == 'all_active':
                    pass
                elif self.mode == 'forced':
                    # Deterministic synthetic masks only for sparse-vs-dense audit.
                    active = active[active.remainder(4) > k]
                else:
                    if k == 0:
                        bank = ([self.reference] if self.reference is not None else []) + self.history
                        score = nearest_clean(clean, torch.cat(bank, dim=-2)) if bank else torch.full(
                            (n,), float('inf'), device=clean.device)
                        threshold = 0.375
                    else:
                        score = (clean.float() - previous.float()).norm(dim=-1).flatten()
                        threshold = 0.300
                    score = smooth_scores(score, self.frames, self.height, self.width)
                    candidate = score.index_select(0, active)
                    score_rows.append(dict(step=k, minimum=float(candidate.min()),
                        median=float(candidate.median()), maximum=float(candidate.max()),
                        threshold=threshold))
                    active = active[candidate > threshold]
                previous = clean.clone()
        finally:
            self.active = None  # clean-cache forward is always full and native
        assert clean is not None
        self.last_clean = clean.detach()
        self.history.append(clean.detach())
        # Existing local scene: six sink frames plus twelve rolling frames.
        # Only frames in the generator attention history are eligible evidence.
        if len(self.history) > 18:
            self.history = self.history[:6] + self.history[-12:]
        self.rows.append(dict(active_tokens=counts, mean_steps=sum(counts) / n,
                              score_summary=score_rows))
        return clean

    @contextlib.contextmanager
    def install(self):
        self.transformer._predict_flow = self.predict
        self.transformer.predict_flow = self.capture_reference
        self.scheduler.sample = self.sample
        try:
            yield self
        finally:
            self.transformer._predict_flow = self.native_predict
            self.transformer.predict_flow = self.native_flow
            self.scheduler.sample = self.native_sample


def cpu_check():
    from flashdreams.infra.diffusion.scheduler.fm import FlowMatchSchedulerConfig
    scheduler = FlowMatchSchedulerConfig(num_inference_steps=4,
        denoising_timesteps=[1000, 750, 500, 250], reference_sampling=True,
        shift=5.0, sigma_max=0.999).setup()
    transformer = types.SimpleNamespace(_predict_flow=None)
    initial = torch.randn(1, 64, 8)
    def predict(x, t):
        return (x * 0.25 + t * 0.0001).to(torch.bfloat16)
    native_rng = torch.Generator().manual_seed(95)
    control_rng = torch.Generator().manual_seed(95)
    native = scheduler.sample(initial, predict, native_rng)
    method = SpeculativeForcing(transformer, scheduler, mode='all_active', height=8, width=8)
    observed = method.sample(initial, predict, control_rng)
    assert torch.equal(native, observed)
    assert torch.equal(native_rng.get_state(), control_rng.get_state())
    x = torch.randn(1, 12, 8)
    distances = nearest_clean(x, x)
    assert distances.max() < 0.003
    assert torch.allclose(smooth_scores(torch.ones(64), 1, 8, 8), torch.ones(64))
    assert not torch.cuda.is_initialized()
    print('CPU native-sampler equality, RNG, nearest-bank and smoothing checks passed')


if __name__ == '__main__':
    cpu_check()
