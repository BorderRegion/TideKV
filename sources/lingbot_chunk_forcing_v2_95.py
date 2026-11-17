"""Independent training-free Speculative Forcing adaptation, arXiv:2610.22347v1.

No author code/weights are implied. Four-latent grouping support for the released Lingbot backbone.
History is tracked by latent frame and actual cache write bounds. Dense mode is a correctness reference, never a speed baseline.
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
    a = draft.reshape(-1, draft.shape[-1]).float()
    b = bank.reshape(-1, bank.shape[-1]).float()
    out = []
    for start in range(0, len(a), 256):
        q = a[start:start + 256]
        distance2 = (q.square().sum(-1)[:, None] + b.square().sum(-1)[None, :]
                     - 2 * q @ b.T)
        out.append(distance2.clamp_min_(0).amin(-1).sqrt())
    return torch.cat(out)


def history_before_candidate(history, write_start, tokens_per_frame, sink_frames):
    """Return exactly the clean frames retained before the new candidate slots."""
    assert write_start % tokens_per_frame == 0
    keep = write_start // tokens_per_frame
    assert 0 <= keep <= len(history)
    head = min(sink_frames, keep)
    tail = keep - head
    return history[:head] + (history[-tail:] if tail else [])


class SpeculativeForcing:
    def __init__(self, transformer, scheduler, mode='paper', dense=False,
                 frames=1, height=30, width=52, sink_frames=6, window_frames=12, prefix_steps=1):
        assert mode in {'all_active', 'forced', 'paper', 'prefix'}
        self.transformer, self.scheduler = transformer, scheduler
        self.mode, self.dense = mode, dense
        self.frames, self.height, self.width = frames, height, width
        assert frames in {1, 4}
        self.sink_frames, self.window_frames = sink_frames, window_frames
        self.prefix_steps = prefix_steps
        assert sink_frames >= 0 and window_frames >= frames and 1 <= prefix_steps <= 4
        self.active = None
        self.history = []
        self.reference = None
        self.rows = []
        self.last_clean = None
        self.last_cache = None
        self.threshold_red, self.threshold_stability = 0.375, 0.300
        self.audit_teacher = False
        self.collect_score_summary = True
        self.native_predict = transformer._predict_flow
        self.native_sample = scheduler.sample
        self.native_flow = getattr(transformer, 'predict_flow', None)

    def capture_reference(self, noisy_latent, timestep, cache, input=None,
                          network_extra_kwargs=None):
        self.last_cache = cache
        if self.reference is None and input is not None and cache.autoregressive_index == 0:
            self.reference = input.i2v.latent[..., :self.height * self.width, :].detach()
        assert network_extra_kwargs is None
        return self.native_flow(noisy_latent=noisy_latent, timestep=timestep,
            cache=cache, input=input)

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
        native_clean = expected_rng = expected_tail = None
        if self.mode == 'all_active' or self.audit_teacher:
            saved_rng = rng.get_state()
            native_clean = self.native_sample(initial_noise, predict_flow, rng)
            expected_rng = rng.get_state()
            if self.last_cache is not None and self.mode == 'all_active':
                expected_tail = []
                for b in self.last_cache.network_cache.block_caches:
                    start, end = b.self_attn._current_write_bounds()
                    expected_tail.append((start, end,
                        b.self_attn._k[:, start:end].clone(), b.self_attn._v[:, start:end].clone()))
            rng.set_state(saved_rng)
        unpatchified = initial_noise.ndim > 3
        patchify = self.transformer.patchify_and_maybe_split_cp if unpatchified else lambda x: x
        unpatchify = self.transformer.unpatchify_and_maybe_gather_cp if unpatchified else lambda x: x
        n = patchify(initial_noise).shape[-2]
        tokens = patchify(initial_noise)
        assert n == self.frames * self.height * self.width, tuple(initial_noise.shape)
        assert tokens.numel() == n * tokens.shape[-1], 'Only a single video stream is supported'
        active = torch.arange(n, device=initial_noise.device)
        commit_steps = torch.full((n,),4,device=initial_noise.device,dtype=torch.int8)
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
                if clean is None or active.numel() == n:
                    clean = estimate
                else:
                    merged = patchify(clean).clone()
                    merged.index_copy_(-2, active, patchify(estimate).index_select(-2, active))
                    # Preserve the native layout used by empty_like(...).normal_
                    # in the next step; layout changes change logical RNG draws.
                    clean = torch.empty_like(estimate).copy_(unpatchify(merged))
                token_clean = patchify(clean)
                if k == len(s.denoising_step_list) - 1:
                    continue
                if self.mode == 'all_active':
                    pass
                elif self.mode == 'prefix':
                    if k + 1 >= self.prefix_steps:
                        commit_steps[active] = k + 1
                        active = active[:0]
                elif self.mode == 'forced':
                    # Deterministic synthetic masks only for sparse-vs-dense audit.
                    active = active[active.remainder(4) > k]
                else:
                    if k == 0:
                        # Read the actual native write boundary after the
                        # first full pass. At len4 the initial rollover can
                        # evict only two frames; chunk-count arithmetic is wrong.
                        assert self.last_cache is not None
                        kv = self.last_cache.network_cache.block_caches[0].self_attn
                        start, end = kv._current_write_bounds()
                        assert end - start == n
                        history = history_before_candidate(
                            self.history, start, self.height * self.width, self.sink_frames)
                        bank = ([self.reference] if self.reference is not None else []) + history
                        score = nearest_clean(token_clean, torch.cat(bank, dim=-2)) if bank else torch.full(
                            (n,), float('inf'), device=clean.device)
                        threshold = self.threshold_red
                    else:
                        score = (token_clean.float() - previous.float()).norm(dim=-1).flatten()
                        threshold = self.threshold_stability
                    score = smooth_scores(score, self.frames, self.height, self.width)
                    candidate = score.index_select(0, active)
                    if self.collect_score_summary:
                        score_rows.append(dict(step=k, minimum=float(candidate.min()),
                            median=float(candidate.median()), maximum=float(candidate.max()),
                            threshold=threshold))
                    accepted = candidate <= threshold
                    commit_steps[active[accepted]] = k+1
                    active = active[~accepted]
                previous = token_clean.clone()
        finally:
            self.active = None  # clean-cache forward is always full and native
        assert clean is not None
        self.last_clean = clean.detach()
        # Store frames, not chunks: sink boundaries may split a four-frame chunk.
        self.history.extend(patchify(clean).detach().split(self.height * self.width, dim=-2))
        capacity = self.sink_frames + self.window_frames
        if len(self.history) > capacity:
            self.history = self.history[:self.sink_frames] + self.history[-self.window_frames:]
        row = dict(active_tokens=counts, mean_steps=sum(counts) / n, score_summary=score_rows)
        if self.mode == 'all_active':
            row['same_parent_native_output_equal'] = torch.equal(clean, native_clean)
            row['same_parent_native_rng_equal'] = torch.equal(rng.get_state(), expected_rng)
            row['same_parent_native_kv_equal'] = all(
                torch.equal(b.self_attn._k[:, start:end], k) and
                torch.equal(b.self_attn._v[:, start:end], v)
                for b, (start, end, k, v) in zip(self.last_cache.network_cache.block_caches, expected_tail)
            ) if expected_tail is not None else True
            assert all(row[k] for k in row if k.startswith('same_parent_')), row
        elif native_clean is not None:
            truth = patchify(native_clean).float()
            gap = (patchify(clean).float()-truth).norm(dim=-1).flatten()/truth.norm(dim=-1).median().clamp_min(1e-8)
            early = commit_steps < 4
            row['teacher_oracle'] = dict(epsilon=.24,early_tokens=int(early.sum()),
                early_precision=float((gap[early]<=.24).float().mean()) if early.any() else None,
                all_token_precision=float((gap<=.24).float().mean()),max_relative_gap=float(gap.max()),
                mean_relative_gap=float(gap.mean()),rng_equal=torch.equal(rng.get_state(),expected_rng),
                excluded_from_performance=True,human_quality=False)
            assert row['teacher_oracle']['rng_equal']
        self.rows.append(row)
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
    assert torch.equal(distances, nearest_clean(x[0], x[0]))
    assert torch.allclose(smooth_scores(torch.ones(64), 1, 8, 8), torch.ones(64))
    assert not torch.cuda.is_initialized()
    print('CPU native-sampler equality, RNG, nearest-bank and smoothing checks passed')


if __name__ == '__main__':
    cpu_check()
