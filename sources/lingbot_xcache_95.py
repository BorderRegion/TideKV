"""Independent X-Cache adaptation for the existing one-frame Lingbot runtime.

Not author code. Table 1 parameters are used. The current camera Plucker input
replaces the original fixed action vector; it is sampled spatially and includes
its global mean. Protected maintenance-parent generations run all blocks.
This module does not select or reduce clean-maintenance frequency.
"""
import contextlib
import math

import torch
from torch import nn


def grid_indices(shape, budget=32):
    """Fixed Cartesian sampling; maximize budget, then preserve aspect ratios."""
    f, h, w = shape
    assert min(shape) > 0 and budget > 0
    choices = []
    for nf in range(1, min(f, budget) + 1):
        for nh in range(1, min(h, budget // nf) + 1):
            nw = min(w, budget // (nf * nh))
            scales = [math.log(a / b) for a, b in zip((nf, nh, nw), shape)]
            mean = sum(scales) / 3
            choices.append(((nf * nh * nw, -sum((x - mean)**2 for x in scales)),
                            (nf, nh, nw)))
    _, counts = max(choices)
    axes = [[round(i * (n - 1) / (k - 1)) for i in range(k)] if k > 1 else [0]
            for n, k in zip(shape, counts)]
    return [(a * h + b) * w + c for a in axes[0] for b in axes[1] for c in axes[2]]


def cosine(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    aa, bb = a.square().sum(), b.square().sum()
    value = (a * b).sum() / (aa * bb).sqrt().clamp_min(1e-12)
    # Identical zero condition vectors should not force a false change.
    return torch.where((aa == 0) & (bb == 0), torch.ones_like(value), value)


def gate_metrics(spatial, global_mean, condition, old_spatial, old_mean,
                 old_condition, ema):
    similarity = torch.stack([cosine(spatial, old_spatial),
                              cosine(global_mean, old_mean),
                              cosine(condition, old_condition)]).min()
    deviation = (spatial - old_spatial).abs().max() / (old_spatial.abs().mean() + 1e-8)
    new_ema = .30 * similarity + .70 * ema
    threshold = torch.maximum(new_ema - .02, new_ema.new_tensor(.97))
    return torch.stack([similarity, deviation, new_ema, threshold])


def protected_generation(index, maintenance_period, bootstrap=18):
    assert maintenance_period >= 1
    return index < bootstrap or (index - bootstrap) % maintenance_period == 0


class Head(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, x, e):
        return self.network.head(x, e)


class Fingerprint(nn.Module):
    def forward(self, x, indices):
        return x.index_select(-2,indices).flatten().float(), x.float().mean(dim=-2).flatten()


class Gate(nn.Module):
    def forward(self, spatial, mean, condition, old_spatial, old_mean, old_condition, ema):
        metrics=gate_metrics(spatial,mean,condition,old_spatial,old_mean,old_condition,ema)
        return metrics, (metrics[0]>=metrics[3]) & (metrics[1]<2.)


class XCache:
    def __init__(self, transformer, scheduler, *, period=4, mode='adaptive',
                 compiled=False, shadow=False, diagnostics=False, grid=(1, 30, 52)):
        assert mode in ['all_compute', 'adaptive', 'forced_skip']
        assert not shadow or mode == 'all_compute'
        from lingbot_sliced_clean_01 import First
        from flashdreams.infra.compile import compile_module
        self.transformer, self.scheduler = transformer, scheduler
        self.period, self.mode, self.shadow, self.grid = period, mode, shadow, grid
        self.diagnostics = diagnostics
        self.network = getattr(transformer.network, '_orig_mod', transformer.network)
        assert len(self.network.blocks) == 30
        compile_one = (lambda m: compile_module(m, dynamic=transformer.config.compile_dynamic)) if compiled else (lambda m: m)
        self.stem = compile_one(First(self.network, 0))
        self.blocks = [compile_one(b) for b in self.network.blocks]
        self.head = compile_one(Head(self.network))
        self.fingerprint = compile_one(Fingerprint())
        self.gate = compile_one(Gate())
        self.indices = torch.tensor(grid_indices(grid), device=transformer.device)
        self.cache, self.ema = {}, {}
        self.condition = None
        self.condition_chunk = None
        self.step, self.sampling = None, False
        self.rows, self.direct_errors = [], []
        self.last_clean = None
        self.pending_row = None
        self.native_predict = transformer._predict_flow
        self.native_flow = transformer.predict_flow
        self.native_sample = scheduler.sample

    def capture_flow(self, noisy_latent, timestep, cache, input=None,
                     network_extra_kwargs=None):
        assert network_extra_kwargs is None
        self.last_cache = cache
        if self.sampling and self.condition_chunk != cache.autoregressive_index:
            plucker = input.plucker
            assert plucker.shape[-2] == math.prod(self.grid), tuple(plucker.shape)
            # One current-condition fingerprint is shared by all (step,block)
            # entries that refer to this generation. Never read future inputs.
            self.condition = torch.cat([
                plucker.index_select(-2, self.indices).flatten().float(),
                plucker.float().mean(dim=-2).flatten()]).detach()
            self.condition_chunk = cache.autoregressive_index
        return self.native_flow(noisy_latent=noisy_latent, timestep=timestep,
                                cache=cache, input=input)

    def predict(self, *, network_input, timestep, cache, autoregressive_index,
                network_extra_kwargs, uncond):
        kwargs = dict(network_input=network_input, timestep=timestep, cache=cache,
                      autoregressive_index=autoregressive_index,
                      network_extra_kwargs=network_extra_kwargs, uncond=uncond)
        if not self.sampling:
            return self.native_predict(**kwargs)  # Clean KV write is always full.
        assert not uncond and not network_extra_kwargs
        assert self.condition_chunk == autoregressive_index and self.condition is not None
        assert 0 <= self.step < 4
        native_output = expected_tail = None
        if self.shadow:
            native_output = self.native_predict(**kwargs)
            expected_tail = []
            for b in cache.network_cache.block_caches:
                k = b.self_attn
                start, end = k._current_write_bounds()
                expected_tail.append((start, end, k._k[:, start:end].clone(),
                                      k._v[:, start:end].clone()))
        x, block_e, head_e = self.stem(network_input, timestep, cache.network_cache, cache.rope_freqs)
        protected = protected_generation(autoregressive_index, self.period)
        evaluated, skipped = 0, 0
        diagnostics = []
        for ordinal, block in enumerate(self.blocks):
            key = (self.step, ordinal)
            old = self.cache.get(key)
            spatial, global_mean = self.fingerprint(x,self.indices)
            forced = protected or ordinal == 0 or old is None or self.mode == 'all_compute'
            reuse = False
            if not forced:
                if self.mode == 'forced_skip':
                    reuse = True
                else:
                    ema = self.ema.get(key, spatial.new_tensor(1.))
                    metrics, decision = self.gate(spatial, global_mean, self.condition,
                                                  old['spatial'], old['mean'], old['condition'], ema)
                    self.ema[key] = metrics[2].detach()
                    # This synchronization is an explicit measured algorithm cost.
                    reuse = bool(decision.item())
                    if self.diagnostics:
                        diagnostics.append(dict(block=ordinal,metrics=metrics.tolist(),reuse=reuse))
                evaluated += 1
            if reuse:
                x = x + old['residual']
                skipped += 1
                # Keep the fingerprint associated with the actual reused residual.
            else:
                y = block(x=x, e=block_e, cache=cache.network_cache[ordinal],
                          rope_freqs=cache.rope_freqs)
                self.cache[key] = dict(residual=(y - x).detach(), spatial=spatial.detach(),
                                       mean=global_mean.detach(), condition=self.condition)
                x = y
        output = self.head(x, head_e)
        if self.pending_row is None:
            self.pending_row = dict(index=autoregressive_index, protected=protected, passes=[])
        assert self.pending_row['index'] == autoregressive_index
        assert not protected or skipped == 0
        self.pending_row['passes'].append(dict(step=self.step, skipped=skipped,
            computed=len(self.blocks)-skipped, gates=evaluated, protected=protected,
            gate_diagnostics=diagnostics))
        if self.shadow:
            a, b = native_output.float(), output.float()
            tail_exact = all(torch.equal(block.self_attn._k[:, start:end], k) and
                             torch.equal(block.self_attn._v[:, start:end], v)
                             for block, (start, end, k, v) in zip(cache.network_cache.block_caches, expected_tail))
            self.direct_errors.append(dict(index=autoregressive_index, step=self.step,
                relative_rms=float((a-b).square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-8)),
                output_exact=torch.equal(native_output, output), current_tail_exact=tail_exact))
        return output

    def sample(self, initial_noise, predict_flow, rng=None):
        assert not self.sampling and self.pending_row is None
        self.sampling, self.step = True, -1
        def step_predict(noisy_latent, timestep):
            self.step += 1
            return predict_flow(noisy_latent, timestep)
        try:
            clean = self.native_sample(initial_noise, step_predict, rng)
            assert self.step == 3 and len(self.pending_row['passes']) == 4
            self.last_clean = clean.detach()
            self.rows.append(self.pending_row)
            self.pending_row = None
            return clean
        finally:
            self.sampling, self.step = False, None

    def owned_bytes(self):
        tensors = [t for entry in self.cache.values() for t in entry.values()]
        tensors += list(self.ema.values())
        # Count shared current-condition tensors once; residual storage is owned.
        unique = {t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in tensors}
        return sum(unique.values())

    @contextlib.contextmanager
    def install(self):
        self.transformer.predict_flow = self.capture_flow
        self.transformer._predict_flow = self.predict
        # An instance-bound sampler preserves the native full four steps even
        # inside the historical P4 controller's class-level one-step override.
        self.scheduler.sample = self.sample
        try:
            yield self
        finally:
            self.transformer.predict_flow = self.native_flow
            self.transformer._predict_flow = self.native_predict
            del self.scheduler.sample


def cpu_checks():
    torch.set_num_threads(1)
    idx = grid_indices((1,30,52))
    assert len(idx) == len(set(idx)) == 32 and min(idx) == 0 and max(idx) == 1559
    assert grid_indices((1,2,2)) == [0,1,2,3]
    spatial = torch.ones(32,16)
    mean = spatial.mean(0)
    condition = torch.tensor([1.,0.])
    def metrics(new_spatial=spatial, new_condition=condition):
        return gate_metrics(new_spatial,mean,new_condition,spatial,mean,condition,torch.tensor(1.))
    m = metrics(); assert m[0] >= m[3] and m[1] < 2
    m = metrics(new_condition=torch.tensor([-1.,0.])); assert m[0] < m[3]
    changed = spatial.clone(); changed[3,7] = 4.
    m = metrics(new_spatial=changed); assert m[1] >= 2
    assert cosine(torch.zeros(4),torch.zeros(4)) == 1
    assert cosine(torch.zeros(4),torch.ones(4)) == 0
    assert all(protected_generation(i,1) for i in range(80))
    assert [i for i in range(18,34) if protected_generation(i,4)] == [18,22,26,30]
    return dict(status='passed', grid_samples=len(idx), checks=[
        'full grid coverage and no duplicate samples', 'small grids keep all tokens',
        'identical state can pass', 'current condition change prevents reuse',
        'sampled outlier fails deviation gate', 'zero condition defined',
        'P1 protects every generation', 'P4 protects actual maintenance parents'],
        gpu_runs=0, author_implementation=False)


if __name__ == '__main__':
    import json
    print(json.dumps(cpu_checks()))
