"""CPU sampler and actual native cache checks for frames1/4, without a model."""
import json
import types
import torch
from flashdreams.core.attention import BlockKVCache
from flashdreams.recipes.wan.transformer.impl.network import WanDiTNetwork
from flashdreams.infra.diffusion.scheduler.fm import FlowMatchSchedulerConfig
from lingbot_chunk_forcing_v2_95 import SpeculativeForcing, history_before_candidate, smooth_scores


def cache_checks(frames):
    tpf = 4
    cache = BlockKVCache(k_shape=(1, 18*tpf, 1, 1), v_shape=(1, 18*tpf, 1, 1),
                         seq_dim=1, chunk_size=frames*tpf, window_size=12*tpf,
                         sink_size=6*tpf, device='cpu', dtype=torch.float32)
    history = []
    rows = []
    for index in range(30):
        cache.before_update(index)
        start, end = cache._current_write_bounds()
        retained = history_before_candidate(history, start, tpf, 6)
        expected = torch.cat(retained, dim=1) if retained else torch.empty(1, 0, 1, 1)
        assert torch.equal(expected, cache.cached_k()[:, :start])
        values = torch.arange(index*frames, (index+1)*frames, dtype=torch.float32)
        k = values.repeat_interleave(tpf).reshape(1, frames*tpf, 1, 1)
        cache.update(k, -k)
        cache.after_update(index)
        history.extend(k.split(tpf, dim=1))
        if len(history) > 18:
            history = history[:6] + history[-12:]
        assert torch.equal(torch.cat(history, dim=1), cache._k[:, :cache.size])
        rows.append(dict(index=index, write_start=start, write_end=end,
                         retained_frames=len(retained), total_frames=len(history)))
    return rows


def sampler_checks(frames, unpatchified=False):
    scheduler = FlowMatchSchedulerConfig(num_inference_steps=4,
        denoising_timesteps=[1000, 750, 500, 250], reference_sampling=True,
        shift=5.0, sigma_max=0.999).setup()
    initial = torch.randn(frames, 2, 16, 16) if unpatchified else torch.randn(1, frames*64, 8)
    geometry = types.SimpleNamespace(patch_size=(1, 2, 2))
    transformer = types.SimpleNamespace(_predict_flow=None,
        patchify_and_maybe_split_cp=lambda x:WanDiTNetwork.patchify_and_maybe_split_cp(geometry,x),
        unpatchify_and_maybe_gather_cp=lambda x:WanDiTNetwork.unpatchify_and_maybe_gather_cp(geometry,8,8,x))

    def predict(x, t):
        return (x * .25 + t * .0001).to(torch.bfloat16)

    rng = torch.Generator().manual_seed(95)
    native = scheduler.sample(initial, predict, rng)
    native_rng = rng.get_state().clone()
    method = SpeculativeForcing(transformer, scheduler, mode='all_active', frames=frames,
                                height=8, width=8)
    rng.manual_seed(95)
    observed = method.sample(initial, predict, rng)
    assert torch.equal(native, observed) and torch.equal(rng.get_state(), native_rng)
    results = []
    for count in [1, 2, 3, 4]:
        manual_rng = torch.Generator().manual_seed(95)
        clean = None
        for k, timestep in enumerate(scheduler.denoising_step_list):
            sigma = scheduler.denoising_sigmas[k]
            noisy = initial if k == 0 else ((1-sigma)*clean + sigma*torch.empty_like(clean).normal_(generator=manual_rng)).to(clean.dtype)
            if k < count:
                flow = predict(noisy, timestep)
                clean = (noisy-sigma*flow).to(flow.dtype)
        rng.manual_seed(95)
        method = SpeculativeForcing(transformer, scheduler, mode='prefix', frames=frames,
                                    height=8, width=8, prefix_steps=count)
        observed = method.sample(initial, predict, rng)
        assert torch.equal(clean, observed)
        assert torch.equal(rng.get_state(), manual_rng.get_state())
        assert torch.equal(rng.get_state(), native_rng)
        assert method.rows[-1]['active_tokens'] == [frames*64]*count + [0]*(4-count)
        results.append(dict(prefix_steps=count, output_equal=True, native_rng_equal=True))
    assert torch.allclose(smooth_scores(torch.ones(frames*64), frames, 8, 8), torch.ones(frames*64))
    return results


if __name__ == '__main__':
    torch.manual_seed(95)
    result = {str(f): dict(cache=cache_checks(f), sampler=sampler_checks(f), unpatchified_sampler=sampler_checks(f,True)) for f in [1, 4]}
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='passed', GPU_used=False, model_inference=False, results=result)))
