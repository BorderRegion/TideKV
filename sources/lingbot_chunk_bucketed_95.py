"""Existing shared query bucketing adapted to frame-aware TF histories.

This is the same padding scheme as the prior one-frame runtime. Its geometry
is derived from the actual chunk, including reporting the executed dummy work.
It is common baseline infrastructure, not a TideKV mechanism.
"""
import json
from types import SimpleNamespace

import torch
from flashdreams.core.attention import BlockKVCache
from flashdreams.infra.diffusion.scheduler.fm import FlowMatchSchedulerConfig
from lingbot_bucketed_forcing_95 import BucketedForcing, BucketedKV, bucket_size
from lingbot_chunk_forcing_v2_95 import SpeculativeForcing


class ChunkBucketedForcing(SpeculativeForcing):
    # The original predict implementation already derives the maximum query
    # length from network_input. Reuse its tested masking and KV writes.
    predict = BucketedForcing.predict

    def sample(self, initial_noise, predict_flow, rng=None):
        result = super().sample(initial_noise, predict_flow, rng)
        total = self.frames * self.height * self.width
        row = self.rows[-1]
        row['executed_tokens'] = [bucket_size(n, total) for n in row['active_tokens']]
        row['mean_executed_steps'] = sum(row['executed_tokens']) / total
        return result


def cpu_checks():
    torch.set_num_threads(1)
    total = 6240
    sizes = sorted({bucket_size(i, total) for i in range(1, total + 1)})
    assert len(sizes) == 49 and sizes[-1] == total
    assert bucket_size(0, total) == 0
    assert all(i <= bucket_size(i, total) < i + 128 for i in range(1, total + 1))
    rng = torch.Generator().manual_seed(95)
    tested = []
    for window in [12, 18]:
        capacity = (6 + window) * 1560
        cache = BlockKVCache(k_shape=(1, capacity, 1, 2), v_shape=(1, capacity, 1, 2),
                            chunk_size=total, window_size=window*1560, sink_size=6*1560,
                            seq_dim=1, dtype=torch.float32, device='cpu')
        cache._k.zero_()
        cache._v.zero_()
        for index in range(8):
            cache.before_update(index)
            values = torch.randn(1, total, 1, 2, generator=rng)
            cache.update(values, -values)
            start, end = cache._current_write_bounds()
            assert end - start == total
            for count in [1, 1560, 5045, 6173, total]:
                active = torch.randperm(total, generator=rng)[:count].sort().values
                size = bucket_size(count, total)
                key = torch.randn(1, size, 1, 2, generator=rng)
                key[:, count:] = float('nan')
                old_k, old_v = cache._k.clone(), cache._v.clone()
                BucketedKV(cache, active, False).update(key, -key)
                old_k[:, start+active] = key[:, :count]
                old_v[:, start+active] = -key[:, :count]
                assert torch.equal(cache._k, old_k) and torch.equal(cache._v, old_v)
                assert torch.isfinite(cache._k).all() and torch.isfinite(cache._v).all()
                tested.append(dict(window_frames=window, index=index, active=count, executed=size))
            cache.after_update(index)
    scheduler = FlowMatchSchedulerConfig(denoising_timesteps=[1000, 750, 500, 250],
                                        reference_sampling=True).setup()
    method = ChunkBucketedForcing(SimpleNamespace(_predict_flow=None), scheduler,
                                 mode='prefix', frames=4, prefix_steps=1)
    initial = torch.randn(1, total, 8, generator=rng)
    method.sample(initial, lambda x, t: x * .01, rng)
    assert method.rows[-1]['active_tokens'] == [total, 0, 0, 0]
    assert method.rows[-1]['executed_tokens'] == [total, 0, 0, 0]
    assert method.rows[-1]['mean_executed_steps'] == 1
    assert not torch.cuda.is_initialized()
    return dict(status='passed_fourframe_bucket_CPU', GPU_used=False,
                buckets=sizes, real_cache_updates=len(tested), cases=tested,
                dummy_NaN_never_enters_KV=True, history_and_inactive_rows_preserved=True,
                prefix_execution_counts_correct=True, tidekv_specific=False)


if __name__ == '__main__':
    with torch.no_grad():
        print(json.dumps(cpu_checks()))
