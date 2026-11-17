"""Actual cache lifecycle check: accepted tokens must not be overwritten."""
import json
import torch
from flashdreams.core.attention import BlockKVCache
from lingbot_speculative_forcing_95 import SelectedKV


def main():
    caches = [BlockKVCache(k_shape=(1, 72, 2, 4), v_shape=(1, 72, 2, 4),
        seq_dim=1, chunk_size=4, window_size=48, sink_size=24,
        device='cpu', dtype=torch.float32) for _ in range(2)]
    active = torch.tensor([1, 3])
    observations = []
    for chunk in range(26):
        for cache in caches:
            cache.before_update(chunk)
            cache.update(torch.full((1, 4, 2, 4), chunk + 1.),
                         torch.full((1, 4, 2, 4), -chunk - 1.))
        before_k = caches[0].cached_k().clone()
        before_v = caches[0].cached_v().clone()
        start, end = caches[0]._current_write_bounds()
        k = torch.full((1, 4, 2, 4), chunk + 101.)
        v = -k
        SelectedKV(caches[0], active, dense=True).update(k, v)
        SelectedKV(caches[1], active, dense=False).update(k[:, active], v[:, active])
        for cache in caches:
            assert torch.equal(cache.cached_k()[:, start + active], k[:, active])
            assert torch.equal(cache.cached_v()[:, start + active], v[:, active])
            preserved = torch.ones(cache.size, dtype=torch.bool)
            preserved[start + active] = False
            assert torch.equal(cache.cached_k()[:, preserved], before_k[:, preserved])
            assert torch.equal(cache.cached_v()[:, preserved], before_v[:, preserved])
            cache.after_update(chunk)
        visible = caches[0].size
        assert torch.equal(caches[0]._k[:, :visible], caches[1]._k[:, :visible])
        assert torch.equal(caches[0]._v[:, :visible], caches[1]._v[:, :visible])
        observations.append(dict(chunk=chunk, write_start=start, write_end=end,
                                 visible=caches[0].size))
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='passed', chunks=26, sink_fill=6, full_history=18,
                         rollover_chunks=8, observations=observations)))


if __name__ == '__main__':
    main()
