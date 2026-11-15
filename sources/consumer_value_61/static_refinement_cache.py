"""Compact immutable-history state for repeated second-step forward diagnostics only.

All seven Sage attention ranges are retained. BF16 storage and V's permuted BF16
companion are needed only for the sink range and current range, which are the two
ranges requantized by a fixed-position refinement. The middle five ranges keep
their original quantized keys/values/scales. This adapter CANNOT advance history.
"""
import torch
from matrix_game.inference.rtx5090.block_graph import KVPlan
from matrix_game.inference.rtx5090_sage.sage_attention import SageWindow, _fused, _key_mean_kernel
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS, WINDOW
from matrix_game.inference.sink_policy import rotated_sink_position
from rob_dit_headroom_suite_02 import Branch as FullBranch, cpu_copy
from long_state_stress import digest

PARTS = 7
LENGTH = WINDOW * FRAME_TOKENS // PARTS
FULL_END = WINDOW * FRAME_TOKENS
FULL_START = FULL_END - FRAME_TOKENS
COMPACT_END = 2 * LENGTH
COMPACT_START = COMPACT_END - FRAME_TOKENS


class StaticWindow(SageWindow):
    def __init__(self, full_k, full_v):
        super().__init__(parts=PARTS)
        # Build exactly the original quantized parent; the forward fills/requantizes
        # its last range. Only then release redundant BF16 V storage.
        self.prepare(full_k, full_v, FULL_START, FULL_END, 0, None)
        self.vperm = self.vperm[[0, PARTS - 1]].contiguous()

    def _scatter(self, source, token0):
        part, local = divmod(token0, self.length)
        assert part in (0, PARTS - 1), 'immutable middle range cannot be overwritten'
        compact = int(part == PARTS - 1)
        super()._scatter(source, compact * self.length + local)
        return part

    def _quantize_part(self, cache_k, part):
        # During initial preparation cache_k is full and vperm still has all ranges.
        if cache_k.shape[1] == FULL_END:
            return super()._quantize_part(cache_k, part)
        assert cache_k.shape[1] == COMPACT_END and part in (0, PARTS - 1)
        compact = int(part == PARTS - 1)
        keys = cache_k[:, compact * self.length:(compact + 1) * self.length]
        heads, dim = cache_k.shape[2:]
        mean = self.key_mean[part:part + 1]
        _key_mean_kernel[(heads, dim // 32)](keys, mean, self.length, heads, dim, COLS=32, num_warps=4)
        _fused.quant_per_block_int8_fuse_sub_mean_cuda(
            keys, mean, self.k_int8[part:part + 1], self.k_scale[part:part + 1], 64, 0)
        _fused.scale_fuse_quant_cuda(self.vperm[compact:compact + 1],
            self.v_fp8[part:part + 1], self.v_scale[part:part + 1], self.length, 2.25, 0)


def make_generator(runtime_class, weights):
    class StaticGenerator(runtime_class):
        def init_kv_cache(self, batch_size, frame_tokens, device, dtype):
            assert batch_size == 1 and frame_tokens == FRAME_TOKENS
            shape = (1, COMPACT_END, self.model.num_heads, self.model.dim // self.model.num_heads)
            self._windows = {}
            return [dict(k=torch.zeros(shape, device=device, dtype=dtype),
                v=torch.zeros(shape, device=device, dtype=dtype),
                sink_k=torch.zeros((1, FRAME_TOKENS, self.model.dim), device=device, dtype=dtype),
                global_end_index=0, local_end_index=0, ring_slot=None, ring_moved_to=None)
                for _ in range(self.model.num_layers)]

        def _plan_kv(self, kv_cache, current_start, grid):
            assert current_start == self.static_current_start, 'static diagnostic cannot advance history'
            assert grid == (1, 15, 27)
            assert all(k['global_end_index'] == current_start + FRAME_TOKENS and
                k['local_end_index'] == FULL_END for k in kv_cache)
            # Original plan_kv_write resets the prior first-step eviction marker
            # on a same-position rewrite. No ring slot or history content moves.
            for cache in kv_cache:
                cache['ring_moved_to'] = None
            return KVPlan(COMPACT_START, COMPACT_END, 0)

        def _self_attention(self, q, v, cache_k, cache_v, start, end, window_start, sink_rotated=False):
            assert (start, end, window_start) == (COMPACT_START, COMPACT_END, 0)
            return self._windows[id(cache_k)].attention(q, cache_k, v, FULL_START, sink_rotated)

    return StaticGenerator(weights)


class StaticBranch(FullBranch):
    def __init__(self, gen, shared_text=None):
        super().__init__(gen, shared_text)
        self.shared_text = shared_text

    def restore(self, snapshot):
        torch.cuda.synchronize()
        if self.shared_text is not None:
            self.gen._text = self.shared_text.gen._text
        self.gen.graphs.clear()
        self.gen._windows.clear()
        self.history = snapshot['kv']
        for target, source in zip(self.kv, snapshot['kv']):
            for k, value in source.items():
                if k in ('k', 'v'):
                    target[k].copy_(torch.cat([value[:, :LENGTH], value[:, -LENGTH:]], dim=1))
                elif isinstance(value, torch.Tensor):
                    target[k].copy_(value)
                else:
                    target[k] = value
            self.gen._windows[id(target['k'])] = StaticWindow(source['k'].cuda(), source['v'].cuda())
        for target, source in zip(self.xc, snapshot['cross']):
            for k, value in source.items():
                if isinstance(value, torch.Tensor): target[k].copy_(value)
            target['is_init'] = False
        self.x = snapshot['latent'].cuda().permute(0, 2, 1, 3, 4)
        b, _, f, h, w = self.x.shape
        self.y = self.x.new_zeros(b, 100, f, h, w)
        self.y[:, :48].copy_(snapshot['control'].cuda().permute(0, 2, 1, 3, 4))
        self.t = snapshot['timestep'].cuda().reshape(1, 1).float()
        self.context = snapshot['context'].cuda()
        self.position = snapshot['position']
        self.gen.static_current_start = self.position * FRAME_TOKENS
        self.sink = rotated_sink_position(snapshot['sink_rope_mode'], self.position, WINDOW)
        torch.cuda.synchronize()

    def state(self, derived=True):
        # Materialize the logical full BF16 cache on CPU for validation only.
        # Unchanged middle BF16 history is the captured parent; it is never rewritten
        # and its exact full-window quantized representation remains resident on GPU.
        full = cpu_copy(self.history)
        for dst, src in zip(full, self.kv):
            for key, value in src.items():
                if key in ('k', 'v'):
                    compact = value.detach().cpu()
                    dst[key][:, :LENGTH].copy_(compact[:, :LENGTH])
                    dst[key][:, -LENGTH:].copy_(compact[:, LENGTH:])
                elif isinstance(value, torch.Tensor): dst[key] = value.detach().cpu()
                else: dst[key] = value
        result = dict(kv=full, cross=self.xc)
        if derived:
            result.update(sage=[vars(self.gen._windows[id(k['k'])]) for k in self.kv],
                text=[vars(self.gen._text[id(c['k'])]) for c in self.xc])
        return digest(result)
