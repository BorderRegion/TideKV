"""Exact derived-V lifetime experiment, without modifying pinned model source.

V permutation is ephemeral: canonical BF16 V remains authoritative and the
FP8 consumer representation is persistent. K-only sink rotations do not
invalidate V. Uses the original Sage partitioning, scaling and attention.
"""
from contextlib import contextmanager
import torch
import triton
import triton.language as tl
from matrix_game.inference.rtx5090_sage.sage_attention import (
    SageWindow, _key_mean_kernel, _merge_kernel, _fused, sm89_compile)


@triton.jit
def _direct_v(src, dst, scales, N: tl.constexpr, H: tl.constexpr,
              D: tl.constexpr, PAD: tl.constexpr, T: tl.constexpr,
              C: tl.constexpr):
    head = tl.program_id(0)
    d = tl.program_id(1) * C + tl.arange(0, C)
    t = tl.arange(0, T)
    x = tl.load(src + (t[:, None] * H + head) * D + d[None, :],
                mask=(t[:, None] < N) & (d[None, :] < D), other=0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    # Upstream was compiled with --use_fast_math and uses scale_max=2.25.
    scale = amax * (1.0 / 2.25)
    inverse = 2.25 / amax
    y = x * inverse[None, :]
    local = t % 16
    perm = (t // 16) * 16 + (local // 8) * 2 + ((local // 2) % 4) * 4 + local % 2
    tl.store(dst + (d[None, :] * H + head) * PAD + perm[:, None], y,
             mask=(t[:, None] < PAD) & (d[None, :] < D))
    tl.store(scales + head * D + d, scale, mask=d < D)


def direct_v(source, output, scales):
    _, n, h, d = source.shape
    padded = output.shape[-1]
    _direct_v[(h, triton.cdiv(d, 8))](
        source, output, scales, N=n, H=h, D=d, PAD=padded,
        T=triton.next_power_of_2(padded), C=8, num_warps=8)


class DirectVWindow(SageWindow):
    def __init__(self):
        super().__init__(parts=7)
        self.raw_v = None

    def _allocate(self, cache_k):
        parts, device = self.parts, cache_k.device
        _, capacity, heads, dim = cache_k.shape
        self.length = length = capacity // parts
        padded = triton.cdiv(length, 64) * 64
        # A zero-sized marker preserves existing allocation/restore contracts;
        # there is no persistent or scratch permuted-BF16 allocation.
        self.vperm = torch.empty(0, dtype=cache_k.dtype, device=device)
        self.v_fp8 = torch.zeros((parts, dim, heads, padded), dtype=torch.float8_e4m3fn, device=device)
        self.v_scale = torch.ones((parts, heads, dim), dtype=torch.float32, device=device)
        self.k_int8 = torch.zeros((parts, length, heads, dim), dtype=torch.int8, device=device)
        self.k_scale = torch.ones((parts, heads, triton.cdiv(length, 64)), dtype=torch.float32, device=device)
        self.key_mean = torch.zeros((parts, heads, dim), dtype=cache_k.dtype, device=device)

    def _quantize_k(self, cache_k, part):
        length = self.length
        heads, dim = cache_k.shape[2:]
        keys = cache_k[:, part * length:(part + 1) * length]
        mean = self.key_mean[part:part + 1]
        _key_mean_kernel[(heads, dim // 32)](keys, mean, length, heads, dim, COLS=32, num_warps=4)
        _fused.quant_per_block_int8_fuse_sub_mean_cuda(
            keys, mean, self.k_int8[part:part + 1], self.k_scale[part:part + 1], 64, 0)

    def _quantize_v(self, part):
        direct_v(self.raw_v[:, part * self.length:(part + 1) * self.length],
                 self.v_fp8[part:part + 1], self.v_scale[part:part + 1])

    def _quantize_part(self, cache_k, part):
        self._quantize_k(cache_k, part)
        self._quantize_v(part)

    def prepare(self, cache_k, cache_v, start, end, window_start, moved_to):
        if not self.usable(cache_k, start, end, window_start):
            self.valid = False
            return
        if self.vperm is None:
            self._allocate(cache_k)
        if self.raw_v is not None:
            assert self.raw_v.data_ptr() == cache_v.data_ptr()
        self.raw_v = cache_v
        if not self.valid:
            for part in range(self.parts - 1):
                self._quantize_part(cache_k, part)
            self.valid = True
        elif moved_to is not None:
            part = moved_to // self.length
            if part != self.parts - 1:
                self._quantize_part(cache_k, part)

    def attention(self, q, cache_k, new_v, start, sink_rotated=False):
        # fused_block writes canonical V before calling this method.
        parts = self.parts
        _, m, heads, dim = q.shape
        self._quantize_part(cache_k, parts - 1)
        if sink_rotated:
            self._quantize_k(cache_k, 0)
        q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
        q_scale = torch.empty((1, heads, triton.cdiv(m, 128) * 4), dtype=torch.float32, device=q.device)
        _fused.quant_per_warp_int8_cuda(q, q_int8, q_scale, 128, 32, 0)
        out = torch.empty((parts, m, heads, dim), dtype=q.dtype, device=q.device)
        sm_scale = dim ** -0.5
        lse = sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            q_int8.expand(parts, -1, -1, -1), self.k_int8, self.v_fp8, out,
            q_scale.expand(parts, -1, -1).contiguous(), self.k_scale, self.v_scale,
            0, 0, 2, sm_scale, 1)
        merged = torch.empty((1, m, heads, dim), dtype=q.dtype, device=q.device)
        _merge_kernel[(m, heads)](out, lse, q, self.key_mean, merged, m, heads, dim, sm_scale,
                                  P=parts, BLOCK=triton.next_power_of_2(dim), num_warps=1)
        return merged


@contextmanager
def direct_v_windows():
    from matrix_game.inference.rtx5080 import self_attention
    old = self_attention.Rtx5080SageWindow
    self_attention.Rtx5080SageWindow = DirectVWindow
    try:
        yield
    finally:
        self_attention.Rtx5080SageWindow = old
