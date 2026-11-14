"""One common attention adapter; upstream cache/upsert and masks stay intact.

Cold prefix uses the original path by explicit policy. The packed path is only
enabled after all16 addressable history buckets have been populated. The host
must select the CURRENT call's frame (the parent's frame for future ROB work).
Backend policy must be FLASH_ATTENTION only at the outer execution boundary.
"""
import torch
from torch.nn import functional as F

from waypoint_packed_attention_index_16 import steady_token_count


def packed_indices(block_mask, capacity, global_write_step):
    if block_mask.BLOCK_SIZE != (128, 128):
        raise ValueError('Only pinned128-token full blocks are qualified')
    count = steady_token_count(capacity, 512, global_write_step)
    blocks = count // 128
    # The original mask has identical rows for all query blocks, all-full
    # visibility and stable physical order. No new lifetime predictor is used.
    first_row = block_mask.full_kv_indices[0, 0, 0, :blocks].to(torch.int64)
    offsets = torch.arange(128, device=first_row.device, dtype=torch.int64)
    return (first_row[:, None] * 128 + offsets[None, :]).reshape(-1)


def packed_flash_attention(q, k, v, block_mask, global_write_step, enable_gqa=True):
    if q.shape != (1, 32, 512, 64) or k.shape != v.shape:
        raise ValueError('Unqualified attention dimensions')
    if k.shape[:2] != (1, 16) or k.shape[-1] != 64 or not enable_gqa:
        raise ValueError('Unqualified KV/GQA dimensions')
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('Unqualified attention precision')
    indices = packed_indices(block_mask, k.shape[2], global_write_step)
    # Both gathers are part of the candidate and must remain inside timing.
    packed_k = torch.index_select(k, 2, indices)
    packed_v = torch.index_select(v, 2, indices)
    return F.scaled_dot_product_attention(q, packed_k, packed_v,
        dropout_p=0.0, is_causal=False, enable_gqa=True)


def audit_mask(block_mask, token_mask, capacity, global_write_step):
    """Eager-only qualification; never hide these CPU reads inside timing."""
    indices = packed_indices(block_mask, capacity, global_write_step)
    expected = token_mask.nonzero().flatten().to(torch.int64)
    if not torch.equal(indices, expected):
        raise RuntimeError('Packed mask differs from actual source visibility')
    if not torch.all(block_mask.kv_num_blocks == 0).item():
        raise RuntimeError('Partial attention blocks unsupported')
    if not torch.all(block_mask.full_kv_num_blocks == indices.numel() // 128).item():
        raise RuntimeError('Wrong phase or cold history')
    rows = block_mask.full_kv_indices[0, 0, :, :indices.numel() // 128]
    if not torch.equal(rows, rows[:1].expand_as(rows)):
        raise RuntimeError('Query-dependent visibility unsupported')
    return indices


class PackedAttentionRoute:
    def __init__(self, original):
        self.original = original
        self.enabled = False
        self.global_write_step = False
        self.current_frame = None

    def deactivate(self):
        self.enabled = False
        self.current_frame = None

    def select_frame(self, frame):
        if type(frame) is not int or frame < 0:
            raise ValueError('Expected the actual nonnegative current frame')
        self.current_frame = frame
        self.global_write_step = frame % 8 == 0

    def activate(self, cache, frame):
        # Run after the native136-block prefix and after every reset/reload.
        if len(cache.layers) != 24:
            raise ValueError('Unqualified model')
        for layer in cache.layers:
            if layer.tpf != 512 or layer.num_buckets != 16:
                raise ValueError('Unqualified cache geometry')
            history = layer.L // 512
            if (history, layer.pinned_dilation) not in [(16, 1), (128, 8)]:
                raise ValueError('Unqualified cache lifetime')
            expected = torch.zeros_like(layer.written)
            expected[:16 * 512] = True
            expected[layer.L:] = True
            if not torch.equal(expected, layer.written):
                raise RuntimeError('Candidate requires fully populated canonical buckets')
        self.select_frame(frame)
        self.enabled = True

    def __call__(self, q, k, v, *, block_mask, enable_gqa):
        if not self.enabled:
            return self.original(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)
        return packed_flash_attention(q, k, v, block_mask, self.global_write_step, enable_gqa)
