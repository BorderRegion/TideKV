"""Shared clean/next-first network execution for the pinned Lingbot backbone.

The layer order is parent read -> retire parent -> roll -> child write/read.
Only row-independent QKV/output projections and FFNs are batched. Attention
queries remain separate, with native cache views and per-segment timesteps.
The parent camera buffers are consumed before their in-place child update.

This is common execution infrastructure, not a TideKV-exclusive optimization.
It is a network-pair primitive, not yet an integrated pipeline/retry driver.
Derived from the Apache-2.0 NVIDIA FlashDreams network/block operations at
57917ebc1910e5388a63a79fbabed423341dd6df; upstream files remain unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F

from flashdreams.recipes.wan.transformer.impl.network import sinusoidal_embedding_1d
from lingbot.impl.transformer.impl.modules import (
    OptimizedSelfAttention, _rowwise_fp8_linear, _call_sage_attention, apply_rope_freqs,
)


def prepare_hidden(network, x, timestep):
    assert network._parameters_updated_after_loading_checkpoint
    assert timestep.ndim <= len(x.shape[:-2]), 'Two scalar-conditioned segments only'
    batch_shape = x.shape[:-2]
    if network.patch_embedding_type == 'linear':
        x = network.patch_embedding(x)
    else:
        assert network.patch_embedding_type == 'conv3d'
        x = F.linear(x, network.patch_embedding.weight.reshape(network.dim, -1),
                     network.patch_embedding.bias)
    e = network.time_embedding(sinusoidal_embedding_1d(network.freq_dim, timestep).type_as(x))
    block_e = torch.broadcast_to(network.time_projection(e).unflatten(-1, (6, network.dim)),
                                 batch_shape + (6, network.dim))
    head_e = torch.broadcast_to(e, batch_shape + (network.dim,)).unsqueeze(-2)
    return x, block_e, head_e


def camera_embedding(network, plucker):
    x = network.patch_embedding_wancamctrl(plucker)
    return x + network.c2ws_hidden_states_layer2(F.silu(network.c2ws_hidden_states_layer1(x)))


def qkv_from_projection(attention, projected, length, rope):
    q, k, v = projected.chunk(3, dim=-1)
    shape = (-1, length, attention.n_heads, attention.head_dim)
    q = attention.norm_q(q).reshape(shape)
    k = attention.norm_k(k).reshape(shape)
    v = v.reshape(shape)
    return (apply_rope_freqs(q, rope, interleaved=True),
            apply_rope_freqs(k, rope, interleaved=True), v)


def write_and_attend(attention, qkv, cache, batch_shape, length):
    q, k, v = qkv
    cache.self_attn.update(k, v)
    key = cache.self_attn.cached_k()
    key_mean = None
    if cache.reuse_key_history:
        key_mean = ((cache.key_history_sum + k.sum(dim=1, keepdim=True, dtype=torch.float32))
                    / key.shape[1]).to(key.dtype)
    out = _call_sage_attention(q, key, cache.self_attn.cached_v(), attention.use_tma, key_mean)
    return out.reshape(batch_shape + (length, attention.inner_dim))


class CleanFirstPair(nn.Module):
    def __init__(self, network, *, batched):
        super().__init__()
        self.network = network
        self.batched = batched
        assert len(network.blocks) == 30
        assert network.apply_rope_before_kvcache
        for block in network.blocks:
            assert isinstance(block.self_attn, OptimizedSelfAttention)
            assert block.self_attn.attention_backend == 'sage'

    def forward(self, parent_x, child_x, parent_timestep, child_timestep,
                cache, parent_rope, child_rope, child_plucker, parent_index):
        n = self.network
        assert parent_x.shape == child_x.shape
        p, pe, ph = prepare_hidden(n, parent_x, parent_timestep)
        c, ce, ch = prepare_hidden(n, child_x, child_timestep)
        child_camera = camera_embedding(n, child_plucker)
        length = p.shape[-2]
        batch_shape = p.shape[:-2]
        for layer, block in enumerate(n.blocks):
            bc = cache[layer]
            assert bc.self_attn._curr_chunk_idx == parent_index
            if not self.batched:
                p = block(x=p, e=pe, cache=bc, rope_freqs=parent_rope)
                bc.after_update(parent_index)
                bc.before_update(parent_index + 1)
                block.prepare_camera_cache(child_camera, bc)
                c = block(x=c, e=ce, cache=bc, rope_freqs=child_rope)
                continue

            pm = (block.modulation + pe).chunk(6, dim=-2)
            cm = (block.modulation + ce).chunk(6, dim=-2)
            pin = block.norm1(p) * (1 + pm[1]) + pm[0]
            cin = block.norm1(c) * (1 + cm[1]) + cm[0]
            projected = _rowwise_fp8_linear(block.self_attn.fused_qkv, torch.cat([pin, cin], dim=-2))
            pp, cp = projected.split(length, dim=-2)
            pqkv = qkv_from_projection(block.self_attn, pp, length, parent_rope)
            cqkv = qkv_from_projection(block.self_attn, cp, length, child_rope)

            # The parent attention kernel finishes its reads on this ordered
            # stream before any rolling copy is enqueued for the child.
            py = write_and_attend(block.self_attn, pqkv, bc, batch_shape, length)
            bc.after_update(parent_index)
            bc.before_update(parent_index + 1)
            cy = write_and_attend(block.self_attn, cqkv, bc, batch_shape, length)
            projected_out = _rowwise_fp8_linear(block.self_attn.quantized_output,
                                                torch.cat([py, cy], dim=-2))
            py, cy = projected_out.split(length, dim=-2)
            p = p + py * pm[2]
            c = c + cy * cm[2]

            # Consume the original parent's camera before replacing its
            # address-stable cache buffers with the already supplied child.
            p = (1.0 + bc.camera_scale) * p + bc.camera_shift
            block.prepare_camera_cache(child_camera, bc)
            c = (1.0 + bc.camera_scale) * c + bc.camera_shift
            p = p + block.cross_attn(block.norm3(p), kv_cache=bc.cross_attn)
            c = c + block.cross_attn(block.norm3(c), kv_cache=bc.cross_attn)
            pin = block.norm2(p) * (1 + pm[4]) + pm[3]
            cin = block.norm2(c) * (1 + cm[4]) + cm[3]
            py, cy = block.ffn(torch.cat([pin, cin], dim=-2)).split(length, dim=-2)
            p = p + py * pm[5]
            c = c + cy * cm[5]
        # The parent flow is returned only to diagnose equivalence here.
        # This version deliberately retains the complete parent computation.
        return n.head(p, ph), n.head(c, ch)


def serial_pair(network, parent_x, child_x, parent_timestep, child_timestep,
                cache, parent_rope, child_rope, child_plucker, parent_index):
    """Same inputs and hooks, with the full parent completed first."""
    p = network(x=parent_x, timesteps=parent_timestep, cache=cache,
                rope_freqs=parent_rope, current_chunk_idx=parent_index, eager_mode=False)
    cache.after_update(parent_index)
    cache.before_update(parent_index + 1)
    raw = getattr(network, '_orig_mod', network)
    raw.prepare_camera_cache(child_plucker, cache)
    c = network(x=child_x, timesteps=child_timestep, cache=cache,
                rope_freqs=child_rope, current_chunk_idx=parent_index + 1, eager_mode=False)
    return p, c
