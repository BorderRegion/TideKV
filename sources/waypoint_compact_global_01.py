"""Remove unreachable global ring slots without changing the logical horizon.

The pinned official LayerKVCache divides ring frames by pinned_dilation when
calculating num_buckets, so only its first num_buckets frames can be persisted.
This ordinary representation optimization is shared by baseline and ROB.
"""
import torch
from world_engine.model.kv_cache import LayerKVCache


def compact_global_storage(cache):
    changes = []
    for i, old in enumerate(cache.layers):
        if old.pinned_dilation == 1:
            continue
        assert not old.written[:old.L].any().item(), 'compact only before first commit'
        logical_L = old.L
        physical_L = old.num_buckets * old.tpf
        assert physical_L < logical_L
        new = LayerKVCache(old.kv.shape[1], old.kv.shape[2], physical_L,
                           old.kv.shape[-1], old.kv.dtype, old.tpf,
                           old.pinned_dilation).to(old.kv.device)
        # Keep the original bucket count and original frame-index division.
        new.num_buckets = old.num_buckets
        new.logical_L = logical_L
        cache.layers[i] = new
        changes.append(dict(layer=i, logical_frames=logical_L // old.tpf,
                            physical_frames=physical_L // old.tpf,
                            pinned_dilation=new.pinned_dilation,
                            bytes_saved=old.kv.numel() * old.kv.element_size() -
                                        new.kv.numel() * new.kv.element_size()))
    return changes


def expanded_buffer(cache, name, buf):
    """Canonical original layout, for direct comparison with saved original hashes."""
    _, index, field = name.split('.')
    layer = cache.layers[int(index)]
    if not hasattr(layer, 'logical_L'):
        return buf
    target = layer.logical_L + layer.tpf
    if field == 'kv':
        out = buf.new_zeros((*buf.shape[:3], target, buf.shape[-1]))
        out[:, :, :, :layer.L].copy_(buf[:, :, :, :layer.L])
        out[:, :, :, layer.logical_L:].copy_(buf[:, :, :, layer.L:])
    elif field in ['written', '_mask_written']:
        out = buf.new_zeros(target)
        out[:layer.L].copy_(buf[:layer.L])
        out[layer.logical_L:].copy_(buf[layer.L:])
    elif field == 'current_idx':
        out = layer.frame_offsets + layer.logical_L
    elif field == 'frame_offsets':
        out = buf
    else:
        raise AssertionError(name)
    return out
