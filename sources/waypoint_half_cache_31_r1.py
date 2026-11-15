"""Use the official model forward with a temporary first-12-layer view.

The full module list is restored before generation. Parameters and source files
are unchanged; no separately reconstructed conditioning/position path is used.
"""
import torch
from waypoint_versioned_pool_03 import slot_for, slot_view


def ordinary_half(engine, pool, clean, inputs, frame):
    pool.check()
    if pool.task is not None or frame != pool.latest + 1 or frame % 4:
        raise RuntimeError('Ordinary half maintenance requires an idle P4 parent')
    transformer = engine.model.transformer
    original = transformer.blocks
    if len(original) != 24:
        raise RuntimeError('Expected the complete official transformer before truncation')
    try:
        transformer.blocks = torch.nn.ModuleList(list(original)[:12])
        engine._cache_pass(clean, inputs, engine.kv_cache)
    finally:
        transformer.blocks = original
    for layer in engine.kv_cache.layers[12:]:
        if frame % layer.pinned_dilation == 0:
            slot = slot_for(layer, frame)
            slot_view(layer, slot).copy_(layer.kv[:, :, :, layer.L:])
            layer.written[slot * layer.tpf:(slot + 1) * layer.tpf].fill_(True)
    pool.note_native(frame)
