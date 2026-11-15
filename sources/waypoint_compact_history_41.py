"""Allocate only reachable pinned-history slots; retain all logical KV history.

Shared implementation optimization for ordinary and ROB paths, not a ROB gain.
No runtime packing/gather, eviction, quantization, or action prediction.
"""
from world_engine.model.kv_cache import LayerKVCache


class CompactLayerKVCache(LayerKVCache):
    def __init__(self, B, H, L, Dh, dtype, tokens_per_frame, pinned_dilation=1):
        assert L % (tokens_per_frame*pinned_dilation) == 0
        # Original slots: (L/tpf)/dilation. Allocate exactly those slots and
        # preserve the original temporal write rule. num_buckets stays equal.
        super().__init__(B, H, L//pinned_dilation, Dh, dtype,
            tokens_per_frame, pinned_dilation=1)
        self.pinned_dilation = pinned_dilation


def install_before_first_frame(engine):
    if engine.frame_ts.item() != 0:
        raise RuntimeError('Compaction must precede all model inference')
    changed=[]
    for i, old in enumerate(engine.kv_cache.layers):
        if old.pinned_dilation == 1:
            continue
        if old.written[:old.L].any().item():
            raise RuntimeError('Refuse to replace populated history')
        _, B, H, _, Dh = old.kv.shape
        new=CompactLayerKVCache(B,H,old.L,Dh,old.kv.dtype,old.tpf,
            old.pinned_dilation).to(old.kv.device)
        assert new.num_buckets == old.num_buckets
        changed.append(dict(layer=i,old_capacity=old.capacity,
            new_capacity=new.capacity,num_buckets=new.num_buckets,
            pinned_dilation=new.pinned_dilation))
        engine.kv_cache.layers[i]=new
    return changed
