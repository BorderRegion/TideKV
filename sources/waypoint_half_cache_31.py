"""Ordinary fused first-12-layer maintenance, without a pending ROB task."""
import torch
from tensordict import TensorDict
from world_engine.world_engine import COMPILE_OPTIONS
from waypoint_versioned_pool_03 import slot_for, slot_view


@torch.compile(fullgraph=True, dynamic=False, options=COMPILE_OPTIONS)
def half_pass(model, clean, inputs, cache):
    count = model.config.tokens_per_frame
    pos = TensorDict({
        'f_pos': inputs['frame_idx'][0, 0].expand(1, count),
        't_pos': inputs['frame_timestamp'][0, 0].expand(1, count),
        'y_pos': model._y_pos_1f[None], 'x_pos': model._x_pos_1f[None],
    }, batch_size=[1, count])
    cond = model.denoise_step_emb(clean.new_zeros(clean.shape[:2]))
    ctrl = model.ctrl_emb(inputs['mouse'], inputs['button'], inputs['scroll'])
    b, n, c, h, w = clean.shape
    ph, pw = model.patch
    x = model.patchify(clean.reshape(b * n, c, h, w))
    x = x.view(b, n, model.unpatchify.in_features, h // ph, w // pw)
    x = x.permute(0, 1, 3, 4, 2).reshape(b, -1, model.unpatchify.in_features)
    ctx = {'ctrl_emb': ctrl, 'prompt_emb': inputs.get('prompt_emb'),
           'prompt_pad_mask': inputs.get('prompt_pad_mask')}
    rope = model.transformer.rope_angles(pos)
    cache.set_frozen(False)
    v = None
    for j in range(12):
        x, v = model.transformer.blocks[j](x, pos, rope, cond, ctx, v, kv_cache=cache)


def ordinary_half(engine, pool, clean, inputs, frame):
    pool.check()
    if pool.task is not None or frame != pool.latest + 1 or frame % 4:
        raise RuntimeError('Ordinary half maintenance requires an idle P4 parent')
    half_pass(engine.model, clean, inputs, engine.kv_cache)
    # The first 12 layers have already published their clean values normally.
    # Remaining layers publish the provisional values produced by generation.
    for layer in engine.kv_cache.layers[12:]:
        if frame % layer.pinned_dilation == 0:
            slot = slot_for(layer, frame)
            slot_view(layer, slot).copy_(layer.kv[:, :, :, layer.L:])
            layer.written[slot * layer.tpf:(slot + 1) * layer.tpf].fill_(True)
    pool.note_native(frame)
