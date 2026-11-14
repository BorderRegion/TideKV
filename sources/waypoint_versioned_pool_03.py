"""Bounded, single-stream clean-KV maintenance for the pinned Waypoint runtime.

The canonical ring is shared. A task owns only its intermediate activations,
correction tails, written flags and old slots overwritten while it is pending.
No whole-history snapshot, future control prediction or partial publication.
"""
from dataclasses import dataclass, field

import torch
from tensordict import TensorDict
from world_engine.world_engine import COMPILE_OPTIONS


def slot_for(layer, frame):
    return ((frame + layer.pinned_dilation - 1) // layer.pinned_dilation) % layer.num_buckets


def slot_view(layer, slot):
    return layer.kv[:, :, :, slot * layer.tpf:(slot + 1) * layer.tpf]


@torch.compile(fullgraph=True, dynamic=False, options=COMPILE_OPTIONS)
def prepare(model, clean, ctx):
    # Never borrow model._t_pos_1f: generation overwrites it on every call.
    count = model.config.tokens_per_frame
    pos = TensorDict({
        'f_pos': ctx['frame_idx'][0, 0].expand(1, count),
        't_pos': ctx['frame_timestamp'][0, 0].expand(1, count),
        'y_pos': model._y_pos_1f[None],
        'x_pos': model._x_pos_1f[None],
    }, batch_size=[1, count])
    cond = model.denoise_step_emb(clean.new_zeros(clean.shape[:2]))
    ctrl = model.ctrl_emb(ctx['mouse'], ctx['button'], ctx['scroll'])
    b, n, c, h, w = clean.shape
    ph, pw = model.patch
    x = model.patchify(clean.reshape(b * n, c, h, w))
    x = x.view(b, n, model.unpatchify.in_features, h // ph, w // pw)
    x = x.permute(0, 1, 3, 4, 2).reshape(b, -1, model.unpatchify.in_features)
    return x, cond, ctrl, model.transformer.rope_angles(pos)


@torch.compile(fullgraph=True, dynamic=False, options=COMPILE_OPTIONS)
def segment(model, cache, start, x, v, pos, cond, ctx, rope):
    # Frozen writes the same disposable self-attention tail, without publishing.
    cache.set_frozen(True)
    for i in range(start, start + 6):
        x, v = model.transformer.blocks[i](x, pos, rope, cond, ctx, v, kv_cache=cache)
    # Readout is unused by clean-cache maintenance, as in the official cache pass.
    return x, v


def owned_copy(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(owned_copy(v) for v in value)
    if isinstance(value, dict):
        return {k: owned_copy(v) for k, v in value.items()}
    return value


def tensor_bytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(v) for v in value)
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    return 0


@dataclass
class Task:
    lease: tuple
    frame: int
    not_before: int
    deadline: int
    clean: object
    inputs: dict
    written: list
    x: object = None
    v: object = None
    cond: object = None
    ctx: object = None
    pos: object = None
    rope: object = None
    next_part: int = 0
    old: dict = field(default_factory=dict)
    corrections: dict = field(default_factory=dict)


class VersionedPool:
    def __init__(self, engine, max_span=4):
        self.engine, self.cache, self.model = engine, engine.kv_cache, engine.model
        assert len(self.cache.layers) == 24 and max_span == 4
        self.max_span = max_span
        self.stream = torch.cuda.current_stream().cuda_stream
        self.addresses = [l.kv.data_ptr() for l in self.cache.layers]
        self.epoch = 0
        self.sequence = 0
        self.task = None
        self.latest = -1
        self.owners = [[-1] * l.num_buckets for l in self.cache.layers]
        self.max_owned_bytes = 0
        self.max_scratch_bytes = 0
        self.max_old_slots = 0
        self.events = []

    def check(self):
        if torch.cuda.current_stream().cuda_stream != self.stream:
            raise RuntimeError('Pool requires its original single CUDA stream')
        if [l.kv.data_ptr() for l in self.cache.layers] != self.addresses:
            raise RuntimeError('Canonical cache storage changed')

    def require(self, lease):
        self.check()
        if self.task is None or self.task.lease != lease or lease[0] != self.epoch:
            raise RuntimeError('Stale, cancelled or foreign task lease')
        return self.task

    def account(self, scratch=()):
        t = self.task
        if t is not None:
            # pos aliases inputs and the immutable model spatial buffers.
            amount = sum(tensor_bytes(getattr(t, k)) for k in
                         ['clean', 'inputs', 'written', 'x', 'v', 'cond', 'ctx', 'rope', 'old', 'corrections'])
            self.max_owned_bytes = max(self.max_owned_bytes, amount)
            self.max_old_slots = max(self.max_old_slots, sum(len(v) for v in t.old.values()))
        self.max_scratch_bytes = max(self.max_scratch_bytes, tensor_bytes(scratch))

    def reset(self):
        self.check()
        self.epoch += 1
        self.task = None
        self.latest = -1
        self.owners = [[-1] * l.num_buckets for l in self.cache.layers]
        self.engine.reset()

    def note_native(self, frame):
        """Register a just-completed ordinary clean pass outside a pending task."""
        self.check()
        if self.task is not None or frame != self.latest + 1:
            raise RuntimeError('Untracked native write or nonsequential frame')
        for j, l in enumerate(self.cache.layers):
            if frame % l.pinned_dilation == 0:
                self.owners[j][slot_for(l, frame)] = frame
        self.latest = frame

    def begin(self, clean, inputs, frame, not_before=None):
        self.check()
        if self.task is not None or frame != self.latest + 1:
            raise RuntimeError('Pool full or nonsequential task')
        not_before = frame + 3 if not_before is None else not_before
        if not frame <= not_before <= frame + self.max_span - 1:
            raise RuntimeError('Publication boundary exceeds bounded lifetime')
        self.sequence += 1
        t = Task((self.epoch, self.sequence), frame, not_before, frame + self.max_span - 1,
                 clean.clone(), owned_copy(inputs), [l.written.clone() for l in self.cache.layers])
        self.task = t
        self.account()
        return t.lease

    def publish_provisional(self, frame):
        """Publish the already-produced final denoising tails for this frame."""
        self.check()
        if frame != self.latest + 1:
            raise RuntimeError('Nonsequential provisional publication')
        t = self.task
        if t is not None and frame > t.deadline:
            raise RuntimeError('Pending task exceeded bounded lifetime; cancel first')
        for j, l in enumerate(self.cache.layers):
            if frame % l.pinned_dilation:
                continue
            slot = slot_for(l, frame)
            if t is not None and j >= 6 * t.next_part:
                old = t.old.setdefault(j, {})
                if slot not in old:
                    old[slot] = slot_view(l, slot).clone()
                if len(old) > self.max_span:
                    raise RuntimeError('Old-slot budget exceeded')
            slot_view(l, slot).copy_(l.kv[:, :, :, l.L:])
            l.written[slot * l.tpf:(slot + 1) * l.tpf].fill_(True)
            self.owners[j][slot] = frame
        self.latest = frame
        self.account()

    def advance(self, lease):
        t = self.require(lease)
        if t.next_part >= 4 or self.latest > t.deadline:
            raise RuntimeError('Completed or expired maintenance task')
        if t.x is None:
            x, cond, ctrl, rope = prepare(self.model, t.clean, t.inputs)
            t.x, t.cond, ctrl, t.rope = owned_copy((x, cond, ctrl, rope))
            count = self.model.config.tokens_per_frame
            t.pos = TensorDict({
                'f_pos': t.inputs['frame_idx'][0, 0].expand(1, count),
                't_pos': t.inputs['frame_timestamp'][0, 0].expand(1, count),
                'y_pos': self.model._y_pos_1f[None],
                'x_pos': self.model._x_pos_1f[None],
            }, batch_size=[1, count])
            t.ctx = {'ctrl_emb': ctrl, 'prompt_emb': t.inputs.get('prompt_emb'),
                     'prompt_pad_mask': t.inputs.get('prompt_pad_mask')}
            t.clean = None
        start = t.next_part * 6
        scratch = {}
        was_frozen = self.cache._is_frozen
        try:
            for j in range(start, start + 6):
                l = self.cache.layers[j]
                old = t.old.get(j, {})
                current = {s: slot_view(l, s).clone() for s in old}
                scratch[j] = dict(slots=current, written=l.written.clone(),
                                  mask=l._mask_written.clone(), tail=l.kv[:, :, :, l.L:].clone())
                for s, saved in old.items():
                    slot_view(l, s).copy_(saved)
                l.written.copy_(t.written[j])
            self.account(scratch)
            x, v = segment(self.model, self.cache, start, t.x, t.v, t.pos, t.cond, t.ctx, t.rope)
            t.x, t.v = x.clone(), v.clone()
            for j in range(start, start + 6):
                l = self.cache.layers[j]
                t.corrections[j] = l.kv[:, :, :, l.L:].clone()
        finally:
            for j, saved in scratch.items():
                l = self.cache.layers[j]
                for s, value in saved['slots'].items():
                    slot_view(l, s).copy_(value)
                l.written.copy_(saved['written'])
                l._mask_written.copy_(saved['mask'])
                l.kv[:, :, :, l.L:].copy_(saved['tail'])
            self.cache.set_frozen(was_frozen)
        for j in range(start, start + 6):
            t.old.pop(j, None)
            t.written[j] = None
        t.next_part += 1
        if t.next_part == 4:
            t.x = t.v = t.cond = t.ctx = t.pos = t.rope = None
        self.account()

    def commit(self, lease, frame):
        t = self.require(lease)
        if t.next_part != 4:
            raise RuntimeError('Cannot publish incomplete corrections')
        if frame != self.latest or not t.not_before <= frame <= t.deadline:
            raise RuntimeError('Outside the agreed publication boundary')
        targets = [(j, l, slot_for(l, t.frame)) for j, l in enumerate(self.cache.layers)
                   if t.frame % l.pinned_dilation == 0]
        # All guards precede all mutations: an old task cannot overwrite a new owner.
        if any(self.owners[j][s] != t.frame for j, _, s in targets):
            raise RuntimeError('Correction slot was superseded by a newer version')
        for j, l, s in targets:
            slot_view(l, s).copy_(t.corrections[j])
        self.events.append(dict(event='commit', parent=t.frame, at=frame, epoch=self.epoch))
        self.task = None

    def cancel(self, lease):
        t = self.require(lease)
        self.events.append(dict(event='cancel', parent=t.frame, at=self.latest, epoch=self.epoch))
        self.task = None
