"""Retire completed clean-KV groups at the existing four generation boundaries.

The inherited single-stream computation and parent history isolation are unchanged.
Publication is deliberately different from pool03's atomic parent+3 commit.
Cancellation keeps the already-visible prefix and discards only private work.
"""
from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_versioned_pool_03 import slot_for, slot_view, tensor_bytes


class ProgressiveVersionedPool(MaskedVersionedPool):
    def __init__(self, engine, max_span=4):
        super().__init__(engine, max_span)
        self.max_correction_bytes = 0
        self.retired_groups = 0

    def reset(self):
        super().reset()
        self.max_correction_bytes = 0
        self.retired_groups = 0

    def account(self, scratch=()):
        super().account(scratch)
        if self.task is not None:
            self.max_correction_bytes = max(
                self.max_correction_bytes, tensor_bytes(self.task.corrections))

    def begin(self, clean, inputs, frame, not_before=None):
        if not_before is not None and not_before != frame:
            raise RuntimeError('Progressive group boundaries start at the parent')
        lease = super().begin(clean, inputs, frame, not_before=frame)
        self.task.retired_parts = 0
        return lease

    def retire_group(self, lease, frame, part):
        t = self.require(lease)
        if type(part) is not int or part != t.retired_parts or not 0 <= part < 4:
            raise RuntimeError('Nonsequential or duplicate group retirement')
        if t.next_part <= part:
            raise RuntimeError('Cannot retire an unfinished group')
        if frame != self.latest or frame != t.frame + part or frame > t.deadline:
            raise RuntimeError('Outside the agreed group boundary')
        group = list(range(6 * part, 6 * (part + 1)))
        # Validate all six copies, including non-writing global layers, before
        # touching any canonical data or releasing any private reference.
        targets = []
        for j in group:
            layer = self.cache.layers[j]
            value = t.corrections.get(j)
            tail = layer.kv[:, :, :, layer.L:]
            if value is None or value.shape != tail.shape or value.dtype != tail.dtype or value.device != tail.device:
                raise RuntimeError('Incomplete or incompatible correction group')
            if t.frame % layer.pinned_dilation == 0:
                slot = slot_for(layer, t.frame)
                if self.owners[j][slot] != t.frame:
                    raise RuntimeError('Correction slot was superseded by a newer version')
                targets.append((j, layer, slot))
        for j, layer, slot in targets:
            slot_view(layer, slot).copy_(t.corrections[j])
        # Copies and later consumers use the same checked CUDA stream. Dropping
        # tensor references here preserves stream-ordered allocator lifetimes.
        for j in group:
            del t.corrections[j]
        t.retired_parts += 1
        self.retired_groups += 1
        self.events.append(dict(event='retire_group', parent=t.frame, at=frame,
                                part=part, written_layers=[j for j, _, _ in targets],
                                epoch=self.epoch))
        if t.retired_parts == 4:
            self.task = None
        self.account()

    def commit(self, lease, frame):
        self.require(lease)
        raise RuntimeError('Progressive tasks require ordered retire_group calls')

    def cancel(self, lease):
        t = self.require(lease)
        self.events.append(dict(event='cancel_remaining', parent=t.frame,
                                at=self.latest, epoch=self.epoch,
                                visible_prefix_groups=t.retired_parts))
        self.task = None
