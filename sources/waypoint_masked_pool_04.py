"""Elide only task-history slots that the parent's attention mask excludes.

All model/segment/commit computation is inherited unchanged from pool03.
Global layers with a non-write parent must keep their ceil-bucket backup.
"""
from waypoint_versioned_pool_03 import VersionedPool, slot_for, slot_view


class MaskedVersionedPool(VersionedPool):
    def __init__(self, engine, max_span=4):
        super().__init__(engine, max_span)
        self.elided_slot_copies = 0
        self.elided_slot_bytes = 0

    def reset(self):
        super().reset()
        self.elided_slot_copies = 0
        self.elided_slot_bytes = 0

    def publish_provisional(self, frame):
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
                # upsert masks precisely this slot when parent is a write step.
                # The current frame's own KV is read from the disposable tail.
                excluded = (t.frame % l.pinned_dilation == 0 and slot == slot_for(l, t.frame))
                if excluded:
                    self.elided_slot_copies += 1
                    v = slot_view(l, slot)
                    self.elided_slot_bytes += v.numel() * v.element_size()
                else:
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
