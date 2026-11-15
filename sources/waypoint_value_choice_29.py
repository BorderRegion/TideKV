"""The only intervention: keep or cancel the unpublished half of parent164."""
from waypoint_continuation_driver_21 import maintain21


def decide29(pool, action, frame):
    if action not in ('F', 'S'):
        raise ValueError('Unknown maintenance action')
    t = pool.task
    if (frame != 165 or pool.latest != 165 or t is None or t.frame != 164
            or t.next_part != 2 or t.retired_parts != 2 or t.corrections):
        raise RuntimeError('Decision requires exactly two published parent164 groups')
    if action == 'S':
        pool.cancel(t.lease)


def step29(engine, pool, clean, ctx, frame, on_segment=None):
    return maintain21(engine, pool, 'progressive_P4', clean, ctx, frame, on_segment)
