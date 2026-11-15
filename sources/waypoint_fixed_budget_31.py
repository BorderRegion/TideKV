"""Fixed policies: work omission, layer selection and execution kept distinct."""
from waypoint_continuation_driver_21 import maintain21

ARMS = ('full_P4', 'full_P8', 'half_immediate_P4', 'half_progressive_P4')


def maintain31(engine, pool, arm, clean, ctx, frame, half_fn=None):
    if arm not in ARMS:
        raise ValueError('Unknown fixed-budget arm')
    if arm == 'full_P4':
        return maintain21(engine, pool, 'progressive_P4', clean, ctx, frame)
    if arm == 'full_P8':
        if frame % 8 == 0:
            engine._cache_pass(clean, ctx, engine.kv_cache)
            pool.note_native(frame)
            return dict(clean_units=4, started=True, completed=True)
        pool.publish_provisional(frame)
        return dict(clean_units=0, started=False, completed=False)
    if arm == 'half_immediate_P4':
        if frame % 4 == 0:
            if half_fn is None:
                from waypoint_half_cache_31 import ordinary_half
                half_fn = ordinary_half
            half_fn(engine, pool, clean, ctx, frame)
            return dict(clean_units=2, started=True, completed=True)
        pool.publish_provisional(frame)
        return dict(clean_units=0, started=False, completed=False)
    row = maintain21(engine, pool, 'progressive_P4', clean, ctx, frame)
    if frame % 4 == 1 and pool.task is not None:
        t = pool.task
        if t.frame != frame - 1 or t.next_part != 2 or t.retired_parts != 2 or t.corrections:
            raise RuntimeError('Cancellation must follow exactly two retired groups')
        pool.cancel(t.lease)
        row['completed'] = True
    return row
