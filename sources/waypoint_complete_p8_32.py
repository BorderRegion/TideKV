"""Complete every layer every eight blocks, with existing publication semantics.

This changes only admission frequency. The inherited pool still has one parent
and a four-block lifetime; no action prediction or new CUDA primitive is added.
"""
from waypoint_continuation_driver_21 import maintain21

ARMS = ('native_P8', 'private_progressive_P8', 'progressive_P8')
BASE = dict(native_P8='native_P4',
            private_progressive_P8='private_progressive_P4',
            progressive_P8='progressive_P4')


def maintain32(engine, pool, arm, clean, ctx, frame, on_segment=None):
    if arm not in BASE:
        raise ValueError('Unknown complete P8 policy')
    if frame % 8 >= 4:
        if pool.task is not None:
            raise RuntimeError('P8 task must drain by parent plus three')
        pool.publish_provisional(frame)
        return dict(clean_units=0, started=False, completed=False)
    return maintain21(engine, pool, BASE[arm], clean, ctx, frame,
                      on_segment=on_segment)
