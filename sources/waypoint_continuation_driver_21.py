"""Fixed P4 schedules; callers supply the current control, never future actions."""

ARMS = ('native_P4', 'atomic_P4', 'private_progressive_P4', 'progressive_P4')


def maintain21(engine, pool, arm, clean, ctx, frame, on_segment=None):
    if arm not in ARMS:
        raise ValueError('Unknown fixed arm')
    if arm == 'native_P4':
        if frame % 4 == 0:
            engine._cache_pass(clean, ctx, engine.kv_cache)
            pool.note_native(frame)
            return dict(clean_units=4, started=True, completed=True)
        pool.publish_provisional(frame)
        return dict(clean_units=0, started=False, completed=False)
    started = frame % 4 == 0
    parts = 0
    if started:
        lease = pool.begin(clean, ctx, frame)
        if arm == 'private_progressive_P4':
            for part in range(4):
                pool.advance(lease)
                parts += 1
                if on_segment is not None:
                    on_segment(pool, part)
    pool.publish_provisional(frame)
    completed = False
    if pool.task is not None:
        lease = pool.task.lease
        parent = pool.task.frame
        if arm != 'private_progressive_P4':
            part = pool.task.next_part
            pool.advance(lease)
            parts += 1
            if on_segment is not None:
                on_segment(pool, part)
        if arm == 'atomic_P4':
            if frame == parent + 3:
                pool.commit(lease, frame)
                completed = True
        else:
            pool.retire_group(lease, frame, frame - parent)
            completed = frame == parent + 3
    return dict(clean_units=parts, started=started, completed=completed)
