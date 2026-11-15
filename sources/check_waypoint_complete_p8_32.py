"""CPU schedule qualification; numerical correctness still requires GPU checks."""
import hashlib
import json
from pathlib import Path

from check_waypoint_continuation_driver_21 import Engine, Pool
from waypoint_complete_p8_32 import ARMS, maintain32


def main():
    parents = list(range(168, 377, 8))
    results = []
    for arm in ARMS:
        pool, engine = Pool(arm), Engine()
        pool.latest = 160
        rows = [maintain32(engine, pool, arm, None, None, i)
                for i in range(161, 380)]
        assert pool.task is None and pool.latest == 379
        assert [161+i for i, row in enumerate(rows) if row['started']] == parents
        assert sum(row['clean_units'] for row in rows) == 108
        if arm == 'native_P8':
            assert engine.full_clean_calls == 27 and not pool.parts
            assert pool.events == [('native', p) for p in parents]
            expected_completions = parents
        else:
            assert engine.full_clean_calls == 0 and len(pool.parts) == 108
            expected_parts = [(p, k, p-1 if arm == 'private_progressive_P8' else p+k)
                              for p in parents for k in range(4)]
            assert pool.parts == expected_parts
            assert pool.events == [('group', p, p+k, k)
                                   for p in parents for k in range(4)]
            expected_completions = [p+3 for p in parents]
        assert [161+i for i, row in enumerate(rows) if row['completed']] == expected_completions
        results.append(dict(arm=arm, blocks=219, maintenance_groups=108,
                            full_refreshes=27, tasks_drained=True))
    rejected = []
    try:
        maintain32(None, None, 'unknown', None, None, 168)
    except ValueError:
        rejected.append('unknown_policy')
    pool, engine = Pool('progressive_P8'), Engine()
    pool.latest = 167
    maintain32(engine, pool, 'progressive_P8', None, None, 168)
    try:
        maintain32(engine, pool, 'progressive_P8', None, None, 172)
    except RuntimeError:
        rejected.append('undrained_task_at_inactive_phase')
    assert len(rejected) == 2
    print(json.dumps(dict(status='passed_complete_P8_schedule32', arms=results,
        rejected_guards=rejected,
        source_sha256=hashlib.sha256(Path(__file__).with_name('waypoint_complete_p8_32.py').read_bytes()).hexdigest(),
        scope='CPU routing and full-coverage work equality only; no GPU execution, Q, FPS or realtime inference.'), indent=2))


if __name__ == '__main__':
    main()
