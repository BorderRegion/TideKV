"""Exercise actual schedules; no tensor correctness or human-Q claim."""
import json
from check_waypoint_value_choice_29 import ChoicePool
from check_waypoint_continuation_driver_21 import Engine
from waypoint_fixed_budget_31 import ARMS, maintain31


def main():
    results = []
    for arm in ARMS:
        p, e = ChoicePool(), Engine()
        ordinary = []
        def half(engine, pool, clean, ctx, frame):
            assert pool.task is None
            ordinary.append(frame)
            pool.note_native(frame)
        rows = [maintain31(e, p, arm, None, None, f, half) for f in range(161, 380)]
        units = sum(r['clean_units'] for r in rows)
        expected = 216 if arm == 'full_P4' else 108
        assert units == expected and p.latest == 379 and p.task is None
        if arm == 'half_progressive_P4':
            assert p.parts == [(f, k, f+k) for f in range(164, 377, 4) for k in [0, 1]]
            assert [x for x in p.events if x[0] == 'cancel'] == [('cancel', f, f+1) for f in range(164, 377, 4)]
        if arm == 'half_immediate_P4':
            assert ordinary == list(range(164, 377, 4)) and not p.parts
        if arm == 'full_P8':
            assert e.full_clean_calls == 27 and not p.parts
        results.append(dict(arm=arm,blocks=219,groups=units,
                            started=sum(r['started'] for r in rows),
                            completed=sum(r['completed'] for r in rows),drained=True))
    try:
        maintain31(None, None, 'invalid', None, None, 161)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid policy accepted')
    print(json.dumps(dict(status='passed_fixed_budget31_schedule',results=results)))


if __name__ == '__main__':
    main()
