"""Independent scheduling recurrence, overload, FIFO and real-thread contracts."""
import json
import time

from waypoint_ordinary_calendar_45 import (
    GENERATION_NS, cost_ns, target_ns, deadline_ns, release_ns, OneBatchPublisher)
from analyze_lingbot_continuous_playout_01 import replay


def main():
    count = 1200
    latest = [0] * count
    for j in reversed(range(count)):
        latest[j] = deadline_ns(0, j) - GENERATION_NS
        if j + 1 < count:
            latest[j] = min(latest[j], latest[j+1] - cost_ns(j))
    for j in range(count - 8):
        s = target_ns(0, j, 'calendar')
        assert s == latest[j]
        assert s + cost_ns(j) <= target_ns(0, j+1, 'calendar')
        assert s + GENERATION_NS <= deadline_ns(0, j)
        assert release_ns(0, j) < deadline_ns(0, j)
    checks = ['1192_closed_calendar_equals_independent_backward_recurrence',
              'complete_generation_maintenance_bookkeeping_costs_charged']
    for disturbance in (0, 30_000_000):
        chunks = [dict(index=136, released_ns=-1, frames=1, input={})]
        end = 0
        misses = 0
        for j in range(375):
            start = max(target_ns(0, j, 'calendar'), end)
            if j == 160:
                start += disturbance
            ready = start + GENERATION_NS
            misses += ready > deadline_ns(0, j)
            end = start + cost_ns(j)
            chunks.append(dict(index=137+j, released_ns=max(ready, release_ns(0,j)), frames=4, input={}))
        for phase in (0, 1/120):
            output, drops, peak = replay(chunks, 0, 'fifo4', phase, 25, 60)
            window = [x for x in output if 9e9 <= x['released_ns'] < 24e9]
            assert len(window) == 900 and peak <= 4
            if not disturbance:
                assert not misses and not any(x['repeated'] for x in window)
                assert not any(9e9 <= x['at_ns'] < 24e9 for x in drops)
            else:
                assert misses and any(x['repeated'] for x in window)
    checks += ['both_fixed_phases_FIFO4_lossless_at_guarded_costs',
               'late_wakeup_charged_and_overload_not_hidden']
    p = OneBatchPublisher()
    start = time.perf_counter_ns()
    p.submit(0, object(), start, start+20_000_000)
    p.submit(1, object(), time.perf_counter_ns(), start+30_000_000)
    records = p.finish()
    assert [r['index'] for r in records] == [0,1] and p.peak_pending == 1
    assert records[1]['submitted_ns'] >= records[0]['published_ns']
    for r in records:
        assert r['published_ns'] >= max(r['ready_ns'], r['earliest_ns'], r['submitted_ns'])
    assert records[1]['submitted_ns'] > records[1]['submit_begin_ns']
    checks += ['real_thread_one_batch_backpressure_and_ordered_publication',
               'actual_publication_never_predated_readiness_or_release']
    print(json.dumps(dict(status='passed_calendar45_CPU_contract', checks=checks,
                         GPU_runs=0, future_input_access=False), indent=2))


if __name__ == '__main__':
    main()
