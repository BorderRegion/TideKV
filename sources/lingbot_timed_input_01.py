"""Independent wallclock pose arrivals; inference sees only delivered controls."""
import math
import threading
import time


DEFAULT_TIMELINE = ((0.0, 0.0), (.5, .12), (1.0, .24),
                    (1.5, .12), (2.0, -.12), (2.5, 0.0))


class TimedPoseInputs:
    def __init__(self, timeline=DEFAULT_TIMELINE):
        self._timeline = tuple((float(t), float(yaw)) for t, yaw in timeline)
        if (not self._timeline or self._timeline[0][0] != 0 or
                any(not math.isfinite(v) for pair in self._timeline for v in pair) or
                any(a[0] >= b[0] for a, b in zip(self._timeline, self._timeline[1:]))):
            raise ValueError('Finite, increasing arrival times beginning at zero required')
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._events = []
        self._thread = None
        self.started_ns = None
        self._closed = False
        self._error = None

    def start(self):
        if self.started_ns is not None:
            raise RuntimeError('Input source is single use')
        self.started_ns = time.monotonic_ns()
        self._deliver(0)
        self._thread = threading.Thread(target=self._run, name='timed-pose-inputs', daemon=True)
        self._thread.start()
        return self

    def _deliver(self, index):
        offset, yaw = self._timeline[index]
        scheduled = self.started_ns + round(offset * 1e9)
        with self._lock:
            arrived = time.monotonic_ns()
            if self._closed or index != len(self._events) or arrived < scheduled:
                raise RuntimeError('Invalid early, reordered or closed input delivery')
            self._events.append(dict(input_id=index, yaw_radians=yaw,
                                     scheduled_ns=scheduled, arrived_ns=arrived))

    def _run(self):
        try:
            for i, (offset, _) in enumerate(self._timeline[1:], 1):
                due = self.started_ns + round(offset * 1e9)
                while True:
                    remaining = (due - time.monotonic_ns()) / 1e9
                    if remaining <= 0:
                        break
                    if self._stop.wait(remaining):
                        return
                if self._stop.is_set():
                    return
                self._deliver(i)
        except BaseException as error:
            self._error = error

    def sample(self):
        with self._lock:
            if self._error is not None:
                raise RuntimeError('Input source failed') from self._error
            if self._closed or not self._events:
                raise RuntimeError('Input source is not active')
            # Return a value copy: neither future controls nor mutable input history
            # are exposed to the model. Timestamp the actual sampling operation.
            return dict(self._events[-1], admitted_ns=time.monotonic_ns())

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise RuntimeError('Input source did not stop')
        with self._lock:
            self._closed = True
            events = [dict(e) for e in self._events]
        if self._error is not None:
            raise RuntimeError('Input source failed') from self._error
        return events


def readiness_responses(events, chunks, budget_ms=200):
    """Report host readiness of exactly conditioned outputs, never visual success."""
    rows = []
    for event in events:
        if event['input_id'] == 0:
            continue  # Initial state is not an action change.
        matching = [c for c in chunks if c.get('input', {}).get('input_id') == event['input_id']]
        first = min(matching, key=lambda c: c['released_ns']) if matching else None
        latency = (first['released_ns'] - event['arrived_ns']) / 1e6 if first else None
        scheduled_latency = (first['released_ns'] - event['scheduled_ns']) / 1e6 if first else None
        rows.append(dict(input_id=event['input_id'], first_block=first['index'] if first else None,
                         arrival_to_conditioned_host_frame_ms=latency,
                         scheduled_to_conditioned_host_frame_ms=scheduled_latency,
                         input_dispatch_lag_ms=(event['arrived_ns']-event['scheduled_ns'])/1e6,
                         missing_conditioned_output=first is None,
                         arrival_budget_exceeded=first is None or latency > budget_ms,
                         scheduled_budget_exceeded=first is None or scheduled_latency > budget_ms,
                         visual_response_verified=False, actual_display_measured=False))
    return rows


def check():
    # A real independent thread must deliver while the simulated model does not sample.
    source = TimedPoseInputs(((0, 0), (.02, .1), (.04, -.1))).start()
    first = source.sample()
    first['yaw_radians'] = 999
    source._thread.join(timeout=2)
    assert not source._thread.is_alive()
    latest = source.sample()
    events = source.close()
    assert [e['input_id'] for e in events] == [0, 1, 2]
    assert [e['yaw_radians'] for e in events] == [0, .1, -.1]
    assert all(e['arrived_ns'] >= e['scheduled_ns'] for e in events)
    assert latest['input_id'] == 2 and latest['admitted_ns'] >= latest['arrived_ns']
    for call in [source.start, source.sample]:
        try:
            call()
        except RuntimeError:
            pass
        else:
            raise AssertionError('Closed source reused')
    chunks = [dict(index=0, input=latest, released_ns=events[2]['arrived_ns']+210_000_000)]
    responses = readiness_responses(events, chunks)
    assert responses[0]['missing_conditioned_output'] and responses[0]['arrival_budget_exceeded']
    assert responses[1]['arrival_to_conditioned_host_frame_ms'] == 210
    assert responses[1]['arrival_budget_exceeded'] and not responses[1]['visual_response_verified']
    # Cancel a long future input without waiting for its planned arrival.
    source = TimedPoseInputs(((0, 0), (60, .1))).start()
    assert len(source.close()) == 1
    for bad in [(), ((1, 0),), ((0, 0), (0, .1)), ((0, float('nan')), )]:
        try:
            TimedPoseInputs(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid input schedule accepted')
    print('Timed input checks passed: independent arrival, causal sampling, missed input, shutdown')


if __name__ == '__main__':
    check()
