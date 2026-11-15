"""Causal P8 admission and one CPU-batch publication slot; no input lookahead."""
from fractions import Fraction
import threading
import time

GENERATION_NS = 63_000_000
FULL_NS = 19_000_000
PROVISIONAL_NS = 300_000
BOOK_NS = 100_000
RELEASE_GUARD_NS = 500_000


def tick_ns(frame):
    return round(Fraction(frame * 10**9, 60))


def deadline_ns(origin, j):
    return origin + tick_ns(4 * (j + 1))


def cost_ns(j):
    return GENERATION_NS + BOOK_NS + (FULL_NS if (137 + j) % 8 == 0 else PROVISIONAL_NS)


def target_ns(origin, j, policy):
    if policy == 'paced':
        return origin + 500_000 + tick_ns(4 * j)
    if policy != 'calendar' or j < 0:
        raise ValueError((policy, j))
    # Eight known maintenance positions suffice: each later period adds slack.
    charged = 0
    latest = None
    for ahead in range(8):
        candidate = deadline_ns(origin, j + ahead) - GENERATION_NS - charged
        latest = candidate if latest is None else min(latest, candidate)
        charged += cost_ns(j + ahead)
    return latest


def release_ns(origin, j):
    # After the previous last tick in BOTH already-fixed clock offsets.
    # Before the current first tick at phase0; no extra display deadline slack.
    return origin + round(Fraction((8*j + 7) * 10**9, 120)) + RELEASE_GUARD_NS


class OneBatchPublisher:
    """Retain at most one produced CPU batch until its legal publication time.

    Publication is the host trace endpoint, not physical display presentation.
    Payload references are discarded at publication; no GPU operations occur.
    submit() backpressure is charged in the generation worker's actual trace.
    """
    def __init__(self):
        self.condition = threading.Condition()
        self.pending = None
        self.closed = False
        self.records = []
        self.peak_pending = 0
        self.error = None
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def wait_empty(self):
        with self.condition:
            while self.pending is not None and not self.error:
                self.condition.wait()
            if self.error:
                raise RuntimeError(self.error)

    def submit(self, index, payload, ready_ns, earliest_ns):
        begin = time.perf_counter_ns()
        with self.condition:
            while self.pending is not None and not self.error:
                self.condition.wait()
            if self.error:
                raise RuntimeError(self.error)
            if self.closed:
                raise RuntimeError('Publisher closed')
            record = dict(index=index, ready_ns=ready_ns, earliest_ns=earliest_ns,
                          submit_begin_ns=begin, submitted_ns=time.perf_counter_ns())
            self.pending = (payload, record)
            self.peak_pending = max(self.peak_pending, 1)
            self.condition.notify_all()
        return record

    def _run(self):
        try:
            with self.condition:
                while True:
                    while self.pending is None and not self.closed:
                        self.condition.wait()
                    if self.pending is None:
                        return
                    record = self.pending[1]
                    delay = (record['earliest_ns'] - time.perf_counter_ns()) / 1e9
                    if delay > 0:
                        self.condition.wait(timeout=delay)
                        continue
                    record['published_ns'] = time.perf_counter_ns()
                    self.records.append(record)
                    self.pending = None
                    self.condition.notify_all()
        except BaseException as exc:
            with self.condition:
                self.error = repr(exc)
                self.condition.notify_all()

    def finish(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.worker.join(timeout=2)
        if self.worker.is_alive() or self.error:
            raise RuntimeError(self.error or 'Publisher did not drain')
        return self.records
