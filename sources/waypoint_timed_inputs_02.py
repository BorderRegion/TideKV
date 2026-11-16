"""Independent 30/120 Hz arrivals with identical total mouse motion."""
import threading
import time


class TimedControls:
    def __init__(self, hz):
        assert hz in (30, 120)
        self.hz = hz
        self.lock = threading.Lock()
        self.events = []
        self.pending = []
        self.buttons = []
        self.origin_ns = time.perf_counter_ns()
        self.first = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        assert self.first.wait(2)

    def _run(self):
        old = []
        for tick in range(8 * self.hz + 1):
            target = self.origin_ns + round(tick / self.hz * 1e9)
            delay = (target - time.perf_counter_ns()) / 1e9
            if delay > 0:
                time.sleep(delay)
            t = tick / self.hz
            buttons = [87] if 1 <= t < 2 else []
            dx = 120.0 / self.hz if 3 <= t < 4.5 else -120.0 / self.hz if 4.5 <= t < 6 else 0.0
            kind = ('initial' if tick == 0 else 'eof' if tick == 8 * self.hz
                    else 'mouse_stop' if tick == 6 * self.hz
                    else 'mouse_delta' if dx else 'keyboard_change')
            if tick in (0, 6 * self.hz, 8 * self.hz) or buttons != old or dx:
                with self.lock:
                    e = dict(id=len(self.events), scheduled_ns=target,
                             arrived_ns=time.perf_counter_ns(), buttons=buttons.copy(),
                             mouse_dx=dx, mouse_dy=0.0, tick=tick, kind=kind)
                    self.events.append(e)
                    self.pending.append(e)
                    self.buttons = buttons.copy()
                self.first.set()
            old = buttons

    def admit(self):
        with self.lock:
            now = time.perf_counter_ns()
            events, self.pending = self.pending, []
            return dict(admitted_ns=now, buttons=self.buttons.copy(),
                        mouse_dx=sum(e['mouse_dx'] for e in events), mouse_dy=0.0,
                        consumed_ids=[e['id'] for e in events],
                        latest_id=self.events[-1]['id'] if self.events else -1)

    def finish(self):
        self.thread.join(timeout=10)
        assert not self.thread.is_alive()
        return self.events.copy()
