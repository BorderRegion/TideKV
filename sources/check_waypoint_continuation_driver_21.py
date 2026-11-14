"""Standard-library schedule audit, independent of tensor/model qualification."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from waypoint_continuation_driver_21 import ARMS, maintain21


class Pool:
    def __init__(self, arm):
        self.arm, self.latest, self.task = arm, 136, None
        self.sequence = 0
        self.events, self.parts = [], []

    def note_native(self, frame):
        assert self.task is None and frame == self.latest + 1
        self.latest = frame
        self.events.append(('native', frame))

    def publish_provisional(self, frame):
        assert frame == self.latest + 1
        if self.task is not None:
            assert frame <= self.task.frame + 3
        self.latest = frame

    def begin(self, clean, ctx, frame):
        assert self.task is None and frame == self.latest + 1
        self.sequence += 1
        self.task = SimpleNamespace(frame=frame, lease=(1, self.sequence), next_part=0, retired=0)
        return self.task.lease

    def advance(self, lease):
        t = self.task
        assert t is not None and t.lease == lease and t.next_part < 4
        self.parts.append((t.frame, t.next_part, self.latest))
        t.next_part += 1

    def commit(self, lease, frame):
        t = self.task
        assert t.lease == lease and t.next_part == 4 and frame == self.latest == t.frame + 3
        self.events.append(('atomic', t.frame, frame))
        self.task = None

    def retire_group(self, lease, frame, part):
        t = self.task
        assert t.lease == lease and t.next_part > part and t.retired == part
        assert frame == self.latest == t.frame + part
        self.events.append(('group', t.frame, frame, part))
        t.retired += 1
        if t.retired == 4:
            self.task = None


class Engine:
    kv_cache = None
    def __init__(self):
        self.full_clean_calls = 0
    def _cache_pass(self, *args):
        self.full_clean_calls += 1


def main():
    parents = list(range(140, 377, 4))
    records = []
    for arm in ARMS:
        pool, engine = Pool(arm), Engine()
        rows = [maintain21(engine, pool, arm, None, None, i) for i in range(137, 380)]
        assert len(rows) == 243 and pool.latest == 379 and pool.task is None
        assert sum(x['clean_units'] for x in rows) == 240
        assert [137 + i for i, x in enumerate(rows) if x['started']] == parents
        if arm == 'native_P4':
            assert engine.full_clean_calls == 60 and not pool.parts
        else:
            assert engine.full_clean_calls == 0 and len(pool.parts) == 240
            for parent, part, latest in pool.parts:
                assert latest == (parent - 1 if arm == 'private_progressive_P4' else parent + part)
            if arm == 'atomic_P4':
                assert pool.events == [('atomic', p, p + 3) for p in parents]
            else:
                assert pool.events == [('group', p, p + k, k) for p in parents for k in range(4)]
        records.append(dict(arm=arm, blocks=243, full_maintenance_equivalents=60,
                            clean_units=240, events=len(pool.events), tasks_drained=True))
    try:
        maintain21(None, None, 'unknown', None, None, 137)
    except ValueError:
        pass
    else:
        raise AssertionError('Unknown policy accepted')
    print(json.dumps(dict(status='passed_continuation_schedule21', arms=records,
        source_sha256=hashlib.sha256(Path(__file__).with_name('waypoint_continuation_driver_21.py').read_bytes()).hexdigest(),
        scope='Scheduling only; GPU numerical and lifecycle evidence comes from20 and the frozen21 qualification.'), indent=2))


if __name__ == '__main__':
    main()
