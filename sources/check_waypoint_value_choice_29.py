"""Audit actual intervention routing, and reject unsafe decision boundaries."""
import copy
import hashlib
import json
from pathlib import Path
from check_waypoint_continuation_driver_21 import Pool, Engine
from waypoint_value_choice_29 import decide29, step29


class ChoicePool(Pool):
    def __init__(self):
        super().__init__('progressive_P4')
        self.latest = 160

    def begin(self, *args):
        lease = super().begin(*args)
        self.task.retired_parts = 0
        self.task.corrections = {}
        return lease

    def retire_group(self, *args):
        super().retire_group(*args)
        if self.task is not None:
            self.task.retired_parts = self.task.retired

    def cancel(self, lease):
        assert self.task.lease == lease
        self.events.append(('cancel', self.task.frame, self.latest))
        self.task = None


def main():
    rows = []
    for action in ['F', 'S']:
        p, e = ChoicePool(), Engine()
        for i in range(161, 166):
            step29(e, p, None, None, i)
        before = copy.deepcopy(vars(p))
        rejected = 0
        for wrong_action, wrong_frame in [('bad', 165), (action, 164), (action, 166)]:
            try:
                decide29(p, wrong_action, wrong_frame)
            except (RuntimeError, ValueError):
                rejected += 1
            else:
                raise AssertionError('Unsafe decision accepted')
            assert vars(p) == before
        decide29(p, action, 165)
        for i in range(166, 196):
            step29(e, p, None, None, i)
        assert p.task is None and p.latest == 195
        initial = [x for x in p.parts if x[0] == 164]
        later = [x for x in p.parts if x[0] != 164]
        assert [x[1] for x in initial] == list(range(4 if action == 'F' else 2))
        assert later == [(parent, part, parent+part)
                         for parent in range(168, 193, 4) for part in range(4)]
        assert len(p.parts) == (32 if action == 'F' else 30)
        rows.append(dict(action=action,total_clean_groups=len(p.parts),
                         target_parent_groups=len(initial),later_groups=len(later),
                         rejected_bad_decisions=rejected,tasks_drained=True))
    print(json.dumps(dict(status='passed_value_choice29_routing',results=rows,
        source_sha256=hashlib.sha256(Path(__file__).with_name('waypoint_value_choice_29.py').read_bytes()).hexdigest(),
        scope='Real routing with bookkeeping spies; GPU state/quality checked separately.')))


if __name__ == '__main__':
    main()
