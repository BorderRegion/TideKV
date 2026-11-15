"""Audit existing scheduler routing and measured opportunity; no model execution.

The real maintain21 function runs against bookkeeping spies. This audits its
fixed dispatch, not CUDA correctness, quality, concurrency, or performance.
Timing bounds reuse frozen measurements and hold generation duration fixed.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace


INPUTS = [
    'waypoint_continuation_driver_21.py',
    'waypoint_versioned_pool_03.py',
    'waypoint_progressive_pool_20.py',
    'Waypoint_Cost_22_interpretation.json',
    'Waypoint_FP8_Opportunity_12_summary.json',
    'Waypoint_Workpoint_23_summary.json',
    'Waypoint_Deadline_Headroom_23_summary.json',
    'Waypoint_Review_21_Verbal_01_receipt.json',
]


class RoutingSpy:
    def __init__(self):
        self.task = None
        self.peak_pending = 0
        self.events = []

    def begin(self, clean, ctx, frame):
        assert self.task is None
        self.task = SimpleNamespace(lease=frame, frame=frame, next_part=0, retired=0)
        self.peak_pending = 1
        self.events.append(('begin', frame))
        return frame

    def publish_provisional(self, frame):
        self.events.append(('provisional', frame))

    def note_native(self, frame):
        self.events.append(('native', frame))

    def advance(self, lease):
        assert self.task.lease == lease and self.task.next_part < 4
        self.events.append(('advance', lease, self.task.next_part))
        self.task.next_part += 1

    def retire_group(self, lease, frame, part):
        t = self.task
        assert t.lease == lease and part == t.retired and part < t.next_part
        assert frame == t.frame + part
        self.events.append(('retire', lease, part))
        t.retired += 1
        if t.retired == 4:
            self.task = None

    def commit(self, lease, frame):
        assert self.task.lease == lease and self.task.next_part == 4
        assert frame == self.task.frame + 3
        self.events.append(('commit', lease))
        self.task = None


def main(root):
    blobs = {n: (root / n).read_bytes() for n in INPUTS}
    identity = {n: hashlib.sha256(b).hexdigest() for n, b in blobs.items()}
    read = lambda n: json.loads(blobs[n])
    spec = importlib.util.spec_from_file_location('dispatch21', root / INPUTS[0])
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    # Find by name rather than depending on comments or source line offsets.
    function = next(n for n in ast.parse(blobs[INPUTS[0]]).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'maintain21')
    calls = sorted({n.func.attr for n in ast.walk(function)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == 'pool'})
    routing = []
    for arm in driver.ARMS:
        pool = RoutingSpy()
        native = []
        engine = SimpleNamespace(kv_cache=None,
                                 _cache_pass=lambda *args: native.append(True))
        units = []
        generations_entering_pending = 0
        for frame in range(64):
            generations_entering_pending += int(pool.task is not None)
            row = driver.maintain21(engine, pool, arm, None, None, frame)
            units.append(row['clean_units'])
        assert pool.task is None and sum(units) == 64
        routing.append(dict(
            arm=arm, blocks=64, full_24_layer_equivalent_tasks=sum(units)//4,
            segment_units_histogram=dict(sorted(Counter(units).items())),
            peak_pending_maintenance_tasks=pool.peak_pending,
            generation_entries_with_pending_task=generations_entering_pending,
            retirements=sum(e[0] == 'retire' for e in pool.events),
            atomic_commits=sum(e[0] == 'commit' for e in pool.events),
            dispatched_cancel_calls=0 if 'cancel' not in calls else None,
            final_task_drained=True))

    four = []
    for run in read('Waypoint_FP8_Opportunity_12_summary.json')['runs']:
        g = run['generation_host_ms']['mean']
        total = run['active_cycle_ms']['mean']
        four.append(dict(ordinal=run['ordinal'],generation_host_mean_ms=g,
                         full_active_mean_ms=total,
                         optimistic_zero_maintenance_fps=4000/g,
                         optimistic_service_gain_percent=(total/g-1)*100,
                         reaches_native60_even_with_free_maintenance=g <= 4000/60))
    three = []
    for run in read('Waypoint_Workpoint_23_summary.json')['runs']:
        g = run['generation_host_ms']['mean']
        total = run['active_cycle_ms']['mean']
        three.append(dict(episode=run['episode'],generation_host_mean_ms=g,
                          full_active_mean_ms=total,
                          optimistic_zero_maintenance_fps=4000/g,
                          optimistic_service_gain_percent=(total/g-1)*100))
    headroom = read('Waypoint_Deadline_Headroom_23_summary.json')['results']
    assert sum(x['slots'] for x in headroom) == 5520
    assert all(x['slots'] == x['identical_batch_and_frame_slots'] for x in headroom)
    assert all(x['ordinary_repeated_slots'] == x['ordinary_dropped_frames'] == 0
               for x in headroom)
    review = read('Waypoint_Review_21_Verbal_01_receipt.json')
    clips = [s for c in review['cases'] for s in c['sides'].values()]
    assert len(clips) == 6 and all(s['accept'] == 'yes' for s in clips)
    assert all(set(s['scores'].values()) == {5} for s in clips)
    bound = read('Waypoint_Cost_22_interpretation.json')['conditional_scheduling_bound']
    return dict(
        status='completed_existing_source_and_measurement_readiness_audit',
        input_sha256=identity,
        routing_scope='Actual maintain21 Python dispatch, synthetic bookkeeping spies; no model or GPU timing.',
        pool_calls_in_dispatch=calls, routing=routing,
        implementation_scope=dict(
            simultaneous_pending_parent_capacity=1,
            groups_per_parent=4, layers_per_group=6,
            publication='atomic at parent+3 or sequential group publication',
            fixed_schedule=True, quality_adaptive_stop=False,
            multiple_parent_out_of_order_selection=False,
            internal_completion_used_for_release=True,
            future_user_action_prediction=False),
        fourstep_FP8_optimistic_bound=four,
        threestep_FP8_optimistic_bound=three,
        bound_scope='Arithmetic counterfactual with observed generation duration held fixed, all maintenance and its overhead free. Not a deployment, quality result, or universal hardware bound.',
        three_step_application=dict(
            unchanged_reconstructed_display_slots=sum(x['slots'] for x in headroom),
            ordinary_steady_repeat_drop=0,
            latest_admission_gain_mean_ms=[x['latest_feasible_admission_bound_gain_ms']['mean'] for x in headroom],
            latest_admission_gain_max_ms=[x['latest_feasible_admission_bound_gain_ms']['max'] for x in headroom],
            scope='Original two fixed phases; oracle future costs, not deployable input policy or visible response.'),
        same_work_cost22_remaining_tail_percent=[
            x['remaining_max_gap_reduction_if_mean_is_unchanged_percent'] for x in bound],
        quality=dict(batch='review21',clips=6,accepted=6,all_axes=5,
                     calibrated_online_confidence=False),
        decision='Keep current execution/storage/acceptability evidence. Existing workpoints do not justify a larger pool or another maintenance-only native60 GPU grid. Next admission requires a natural exposed deadline/storage cost and a causal task or value choice.',
        new_GPU_runs=0,new_model_downloads=0,new_media_transfers=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = main(args.root)
    with args.output.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(dict(status=result['status'],routing_arms=len(result['routing']),
                         fourstep_ceiling_fps=[x['optimistic_zero_maintenance_fps'] for x in result['fourstep_FP8_optimistic_bound']],
                         new_GPU_runs=0)))
