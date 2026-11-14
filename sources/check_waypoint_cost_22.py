"""Standard-library schedule/budget and measurement-accounting fault tests."""
import ast
import copy
import json
from pathlib import Path
from check_waypoint_continuation_driver_21 import Pool, Engine
from waypoint_continuation_driver_21 import maintain21
from waypoint_cost_metrics_22 import ARMS, INDICES, windows, validate_family, comparisons, sha


def main():
    runset = []
    for spec in windows():
        arm = spec['arm']
        pool, engine = Pool(arm), Engine()
        pool.latest = 139
        rows, now = [], 1000000000
        for i in INDICES:
            m = maintain21(engine, pool, arm, None, None, i)
            now += 80000000
            # The different methods share a fixed input/noise sequence. The two
            # progressive methods have identical outputs and visible state.
            semantic = 'progressive' if 'progressive' in arm else arm
            rows.append(dict(index=i, buttons=[], mouse_dx=0, host_ns=now, maintenance=m,
                rgb_sha256=f'{semantic}:{i}', latent_sha256=f'{semantic}:{i}', noise_sha256=str(i)))
        assert pool.task is None and pool.latest == 203
        events = []
        for e in pool.events:
            if e[0] == 'native':
                continue
            events.append(dict(event='commit' if e[0] == 'atomic' else 'retire_group',
                parent=e[1], at=e[2], **({} if len(e) == 3 else {'part': e[3]})))
        runset.append(dict(**spec, rows=rows, events=events, new_graphs=0, tasks_drained=True,
            all_outputs_finite=True, final_frame_ts=204, final_latest=203,
            full_clean_equivalents=16, tasks_started=16, tasks_completed=16,
            private_tasks_created=pool.sequence, window_start_ns=1000000000,
            window_end_ns=now + 20000000, final_sync_inside_window=True,
            prefix_state_sha256=f"prefix{spec['episode']}", retained_diagnostic_GPU_bytes=16777216,
            final_state_signature=dict(state=semantic, cpu_rng='cpu', cuda_rng='cuda')))
    metrics = validate_family(runset)
    assert all(x['window_ms'] == 5140 and x['host_batch_gap_ms']['n'] == 63 for x in metrics)
    assert all(x['host_batch_gap_ms']['mean'] == 80 and x['final_host_to_drained_ms'] == 20 for x in metrics)
    assert all(x['offline_fps_gain_percent'] == 0 for x in comparisons(metrics))
    faults = {
        'missing_terminal_sync': lambda d: d[0].update(final_sync_inside_window=False),
        'end_before_final_host': lambda d: d[0].update(window_end_ns=d[0]['rows'][-1]['host_ns'] - 1),
        'partial_window': lambda d: d[0]['rows'].pop(),
        'new_compilation': lambda d: d[0].update(new_graphs=1),
        'omitted_clean_unit': lambda d: d[1]['rows'][1]['maintenance'].update(clean_units=0),
        'undrained_task': lambda d: d[1].update(tasks_drained=False),
        'bad_input_sequence': lambda d: d[1]['rows'][3].update(mouse_dx=3),
        'bad_noise_sequence': lambda d: d[1]['rows'][3].update(noise_sha256='different'),
        'repeat_state_changed': lambda d: d[7]['final_state_signature'].update(state='different'),
        'same_visibility_changed': lambda d: [d[j]['final_state_signature'].update(state='wrong') for j in (2, 5)],
        'missing_publication': lambda d: d[3]['events'].pop(),
        'wrong_frozen_order': lambda d: d.reverse(),
    }
    for name, mutate in faults.items():
        data = copy.deepcopy(runset)
        mutate(data)
        try:
            validate_family(data)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'Accepted injected fault: {name}')
    source = Path(__file__).with_name('probe_waypoint_cost_22.py')
    if source.exists():
        tree = ast.parse(source.read_text())
        timed = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'timed_window')
        body = ast.get_source_segment(source.read_text(), timed)
        for forbidden in ('tensor_sha(', 'isfinite(', 'torch.save(', 'json.', 'snapshot(', 'physical(', 'save('):
            assert forbidden not in body, forbidden
        assert body.count('torch.cuda.synchronize()') == 1
        assert body.index('torch.cuda.synchronize()') < body.index('end = time.perf_counter_ns()')
    print(json.dumps(dict(status='passed_cost22_CPU_contract', windows=len(runset),
        timed_blocks=sum(len(r['rows']) for r in runset), tasks_per_window=16,
        host_gaps_per_window=63, injected_faults_rejected=list(faults),
        schedule_source_sha256=sha(Path(__file__).with_name('waypoint_continuation_driver_21.py')),
        measurement_source_sha256=sha(Path(__file__).with_name('waypoint_cost_metrics_22.py')),
        GPU_executed=False), indent=2))


if __name__ == '__main__':
    main()
