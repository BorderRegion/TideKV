"""Extract anonymous, machine-readable paper data from frozen research records.

Run inside the research repository. No network, GPU, model or media access.
Portable artifact users start from the exported CSVs and run derive_data.py.
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / 'data'
SOURCES = {}


def load(name):
    p = ROOT / 'evidence' / name
    SOURCES[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())


def csv_write(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def json_write(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    service = []
    for batch, name in [(78, 'TideKV_Default_Comparison_78_summary.json'),
                        (81, 'TideKV_Transfer_81_summary.json')]:
        data = load(name)
        for r in data['rows']:
            if not r['timing_eligible']:
                continue
            assert r['ended_ns']-r['started_ns'] == r['elapsed_ns']
            assert r['exact_outputs'] and r['exact_complete_state_after_retry']
            service.append(dict(study=f'M{batch}', trajectory=r['scene'].replace('_tidekv67_', '_'),
                repeat=r['repeat'], arm=r['arm'], frames=r['output_frames'], elapsed_ns=r['elapsed_ns'],
                peak_journal_bytes=r['peak_journal_bytes'], peak_allocated_bytes=r['peak_allocated'],
                checkpoint_KV_payload_bytes=r['checkpoint_KV_payload_bytes']))
    csv_write('service_runs.csv', service)
    waypoint = load('Waypoint_Cost_22_summary.json')
    csv_write('waypoint_timing.csv', [dict(study='W22', trajectory=r['episode'], repeat=r['repeat'],
        arm=r['arm'], frames=256, window_ms=r['window_ms'], p95_gap_ms=r['host_batch_gap_ms']['p95'],
        max_gap_ms=r['host_batch_gap_ms']['maximum']) for r in waypoint['metrics']])
    mem = load('Waypoint_Continuation_21_summary.json')
    csv_write('waypoint_memory.csv', [dict(study='W21', trajectory=r['episode'], arm=r['arm'],
        owned_bytes=r['sampled_owned_highwater_bytes'], scratch_bytes=r['sampled_scratch_highwater_bytes'],
        correction_bytes=r['max_correction_payload_bytes']) for r in mem['memory']])
    browser = load('TideKV_Browser_82_summary.json')
    csv_write('browser_runs.csv', [dict(study='B82', visit=r['visit'], arm=r['arm'],
        host_fps=r['host_chunk_rate_fps'], received_fps=r['rtc_counters'][0]['received_fps'],
        callback_rate=r['callback_rate'], callback_p95_ms=r['callback_gap_p95_ms'],
        native_progress=r['native_simulation_progress_per_wall_second'],
        clock_intersection_ms=r['clock']['width_ms']) for r in browser['runs']])
    q = load('Waypoint_Review_21_Verbal_01_summary.json')
    csv_write('quality21.csv', [dict(study='W21', arm=a, clips=r['clips'], accepted=r['accepted'],
        visual=r['visual'], temporal=r['temporal'], response=r['response']) for a,r in q['per_arm'].items()])
    d = load('TideKV_Dependency_02_summary.json')
    c76 = load('TideKV_Replay_76_CPU.json')
    c77 = load('TideKV_Immediate_Live_77_summary.json')
    c81 = load('TideKV_Transfer_81_summary.json')
    json_write('correctness.json', dict(
        waypoint_dependency=dict(cases_per_arm=19, arms=d['arms'], reads=d['maintenance_layer_read_checks'],
                                  witness=d['sample_counterexample'], warm_minimum=d['aligned_full_history']),
        waypoint_same_visibility_blocks=mem['checks']['exact_same_visibility_blocks'],
        matrix_two_candidate_positive_cases=len(c76['positive_cases']),
        matrix_two_candidate_negative_controls=len(c76['negative_controls']),
        matrix_single_candidate_qualification_recoveries=c77['recoveries'],
        matrix_transfer=dict(retained_runs=c81['retained_rollouts'], timed_runs=c81['measured_rollouts'],
            recoveries=c81['recoveries'], output_blocks=c81['output_chunks_compared'], callbacks=c81['original_callbacks_verified'])))
    borrowed = load('Matrix_Borrowed_Tail_58_CPU_audit.json')
    borrowed_gpu = load('Matrix_Borrowed_Tail_58_summary.json')
    cancel = load('Waypoint_Review_29_Verbal_01_summary.json')
    partial = load('Waypoint_Review_31_Resolved_01_summary.json')
    runtime = load('Waypoint_Continuation_21_runtime.json')
    json_write('mechanism_auxiliary.json', dict(
        borrowed_tail={k:borrowed[k] for k in ['cases','ring_phases_covered','wrong_restore_order_failures',
            'actual_token_block','actual_capacity','matrix_BF16_payload_prediction']},
        borrowed_tail_measured=borrowed_gpu['owned_journal_peak'],
        cancellation29={k:cancel[k] for k in ['accepted_clips','all_finish_total_clean_groups',
            'all_stop_total_clean_groups','maintenance_group_reduction_percent','hindsight_total_clean_groups',
            'clean_groups_saved_over_best_simple','policycases']},
        quality31_policies=partial['policies'],
        waypoint21_runtime={k:runtime[k] for k in ['torch_version','gpu']}))
    json_write('provenance.json', dict(schema='tidekv_submission_data/v1',
        source_summaries_sha256=SOURCES, source_method='frozen77', new_experiments=0,
        description='Anonymous numerical extraction from frozen records; original raw audits are preserved separately.',
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('*'))
               if p.suffix=='.csv' or p.name in ['correctness.json','mechanism_auxiliary.json']}))
    print(json.dumps(dict(service_runs=len(service), waypoint_windows=len(waypoint['metrics']), browser_visits=len(browser['runs']))))


if __name__ == '__main__':
    main()
