"""Independent stored-output audit and episode-level fixed-design analysis."""
import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import csv
import random
from analyze_matrix_borrowed_tail_58 import audit_run

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/matrix_transfer_67'
O = R / 'reports/TideKV_Matrix_Transfer_67'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def percentile(xs, q):
    xs = sorted(xs)
    pos = (len(xs)-1)*q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi]-xs[lo])*(pos-lo)


def main():
    batch = read(B/'status.json')
    p = read(B/'protocol.json')
    assert batch['status'] == 'GPU_complete_awaiting_audit'
    for name, h in p['research_source_sha256'].items():
        assert sha(B/'sources'/name) == h
    cap = read(R/'runs/matrix_transfer_67_capture/status.json')
    assert cap['status'] == 'completed' and len(cap['episodes']) == 6
    episodes = []
    rows = []
    recoveries = 0
    total_blocks = 0
    contrasts = p['contrasts']
    for ep in p['episodes']:
        folder = B/ep['id']
        job = next(x for x in batch['jobs'] if x['id'] == ep['id'])
        assert job['returncode'] == 0 and sha(folder/'status.json') == job['status_sha256']
        status = read(folder/'status.json')
        assert status['status'] == 'completed_transfer67'
        assert read(folder/'protocol.json') == p
        assert len(status['runs']) == p['runs_per_episode']
        expected_order = [(-2, 'native', 'plain')] + [(-1, m, a) for m, a in p['cells']]
        expected_order.append((-1, 'wavefront', 'borrowed_reject'))
        rng = random.Random(ep['order_seed'])
        for repeat in range(p['measured_repeats']):
            cells = list(p['cells']); rng.shuffle(cells)
            expected_order.extend((repeat, m, a) for m, a in cells)
        assert [(r['repeat'], r['method'], r['arm']) for r in status['runs']] == expected_order
        ref = folder/'r-2_native_plain'
        outputs = read(ref/'outputs.json')
        state = read(ref/'final_state.json')
        assert [r['index'] for r in outputs] == list(range(97))
        seen = set()
        measured = {}
        for run in status['runs']:
            key = run['repeat'], run['method'], run['arm']
            assert key not in seen
            seen.add(key)
            audit_run(folder, run, p, outputs, state)
            assert run['episode_id'] == ep['id'] and run['scene'] == ep['scene']
            assert run['ended_ns'] > run['started_ns']
            assert abs(run['wall_seconds'] - (run['ended_ns']-run['started_ns'])/1e9) < 1e-12
            assert run['timing_eligible'] == (run['repeat'] >= 0)
            if run['arm'].startswith('borrowed_'):
                assert run['max_live_journal_bytes'] == 508861440
                assert run['max_borrowed_alias_bytes'] == 298598400
            elif run['arm'] == 'journal_accept':
                assert run['max_live_journal_bytes'] == 807459840
                assert run['max_borrowed_alias_bytes'] == 0
            else:
                assert run['max_live_journal_bytes'] == run['max_borrowed_alias_bytes'] == 0
            recoveries += run['forced_recoveries']
            total_blocks += 32 + run['attempted_chunks']
            row = {k: v for k, v in run.items() if not isinstance(v, (dict, list))}
            row.update(run_id=str((folder/run['label']).relative_to(R/'runs')),
                       status_sha256=job['status_sha256'])
            rows.append(row)
            if run['timing_eligible']:
                measured[key] = run
        expected = {(-2, 'native', 'plain'), (-1, 'wavefront', 'borrowed_reject')}
        expected |= {(r, m, a) for r in [-1, 0, 1, 2] for m, a in p['cells']}
        assert seen == expected
        values = {}
        for name, left, right in contrasts:
            log_ratios = [math.log(measured[(r, *left)]['fps']/measured[(r, *right)]['fps'])
                          for r in range(3)]
            values[name] = dict(technical_paired_percent=[100*math.expm1(v) for v in log_ratios],
                episode_median_log_ratio=statistics.median(log_ratios),
                episode_median_gain_percent=100*math.expm1(statistics.median(log_ratios)))
        capture = next(x for x in cap['episodes'] if x['id'] == ep['id'])
        assert capture['command_seed'] == ep['command_seed']
        episodes.append(dict(episode=ep, contrasts=values,
            input_manifest_sha256=sha(R/'datasets/matrix_transfer_67'/ep['id']/'COMPLETE.json'),
            commands_sha256=capture['commands_sha256'],
            array_sha256=hashlib.sha256(json.dumps(capture['array_sha256'],sort_keys=True).encode()).hexdigest(),
            native_output_sha256=sha(ref/'outputs.json'), native_state_sha256=sha(ref/'final_state.json')))
    assert len(rows) == 108 and recoveries == 18 and total_blocks == 10512
    assert len({x['commands_sha256'] for x in episodes}) == 6
    assert len({x['array_sha256'] for x in episodes}) == 6
    aggregate = []
    for name, left, right in contrasts:
        groups = [[x['contrasts'][name]['episode_median_log_ratio'] for x in episodes
                   if x['episode']['scene'] == scene] for scene in p['scenes']]
        assert [len(g) for g in groups] == [3, 3]
        # Exhaustive stratified episode bootstrap, 3^3 * 3^3 = 729 samples.
        resampled_means = [[statistics.mean(xs) for xs in itertools.product(g, repeat=3)] for g in groups]
        boot = [100*math.expm1((a+b)/2) for a in resampled_means[0] for b in resampled_means[1]]
        vals = [100*math.expm1(x) for g in groups for x in g]
        aggregate.append(dict(comparison=name, episode_gain_percent=vals,
            geometric_mean_gain_percent=100*math.expm1(statistics.mean([x for g in groups for x in g])),
            episode_bootstrap95=[percentile(boot,.025),percentile(boot,.975)],
            four_contrast_Bonferroni95=[percentile(boot,.00625),percentile(boot,.99375)],
            bootstrap_scope='Exploratory finite six-episode estimate; 3 independent command/noise episodes per scene, not broad population or action-response confirmation.',
            positive_episodes=sum(v>0 for v in vals),
            scene_medians_percent={scene:100*math.expm1(statistics.median(g)) for scene,g in zip(p['scenes'],groups)}))
    primary = next(x for x in aggregate if x['comparison'] == 'borrowed_net_vs_ordinary')
    corroborated = primary['positive_episodes'] == 6 and primary['episode_bootstrap95'][0] > 0
    result = dict(schema='matrix_transfer67/v1', status='completed_independent_audit',
        checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(B/'protocol.json'), source_auditor_sha256=sha(Path(__file__)),
        new_input_episodes=6, GPU_workers=6, rollouts=108, timed_rollouts=72,
        forced_recoveries=recoveries, generated_blocks=total_blocks,
        all_outputs_and_complete_recorded_states_exact=True,
        journal_peak=dict(old_bytes=807459840,borrowed_bytes=508861440,saved_bytes=298598400,
                          saved_percent=100*298598400/807459840),
        episodes=episodes, aggregate=aggregate,
        primary_corroboration_gate=corroborated,
        decision=('corroborated_scoped_exact_execution_transfer' if corroborated else 'not_corroborated_do_not_expand_or_tune'),
        endpoint='Unpaced L1 service, all maintenance and drain charged, 260 frames per timed run; no new native-time input delay or presentation measurement.',
        Q='Exact preservation of per-episode native output only. No new human acceptance labels; do not transfer e08 clip labels.',
        new_model_download_bytes=0, raw_network_transfer_bytes=0,
        all_runs=rows)
    O.mkdir(exist_ok=False)
    (O/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    summary={k:v for k,v in result.items() if k not in ['all_runs','episodes']}
    summary['episode_ids']=[x['episode']['id'] for x in episodes]
    (O/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (O/'runs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (O/'manifest.json').write_text(json.dumps({f.name:dict(bytes=f.stat().st_size,sha256=sha(f))
                        for f in O.iterdir() if f.is_file()},indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
