"""CPU audit of the frozen same-publication KV-liveness experiment."""
import json
from pathlib import Path
import statistics

from analyze_waypoint_segmented_fp8_47_r1 import sha, describe, calendar

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_liveness_48'
O = R / 'reports/Waypoint_Liveness_48'
PROTOCOL_SHA = '6beafdb4d819343eaf2e5124b5728e09e59cf3dc3a1b31b99c002e539fecb116'


def main():
    import torch
    from probe_waypoint_consumer_deferral_19 import tensor_sha
    assert not torch.cuda.is_initialized()
    files = [B / n for n in ['status.json', 'source_manifest.json',
                            'qualification_summary.json', 'costs.json', 'CPU_preflight.json']]
    files += [Path(__file__), Path(__file__).with_name('analyze_waypoint_segmented_fp8_47_r1.py')]
    status = json.loads((B / 'status.json').read_text())
    assert status['status'] == 'completed_liveness48' and status['qualification_passed']
    assert status['sampler_pid'] is None and status['cost_trials'] == 6
    assert status['total_generated_blocks'] == 82
    assert status['cached_conditioning_unchanged'] and status['fourstep_schedule_restored']
    proc = Path('/proc', str(status['pid']), 'stat')
    assert not proc.exists() or proc.read_text().split(') ', 1)[1].split()[19] != status['proc_start_ticks']
    protocol_path = B / 'sources/Waypoint_Liveness_48_protocol.json'
    assert sha(protocol_path) == PROTOCOL_SHA
    protocol = json.loads(protocol_path.read_text())
    sources = json.loads((B / 'source_manifest.json').read_text())
    for a in sources['files'] + status['raw_artifacts'] + [status['parent_source']]:
        p = Path(a['path'])
        assert p.stat().st_size == a['bytes'] and sha(p) == a['sha256'], str(p)
    q = json.loads((B / 'qualification_summary.json').read_text())
    assert q['same_visible_outputs_and_durable_states'] and q['full_state_reconverges_before_next_maintenance']
    assert q['new_quality_scores'] == q['new_continuous_runs'] == 0
    raw = torch.load(q['raw']['path'], map_location='cpu', mmap=True, weights_only=True)
    arms = protocol['arms']
    assert list(raw) == arms == q['records']
    records = {}; frames = latents = 0
    for arm in arms:
        p = B / f'qualification_{arm}.json'; files.append(p)
        rec = json.loads(p.read_text()); records[arm] = rec
        assert rec['new_graphs'] == 0
        assert [r['index'] for r in rec['rows']] == list(range(256, 261))
        assert sum(r['maintenance']['clean_units'] for r in rec['rows']) == 4
        for out, row in zip(raw[arm], rec['rows'], strict=True):
            assert out['index'] == row['index']
            assert out['rgb'].shape == (4, 512, 1024, 3) and out['rgb'].dtype == torch.uint8
            assert tensor_sha(out['rgb']) == row['rgb_sha256']
            assert tensor_sha(out['latent']) == row['latent_sha256'] and torch.isfinite(out['latent']).all()
            frames += 4; latents += 1
        assert [(e['parent'], e['at'], e['part']) for e in rec['events']] == [(256, 256+i, i) for i in range(4)]
        for i, event in enumerate(rec['events']):
            assert event['written_layers'] == list(range(6*i, 6*i+6))
        trace = rec['memory_trace']; peak = trace['peak']
        assert trace['samples'] == 43
        assert peak['combined_bytes'] == peak['task_owned_bytes'] + peak['scratch_bytes'] == trace['peak_task_plus_scratch_bytes']
    assert frames == 60 and latents == 15
    for arm in arms[1:]:
        for x, y in zip(records[arms[0]]['rows'], records[arm]['rows'], strict=True):
            for k in ['index', 'rgb_sha256', 'latent_sha256', 'before_maintenance_sha256', 'durable_after_sha256']:
                assert x[k] == y[k]
        for k in ['events', 'final_sha256']:
            assert records[arms[0]][k] == records[arm][k]
    assert records['liveness_P8']['dead_tail_advances'] == 4
    assert records['liveness_P8']['elided_tail_scratch_bytes'] == 48 * 2**20
    assert records['liveness_P8']['elided_mask_scratch_bytes'] == 258048
    costs = json.loads((B / 'costs.json').read_text()); assert len(costs) == 6
    groups = {a: [] for a in arms[1:]}
    for rep, order in enumerate(protocol['cost']['orders']):
        assert [c['arm'] for c in costs if c['repeat'] == rep] == order
    for c in costs:
        assert c['new_graphs'] == 0
        assert [r['frame'] for r in c['rows']] == list(range(256, 261))
        assert [r['parts'] for r in c['rows']] == [1, 1, 1, 1, 0]
        assert c['maintenance256to259_ms'] == sum(r['wall_ms'] for r in c['rows'][:4])
        assert c['active_allocator_baseline_bytes'] <= c['allocator_peak_bytes']
        for k in ['elided_tail_scratch_bytes', 'elided_mask_scratch_bytes']:
            assert c[k] == records[c['arm']][k]
        groups[c['arm']].append(c)
    measured = {}
    for arm, values in groups.items():
        measured[arm] = dict(maintenance256to259_ms=describe([v['maintenance256to259_ms'] for v in values]),
            boundary_ms={str(i): describe([v['rows'][i-256]['wall_ms'] for v in values]) for i in range(256, 261)},
            allocator_baseline_bytes=sorted(set(v['active_allocator_baseline_bytes'] for v in values)),
            allocator_peak_bytes=sorted(set(v['allocator_peak_bytes'] for v in values)))
    pairs = []
    for a, b in zip(groups['progressive_P8'], groups['liveness_P8'], strict=True):
        assert a['repeat'] == b['repeat']
        old = a['maintenance256to259_ms']; new = b['maintenance256to259_ms']
        pairs.append(dict(repeat=a['repeat'], old_ms=old, new_ms=new,
                          saved_ms=old-new, reduction_pct=100*(old-new)/old))
    memory = {a: {k: r[k] for k in ['memory_trace', 'max_owned_bytes', 'max_scratch_bytes',
                                   'max_correction_bytes', 'elided_tail_scratch_bytes', 'elided_mask_scratch_bytes']}
              for a, r in records.items()}
    old_peak = memory['progressive_P8']['memory_trace']['peak_task_plus_scratch_bytes']
    new_peak = memory['liveness_P8']['memory_trace']['peak_task_plus_scratch_bytes']
    private_peak = memory['private_progressive_P8']['memory_trace']['peak_task_plus_scratch_bytes']
    memory_comparison = dict(old_progressive_MiB=old_peak/2**20, liveness_MiB=new_peak/2**20,
        upfront_private_MiB=private_peak/2**20, liveness_vs_old_reduction_pct=100*(old_peak-new_peak)/old_peak,
        liveness_vs_upfront_increase_pct=100*(new_peak-private_peak)/private_peak,
        note='Explicit task+scratch diagnostic payload peak; separate from retained task counters, allocator/workspace, or whole GPU board usage.')
    margin = protocol['cost']['common_margin_per_part_ms']
    ordinary = calendar([19]+[.3]*7)
    feasibility = dict(G_ms=63, book_ms=.1, margin_per_part_ms=margin, ordinary_cycle_ms=ordinary['cycle_ms'],
        scope='In-sample one-parent maintenance calibration with unchanged ordinary46 guards; not measured continuous input-response improvement.')
    schedules = {}
    for arm in groups:
        guard = [measured[arm]['boundary_ms'][str(i)]['max']+margin for i in range(256, 260)]
        schedule = calendar(guard+[.3]*4); schedules[arm] = schedule
        result = dict(part_guards_ms=guard, feasible=schedule['feasible'], cycle_ms=schedule['cycle_ms'])
        if schedule['feasible']:
            delta = [(b-a)/1e6 for a, b in zip(ordinary['latest'], schedule['latest'], strict=True)]
            result['latest_admission_vs_ordinary_ms'] = describe(delta)
        feasibility[arm] = result
    if all(v['feasible'] for v in schedules.values()):
        delta = [(b-a)/1e6 for a, b in zip(schedules['progressive_P8']['latest'], schedules['liveness_P8']['latest'], strict=True)]
        feasibility['liveness_vs_old_admission_ms'] = describe(delta)
    feasibility['eligible_for_one_frozen_live_comparison'] = bool(schedules['liveness_P8']['feasible'] and
        feasibility['liveness_P8']['latest_admission_vs_ordinary_ms']['mean'] > 0)
    result = dict(status='completed_liveness48_CPU_audit', protocol_sha256=PROTOCOL_SHA,
        generated_blocks=82, RGB_frames_hashchecked=frames, latents_hashchecked=latents,
        same_visible_outputs_and_durable_states=True, full_state_reconverges_before_next_maintenance=True,
        costs=measured, paired_costs=pairs, mean_saved_maintenance_ms=statistics.mean(v['saved_ms'] for v in pairs),
        mean_paired_reduction_pct=statistics.mean(v['reduction_pct'] for v in pairs),
        memory=memory, memory_comparison=memory_comparison, feasibility=feasibility,
        parent_source=status['parent_source'], raw_artifacts=status['raw_artifacts'],
        new_raw_bytes=sum(a['bytes'] for a in status['raw_artifacts']),
        first_parent_crossprocess_bridge=q['first_parent_crossprocess_bridge'],
        new_continuous_runs=0, new_human_Q=0, CUDA_initialized=False,
        scope=['Only already-consumed temporary self-KV/mask scratch is elided; unconsumed tails remain protected.',
               'One parent and finite follow-up outputs qualify mechanism; no future user input prediction.',
               'No whole-allocator peak improvement observed; upfront-private task+scratch peak remains smaller.',
               'Native-versus-segmented numerical difference in47 predates versioning and remains ungraded; no quality transfer from32.'])
    assert not torch.cuda.is_initialized(); O.mkdir(exist_ok=False)
    (O / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    manifest = dict(files=[dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)) for p in files],
                    parent_source=status['parent_source'], raw_artifacts=status['raw_artifacts'])
    (O / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['status', 'mean_saved_maintenance_ms', 'mean_paired_reduction_pct',
                                            'memory_comparison', 'feasibility']}))


if __name__ == '__main__':
    main()
