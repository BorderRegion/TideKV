"""CPU verification of all frozen windows, saved outputs and complete costs."""
import gc
import json
from pathlib import Path
import torch
from waypoint_cost_metrics_22 import sha, windows, validate_family, comparisons
from probe_waypoint_consumer_deferral_19 import tensor_sha, digest
from probe_waypoint_confirmation_08 import write

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_cost_22'
O = R / 'reports/Waypoint_Cost_22'
PROTOCOL_SHA = '660b8208d600ce48abb85ba6de7ab0cb6a5063c3461ff19d78bb5bc41baadc4e'


def main():
    assert not torch.cuda.is_initialized()
    status = json.loads((B / 'status.json').read_text())
    assert status['status'] == 'completed_cost22' and status['sampler_pid'] is None
    proc = Path(f"/proc/{status['pid']}/stat")
    assert not proc.exists() or proc.read_text().split(') ', 1)[1].split()[19] != status['proc_start_ticks']
    assert sha(B / 'sources/Waypoint_Cost_22_protocol.json') == PROTOCOL_SHA
    manifest = json.loads((B / 'source_manifest.json').read_text())
    assert manifest['protocol_sha256'] == PROTOCOL_SHA
    for item in manifest['files']:
        assert Path(item['path']).stat().st_size == item['bytes'] and sha(item['path']) == item['sha256'], item['path']
    files = [B / 'status.json', B / 'source_manifest.json', B / 'controls.json', Path(__file__)]
    controls = json.loads((B / 'controls.json').read_text())
    prefixes, runs, checked_raw = {}, [], {}
    for ep in (466, 467):
        path = B / f'episode{ep}_prefix.json'
        p = json.loads(path.read_text())
        assert p['prefix_state_sha256'] == digest(p['prefix_state_signature'])
        assert [r['index'] for r in p['rows']] == list(range(1, 140))
        prefixes[ep] = p
        files.append(path)
    raw_blocks = 0
    for spec in windows():
        path = B / f"run{spec['ordinal']}.json"
        run = json.loads(path.read_text())
        assert {k: run[k] for k in spec} == spec and run['protocol_sha256'] == PROTOCOL_SHA
        assert run['prefix_state_sha256'] == prefixes[spec['episode']]['prefix_state_sha256']
        assert run['final_state_sha256'] == digest(run['final_state_signature'])
        for row in run['rows']:
            given = controls[str(spec['episode'])][str(row['index'])]
            assert row['buttons'] == given['buttons'] and row['mouse_dx'] == given['mouse_dx']
        raw = run['raw_outputs']
        if raw['path'] not in checked_raw:
            rawpath = Path(raw['path'])
            assert rawpath.stat().st_size == raw['bytes'] and sha(rawpath) == raw['sha256']
            data = torch.load(rawpath, map_location='cpu', weights_only=True, mmap=True)
            assert set(data) == {'rgb', 'latent', 'noise'} and all(len(v) == 64 for v in data.values())
            signatures = []
            for rgb, latent, noise in zip(data['rgb'], data['latent'], data['noise'], strict=True):
                assert rgb.shape == (4, 512, 1024, 3) and rgb.dtype == torch.uint8
                assert latent.dtype == noise.dtype == torch.bfloat16 and latent.shape == noise.shape
                assert torch.isfinite(latent).all() and torch.isfinite(noise).all()
                signatures.append(dict(rgb_sha256=tensor_sha(rgb), latent_sha256=tensor_sha(latent),
                                       noise_sha256=tensor_sha(noise)))
            checked_raw[raw['path']] = signatures
            raw_blocks += len(signatures)
            files.append(rawpath)
            del data, rgb, latent, noise
            gc.collect()
        for row, sig in zip(run['rows'], checked_raw[raw['path']], strict=True):
            assert all(row[k] == v for k, v in sig.items())
        runs.append(run)
        files.append(path)
    metrics = validate_family(runs)
    compare = comparisons(metrics)
    directions = []
    for ref in ('native_P4', 'atomic_P4', 'private_progressive_P4'):
        subset = [r for r in compare if r['reference'] == ref]
        directions.append(dict(reference=ref, all_four_offline_fps_gains_positive=all(r['offline_fps_gain_percent'] > 0 for r in subset),
            all_four_p95_gap_reductions_positive=all(r['host_gap_p95_reduction_percent'] > 0 for r in subset),
            all_four_max_gap_reductions_positive=all(r['host_gap_max_reduction_percent'] > 0 for r in subset),
            independent_scenes=1, control_RNG_trajectories=2, technical_repeats_per_trajectory=2))
    assert len(checked_raw) == 6 and raw_blocks == 384 and not torch.cuda.is_initialized()
    out = dict(status='completed_cost22_analysis', protocol_sha256=PROTOCOL_SHA,
        checks=dict(timed_windows=16, timed_blocks=1024, common_prefix_blocks=278, warmup_blocks=44,
            total_generated_blocks=1346, same_arm_repeat_block_comparisons=512,
            same_visibility_block_comparisons=256, unique_raw_output_blocks_verified=raw_blocks,
            all_tasks_drained=True, new_graphs=0, CUDA_initialized=False),
        metrics=metrics, comparisons=compare, observed_directions=directions,
        bridges21=[dict(ordinal=r['ordinal'], episode=r['episode'], arm=r['arm'], **r['bridge21']) for r in runs],
        decision='Reflect on all fixed comparisons; humanQ and actual local presentation remain open. No automatic live60 or parameter grid.',
        scope=['Unpaced complete-window service throughput and host batch gaps; not displayFPS or input-response latency.',
               'All methods retain the same small noise/latent references for post-window audit; this is documented measurement storage, not production VRAM minimum.',
               'First host latency and final maintenance drain are separate;63 interior host gaps per window. Terminal work is included in throughput.',
               'Constructor compilation and CPU verification are outside timing; any new timed graph rejects the trial.',
               'Human review21 is a separate batch; exact crossprocess bridge is reported, never assumed.'])
    O.mkdir(exist_ok=False)
    write(O / 'summary.json', out)
    write(O / 'manifest.json', dict(files=[dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)) for p in files]))
    print(json.dumps(dict(status=out['status'], checks=out['checks'], comparisons=compare, observed_directions=directions)))


if __name__ == '__main__':
    main()
