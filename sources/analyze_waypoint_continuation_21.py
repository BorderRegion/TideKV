"""Independent saved-content verification and descriptive continuous contrasts."""
import gc
import json
from pathlib import Path
import subprocess

import torch
from probe_waypoint_confirmation_08 import sha, write
from probe_waypoint_consumer_deferral_19 import tensor_sha, digest

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_continuation_21'
O = R / 'reports/Waypoint_Continuation_21'
PROTOCOL_SHA = '25f2e3ca2409d5521ac6e3ee94740a6d82ff6ab79b2b2fac2f7696efcf961b46'


def stats(values):
    ordered = sorted(values)
    n = len(ordered)
    assert n
    def quantile(q):
        x = (n - 1) * q
        lo = int(x)
        hi = min(lo + 1, n - 1)
        return ordered[lo] * (hi - x) + ordered[hi] * (x - lo) if lo != hi else ordered[lo]
    return dict(n=n, mean=sum(ordered) / n, median=quantile(.5), p95=quantile(.95),
                minimum=ordered[0], maximum=ordered[-1])


def contrast(a, b):
    x, y = a.float(), b.float()
    d = x - y
    return dict(mean_abs=float(d.abs().mean()),
                relative_L2=float(torch.linalg.vector_norm(d) / torch.linalg.vector_norm(y).clamp_min(1e-12)))


def main():
    assert not torch.cuda.is_initialized()
    status = json.loads((B / 'status.json').read_text())
    assert status['status'] == 'completed_continuation21'
    assert status['sampler_pid'] is None and not Path(f"/proc/{status['pid']}").exists()
    manifest = json.loads((B / 'source_manifest.json').read_text())
    assert manifest['protocol_sha256'] == PROTOCOL_SHA
    for item in manifest['files']:
        assert sha(Path(item['path'])) == item['sha256'], item['path']
    assert sha(B / 'sources/Waypoint_Continuation_21_protocol.json') == PROTOCOL_SHA
    results, verified, memories, media = {}, [], [], []
    blocks_checked = exact_blocks = groups_checked = 0
    contrasts, detailed, trajectory = [], [], []
    for episode in [466, 467]:
        prefix = json.loads((B / f'episode{episode}_prefix.json').read_text())
        assert len(prefix['rows']) == 136
        assert digest(prefix['complete_state_signature']) == prefix['complete_state_sha256']
        pixels, latents = {}, {}
        for arm in ['native_P4', 'atomic_P4', 'private_progressive_P4', 'progressive_P4']:
            path = B / f'{episode}_{arm}.json'
            record = json.loads(path.read_text())
            assert record['episode'] == episode and record['arm'] == arm and record['tasks_drained']
            assert record['started_tasks'] == record['completed_tasks'] == 60 and record['total_clean_units'] == 240
            assert record['prefix_state_sha256'] == prefix['complete_state_sha256']
            assert [r['index'] for r in record['rows']] == list(range(137, 380))
            assert digest(record['final_state_signature']) == record['final_state_sha256']
            groups = record['correction_hashes']
            if arm == 'native_P4':
                assert not groups and not record['events']
                expected_payload = 0
            else:
                assert set(groups) == {f'{p}:{part}' for p in range(140, 377, 4) for part in range(4)}
                assert all(len(v) == 6 for v in groups.values())
                groups_checked += len(groups)
                expected_payload = (12 if arm == 'progressive_P4' else 48) * 2**20
                expected_events = [(p, p + 3, None) for p in range(140, 377, 4)] if arm == 'atomic_P4' else [
                    (p, p + k, k) for p in range(140, 377, 4) for k in range(4)]
                assert [(x['parent'], x['at'], x.get('part')) for x in record['events']] == expected_events
                assert all(x['event'] == ('commit' if arm == 'atomic_P4' else 'retire_group') for x in record['events'])
            assert record['max_correction_payload_bytes'] == expected_payload
            if arm == 'progressive_P4':
                assert all(x['retained_correction_bytes'] == 0 for x in record['memory_trace'])
            if arm != 'private_progressive_P4':
                for kind in ['raw', 'latents', 'video']:
                    item = record[kind]
                    assert Path(item['path']).stat().st_size == item['bytes'] and sha(Path(item['path'])) == item['sha256']
                    verified.append(item)
                pixels[arm] = torch.load(record['raw']['path'], map_location='cpu', weights_only=True, mmap=True)
                latents[arm] = torch.load(record['latents']['path'], map_location='cpu', weights_only=True, mmap=True)
                assert tuple(pixels[arm].shape) == (972, 512, 1024, 3) and pixels[arm].dtype == torch.uint8
                assert len(latents[arm]) == 243 and torch.isfinite(latents[arm]).all()
                for i, row in enumerate(record['rows']):
                    assert tensor_sha(pixels[arm][i * 4:(i + 1) * 4]) == row['rgb_sha256']
                    assert tensor_sha(latents[arm][i]) == row['latent_sha256']
                    blocks_checked += 1
                probe = json.loads(subprocess.check_output([str(R / 'native/bin/ffprobe'), '-v', 'error',
                    '-select_streams', 'v:0', '-show_entries', 'stream=width,height,nb_frames,r_frame_rate',
                    '-of', 'json', record['video']['path']], text=True))['streams'][0]
                assert (probe['width'], probe['height'], int(probe['nb_frames']), probe['r_frame_rate']) == (1024, 512, 972, '60/1')
                if record['reused_baseline_media']:
                    old = json.loads(Path(record['old_record_path']).read_text())
                    assert not record['old_row_mismatches'] and record['old_final_KV_exact']
                    for row, prev in zip(prefix['rows'] + record['rows'], old['rows'], strict=True):
                        assert all(row[k] == v for k, v in prev.items())
                    assert record['raw']['path'] == old['raw'] and record['video']['sha256'] == old['video_sha256']
                media.append(dict(episode=episode, arm=arm, frames=972, fps=60,
                    video=record['video'], raw=record['raw'], latents=record['latents'],
                    reused_baseline_media=record['reused_baseline_media'],
                    old_row_mismatch_count=len(record['old_row_mismatches'])))
            else:
                assert record['raw'] is None and record['video'] is None and record['latents'] is None
            results[(episode, arm)] = record
            verified.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
            memories.append({k: record[k] for k in ['episode', 'arm', 'max_correction_payload_bytes',
                'sampled_owned_highwater_bytes', 'sampled_scratch_highwater_bytes', 'max_old_slots',
                'diagnostic_allocated_peak_bytes', 'diagnostic_reserved_peak_bytes']})
        a = results[(episode, 'progressive_P4')]
        b = results[(episode, 'private_progressive_P4')]
        for key in ['rows', 'final_state_signature', 'correction_hashes', 'events']:
            assert a[key] == b[key], (episode, key)
        exact_blocks += 243
        input_keys = ['index', 'buttons', 'mouse_dx', 'frame_timestamp', 'noise_sha256',
                      'rng_before', 'rng_after', 'cpu_rng_before', 'cpu_rng_after']
        for arm in ['native_P4', 'atomic_P4', 'private_progressive_P4']:
            other = results[(episode, arm)]
            assert all(all(x[k] == y[k] for k in input_keys) for x, y in zip(a['rows'], other['rows'], strict=True))
        current = {}
        for candidate, reference in [('progressive_P4', 'native_P4'), ('atomic_P4', 'native_P4'),
                                     ('progressive_P4', 'atomic_P4')]:
            rows = []
            for i in range(243):
                rows.append(dict(index=137 + i,
                    RGB=contrast(pixels[candidate][4 * i:4 * (i + 1)], pixels[reference][4 * i:4 * (i + 1)]),
                    latent=contrast(latents[candidate][i], latents[reference][i])))
            current[(candidate, reference)] = rows
            detailed.append(dict(episode=episode, candidate=candidate, reference=reference, rows=rows))
            contrasts.append(dict(episode=episode, candidate=candidate, reference=reference,
                RGB_MAE=stats([x['RGB']['mean_abs'] for x in rows]),
                latent_relative_L2=stats([x['latent']['relative_L2'] for x in rows])))
        p = current[('progressive_P4', 'native_P4')]
        a = current[('atomic_P4', 'native_P4')]
        trajectory.append(dict(episode=episode, blocks=243,
            progressive_closer_to_native_RGB_MAE=sum(x['RGB']['mean_abs'] < y['RGB']['mean_abs'] for x, y in zip(p, a)),
            progressive_closer_to_native_latent_L2=sum(x['latent']['relative_L2'] < y['latent']['relative_L2'] for x, y in zip(p, a)),
            interpretation='Descriptive trajectory proximity; not a quality preference, acceptability label or independent-sample success rate.'))
        del pixels, latents
        gc.collect()
    assert blocks_checked == 1458 and exact_blocks == 486 and groups_checked == 1440
    assert len(media) == 6 and not torch.cuda.is_initialized()
    new_raw = [x for x in verified if x['path'].startswith(str(B) + '/') and x['path'].endswith('.pt')]
    result = dict(status='completed_continuation21_analysis', protocol_sha256=PROTOCOL_SHA,
        checks=dict(common_prefix_blocks=272, arm_generated_blocks=1944, total_generated_blocks=2216,
            verified_visible_RGB_latent_blocks=blocks_checked, exact_same_visibility_blocks=exact_blocks,
            correction_groups_checked=groups_checked, correction_tensor_hashes_checked=groups_checked * 6,
            same_input_noise_all_arms=True, all_tasks_drained=True, CUDA_initialized=False),
        memory=memories, numerical_contrasts=contrasts, trajectory_proximity=trajectory, media=media,
        new_raw_tensor_bytes=sum(x['bytes'] for x in new_raw),
        reused_baseline_clips=sum(x['reused_baseline_media'] for x in media),
        human_Q_status='pending_new_batch; no numerical score substituted',
        timing_scope='Offline capture and hashing, no serviceFPS, deadline-tail or intended-local-presentation claim.',
        review_ready=True)
    O.mkdir(exist_ok=False)
    write(O / 'summary.json', result)
    write(O / 'numerical_details.json', dict(contrasts=detailed))
    write(O / 'manifest.json', dict(source_files=manifest['files'], verified_artifacts=verified,
        status_sha256=sha(B / 'status.json'), numerical_details_sha256=sha(O / 'numerical_details.json')))
    print(json.dumps(dict(status=result['status'], checks=result['checks'],
                         reused_baseline_clips=result['reused_baseline_clips'], new_raw_tensor_bytes=result['new_raw_tensor_bytes'])))


if __name__ == '__main__':
    main()
