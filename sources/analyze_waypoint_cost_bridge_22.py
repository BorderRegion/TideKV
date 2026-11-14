"""Existing-data CPU audit of diagnostic21 versus uninstrumented cost22 outputs."""
import argparse
import gc
import json
from pathlib import Path
import torch
from waypoint_cost_metrics_22 import sha, stats
from probe_waypoint_consumer_deferral_19 import tensor_sha
from probe_waypoint_confirmation_08 import write

R = Path('/home/ws/work/kv_video_exp')
O = R / 'reports/Waypoint_Cost_Bridge_22'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest21-sha', required=True)
    parser.add_argument('--manifest22-sha', required=True)
    args = parser.parse_args()
    assert not torch.cuda.is_initialized() and not O.exists()
    m21 = R / 'reports/Waypoint_Continuation_21/manifest.json'
    m22 = R / 'reports/Waypoint_Cost_22/manifest.json'
    assert sha(m21) == args.manifest21_sha and sha(m22) == args.manifest22_sha
    old_files = {x['path']: x for x in json.loads(m21.read_text())['verified_artifacts']}
    new_files = {x['path']: x for x in json.loads(m22.read_text())['files']}
    summaries, details, source_rows = [], [], []
    for episode, ordinals in [(466, [0, 1, 3]), (467, [11, 10, 8])]:
        for arm, ordinal in zip(('native_P4', 'atomic_P4', 'progressive_P4'), ordinals, strict=True):
            op = R / f'runs/waypoint_continuation_21/{episode}_{arm}.json'
            np = R / f'runs/waypoint_cost_22/run{ordinal}.json'
            assert sha(op) == old_files[str(op)]['sha256'] and sha(np) == new_files[str(np)]['sha256']
            old, new = json.loads(op.read_text()), json.loads(np.read_text())
            assert old['episode'] == new['episode'] == episode and old['arm'] == new['arm'] == arm
            old_rgb = torch.load(old['raw']['path'], weights_only=True, map_location='cpu', mmap=True)
            old_latent = torch.load(old['latents']['path'], weights_only=True, map_location='cpu', mmap=True)
            new_data = torch.load(new['raw_outputs']['path'], weights_only=True, map_location='cpu', mmap=True)
            by_index = {r['index']: r for r in old['rows']}
            rows = []
            for j, n in enumerate(new['rows']):
                i = n['index']
                o = by_index[i]
                assert all(n[k] == o[k] for k in ('buttons', 'mouse_dx', 'noise_sha256'))
                a, b = new_data['rgb'][j], old_rgb[(i - 137) * 4:(i - 136) * 4]
                x, y = new_data['latent'][j], old_latent[i - 137]
                assert tensor_sha(a) == n['rgb_sha256'] and tensor_sha(b) == o['rgb_sha256']
                assert tensor_sha(x) == n['latent_sha256'] and tensor_sha(y) == o['latent_sha256']
                df = a.float() - b.float()
                dz = x.float() - y.float()
                rows.append(dict(index=i, RGB_exact=torch.equal(a, b), latent_exact=torch.equal(x, y),
                    RGB_MAE=float(df.abs().mean()), RGB_RMSE=float(df.square().mean().sqrt()),
                    latent_relative_L2=float(dz.norm() / y.float().norm().clamp_min(1e-12))))
            summaries.append(dict(episode=episode, arm=arm, blocks=len(rows), all_input_noise_exact=True,
                RGB_exact_blocks=sum(r['RGB_exact'] for r in rows), latent_exact_blocks=sum(r['latent_exact'] for r in rows),
                first_RGB_difference=next((r['index'] for r in rows if not r['RGB_exact']), None),
                first_latent_difference=next((r['index'] for r in rows if not r['latent_exact']), None),
                RGB_MAE=stats([r['RGB_MAE'] for r in rows]),
                latent_relative_L2=stats([r['latent_relative_L2'] for r in rows])))
            details.append(dict(episode=episode, arm=arm, rows=rows))
            source_rows.extend([old_files[str(op)], new_files[str(np)]])
            del old_rgb, old_latent, new_data, a, b, x, y, df, dz
            gc.collect()
    assert not torch.cuda.is_initialized()
    result = dict(status='completed_existing_cost22_bridge_audit', new_GPU_runs=0,
        compared_block_pairs=384, raw_block_versions_hashchecked=768, CUDA_initialized=False,
        conditions=summaries, scope='Numerical comparison of existing tensors; no humanQ, mechanism-cause or crossprocess bitidentity assumption.',
        next='Keep22 cost and21 quality scopes explicit. Investigate the arithmetic origin only with a causal, separately frozen test if required; do not rerun to force hashes.')
    O.mkdir()
    write(O / 'summary.json', result)
    write(O / 'details.json', dict(conditions=details))
    write(O / 'manifest.json', dict(source_records=source_rows, manifest21_sha256=args.manifest21_sha,
        manifest22_sha256=args.manifest22_sha, analyzer_sha256=sha(Path(__file__)),
        verification='Every used old/newRGB andlatent block hash matched pinned records; dataoutside140..203 was not reread.'))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
