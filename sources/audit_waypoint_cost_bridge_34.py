"""Quantify existing32/33 output differences on CPU; never infer human quality."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

R = Path('/home/ws/work/kv_video_exp')
D = R/'research'
OUT = R/'reports/Waypoint_Cost_Bridge_34'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not torch.cuda.is_initialized() and not OUT.exists()
    torch.set_num_threads(4)
    protocol_path = D/'Waypoint_Cost_Bridge_34_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    assert sha(Path(__file__)) == protocol['source_sha256']
    for path, expected in protocol['metadata_sha256'].items():
        assert sha(Path(path)) == expected, path
    summary33 = json.loads((R/'reports/Waypoint_Cost_P8_33/summary.json').read_text())
    assert summary33['status'] == 'completed_costP8_33_CPU_audit'
    rows, pairs, manifest = [], [], []
    for ordinal in [0, 2, 6, 8]:
        p33 = R/f'runs/waypoint_cost_p8_33/run{ordinal}.json'
        new = json.loads(p33.read_text())
        p32 = R/f"runs/waypoint_complete_p8_32/{new['episode']}_{new['arm']}.json"
        old = json.loads(p32.read_text())
        assert new['repeat'] == 0 and new['normal_start_sha256'] == old['normal_start_sha256']
        for record in [old, new]:
            spec = record['raw']; path = Path(spec['path'])
            assert path.stat().st_size == spec['bytes'] and sha(path) == spec['sha256']
            manifest.append(spec)
        a = torch.load(old['raw']['path'], map_location='cpu', mmap=True, weights_only=False)
        b = torch.load(new['raw']['path'], map_location='cpu', mmap=True, weights_only=False)
        oldrows = {row['index']: row for row in old['rows']}
        selected = []
        for i, row in enumerate(new['rows']):
            index = row['index']; j = index-161
            assert old['rows'][j]['index'] == index
            assert row['noise_sha256'] == oldrows[index]['noise_sha256']
            rgb_a = a['rgb'][4*j:4*j+4].numpy()
            rgb_b = b['rgb'][i].numpy()
            delta = rgb_b.astype(np.int16)-rgb_a.astype(np.int16)
            latent_a, latent_b = a['latents'][j].float(), b['latent'][i].float()
            dlatent = latent_b-latent_a
            rgb_exact = bool(np.all(delta == 0))
            latent_exact = bool(torch.equal(latent_a, latent_b))
            assert rgb_exact == (row['rgb_sha256'] == oldrows[index]['rgb_sha256'])
            assert latent_exact == (row['latent_sha256'] == oldrows[index]['latent_sha256'])
            result = dict(episode=new['episode'], arm=new['arm'], index=index,
                rgb_exact=rgb_exact, latent_exact=latent_exact,
                rgb_MAE_255=float(np.abs(delta).mean()),
                rgb_RMSE_255=float(np.sqrt(np.square(delta.astype(np.float32)).mean())),
                rgb_max_absolute=int(np.abs(delta).max()),
                rgb_changed_channel_fraction=float(np.count_nonzero(delta)/delta.size),
                latent_MAE=float(dlatent.abs().mean()),
                latent_max_absolute=float(dlatent.abs().max()),
                latent_relative_L2=float(torch.linalg.vector_norm(dlatent)/torch.linalg.vector_norm(latent_a)))
            rows.append(result); selected.append(result)
        differences = [row for row in selected if not row['rgb_exact']]
        pairs.append(dict(episode=new['episode'], arm=new['arm'], blocks=len(selected),
            exact_RGB_blocks=sum(row['rgb_exact'] for row in selected),
            exact_latent_blocks=sum(row['latent_exact'] for row in selected),
            first_RGB_difference=None if not differences else differences[0]['index'],
            metrics={key:dict(mean=float(np.mean([row[key] for row in selected])),
                             maximum=max(row[key] for row in selected),last=selected[-1][key])
                     for key in ['rgb_MAE_255','rgb_RMSE_255','rgb_changed_channel_fraction',
                                 'latent_MAE','latent_relative_L2']}))
        del a,b
    assert len(rows) == 256 and not torch.cuda.is_initialized()
    result = dict(status='completed_existing_raw_CPU_bridge34', protocol_sha256=sha(protocol_path),
        process_pid=os.getpid(), pairs=pairs, blocks=256, CUDA_initialized=False,
        new_generation_blocks=0, media_transfer_bytes=0, human_quality_inferred=False,
        interpretation='Descriptive paired numerical differences between existing32 reviewed output and33 clean timing output. No quality threshold, no perceptual-equivalence inference, no root-cause attribution.')
    OUT.mkdir()
    for name, value in [('summary.json', result), ('rows.json', rows), ('manifest.json',dict(raw_files=manifest))]:
        (OUT/name).write_text(json.dumps(value, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
