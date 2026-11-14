"""Verify existing quality09 media against archived records before new generation."""
import gc
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from probe_waypoint_consumer_deferral_19 import tensor_sha
from probe_waypoint_confirmation_08 import sha, write

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_confirmation_quality_09'
O = R / 'reports/Waypoint_Continuation_21_Reuse_Audit'
INPUTS = {
    466: (3, 'b1a1a2c9a5eca915414b53d5f24b0a42f0152a4d5ea0df8cd7f732ac8eb823fb'),
    467: (9, '0a0042876b5d8545338456a2c5076aa6802fdac8f21d0d6faf3e80ffc8167f71'),
}


def main():
    assert not torch.cuda.is_initialized()
    status = json.loads((B / 'status.json').read_text())
    assert status['status'] == 'completed_confirmation_quality09' and len(status['runs']) == 4
    mapping_path = R / 'review_packages/Waypoint_Confirmation_Review_09_private_mapping.json'
    archived = json.loads(mapping_path.read_text())['identity']['sources']
    results = []
    for item in status['runs']:
        episode, arm = item['episode'], item['arm']
        path = B / f'{episode}_{arm}.json'
        record = json.loads(path.read_text())
        proof = archived[str((episode, arm))]
        assert sha(path) == proof['run_sha256']
        ordinal, expected = INPUTS[episode]
        input_path = R / f'runs/waypoint_confirmation_08/run{ordinal}.json'
        assert sha(input_path) == expected
        provided = json.loads(input_path.read_text())
        supplied = {x['index']: x['input'] for x in provided['rows']}
        assert [x['index'] for x in record['rows']] == list(range(1, 380))
        rows = [x for x in record['rows'] if x['index'] >= 137]
        assert len(rows) == 243 and record['frames'] == 972
        for row in rows:
            assert row['frame_timestamp'] == row['index']
            for k in ['buttons', 'mouse_dx']:
                assert row[k] == supplied[row['index']][k]
        raw_path, video = Path(record['raw']), Path(record['video'])
        assert raw_path.stat().st_size == record['raw_bytes']
        frames = torch.load(raw_path, map_location='cpu', weights_only=True)
        assert tuple(frames.shape) == (972, 512, 1024, 3) and frames.dtype == torch.uint8
        assert all(tensor_sha(frames[4 * i:4 * (i + 1)]) == row['rgb_sha256'] for i, row in enumerate(rows))
        video_sha = sha(video)
        assert video_sha == proof['video_sha256'] == record['video_sha256']
        probe = json.loads(subprocess.check_output([str(R / 'native/bin/ffprobe'), '-v', 'error',
            '-select_streams', 'v:0', '-show_entries', 'stream=width,height,nb_frames,r_frame_rate',
            '-of', 'json', str(video)], text=True))['streams'][0]
        assert (probe['width'], probe['height'], int(probe['nb_frames']), probe['r_frame_rate']) == (1024, 512, 972, '60/1')
        results.append(dict(episode=episode, arm=arm, record_path=str(path), record_sha256=sha(path),
            input_path=str(input_path), input_sha256=expected, verified_blocks=243,
            raw=dict(path=str(raw_path), bytes=raw_path.stat().st_size, sha256=sha(raw_path)),
            video=dict(path=str(video), bytes=video.stat().st_size, sha256=video_sha), probe=probe))
        del frames
        gc.collect()
    assert not torch.cuda.is_initialized()
    summary = dict(status='completed_existing_media_reuse_audit21', sources=results,
        verified_raw_blocks=972, raw_bytes_verified=sum(x['raw']['bytes'] for x in results),
        archived_mapping_sha256=sha(mapping_path), audit_source_sha256=sha(Path(__file__)),
        new_GPU_runs=0, CUDA_initialized=False, media_transfer_bytes=0,
        decision='Old media is internally verified. Reuse remains conditional on exact newly generated same-engine baseline rows; no crossprocess equality assumed and no quality score inferred.')
    O.mkdir(exist_ok=False)
    write(O / 'summary.json', summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
