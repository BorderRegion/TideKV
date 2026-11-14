"""Two blind three-way cases; server-local links and one self-contained ZIP."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import zipfile

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_continuation_21'
O = R / 'review_packages/Waypoint_Continuation_Review_21'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def render(data):
    template = Path(__file__).with_name('waypoint_continuation_review_21.html').read_text()
    assert template.count('__DATA__') == 1
    return template.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('</', '<\\/'))


def main():
    summary_path = R / 'reports/Waypoint_Continuation_21/summary.json'
    summary = json.loads(summary_path.read_text())
    assert summary['status'] == 'completed_continuation21_analysis' and summary['review_ready']
    assert summary['checks']['exact_same_visibility_blocks'] == 486
    status = json.loads((B / 'status.json').read_text())
    assert status['status'] == 'completed_continuation21'
    records, proofs = {}, []
    for m in summary['media']:
        key = (m['episode'], m['arm'])
        path = B / f'{key[0]}_{key[1]}.json'
        d = json.loads(path.read_text())
        assert d['video'] == m['video'] and d['frames'] == 972 and d['fps'] == 60
        video = Path(m['video']['path'])
        assert sha(video) == m['video']['sha256']
        probe = json.loads(subprocess.check_output([str(R / 'native/bin/ffprobe'), '-v', 'error',
            '-select_streams', 'v:0', '-show_entries', 'stream=width,height,nb_frames,r_frame_rate',
            '-of', 'json', str(video)], text=True))['streams'][0]
        assert (probe['width'], probe['height'], int(probe['nb_frames']), probe['r_frame_rate']) == (1024, 512, 972, '60/1')
        records[key] = d
        proofs.append(dict(episode=key[0], arm=key[1], record_sha256=sha(path), video_sha256=sha(video), probe=probe))
    assert len(records) == 6
    identity = dict(summary_sha256=sha(summary_path), builder_sha256=sha(Path(__file__)),
        template_sha256=sha(Path(__file__).with_name('waypoint_continuation_review_21.html')), sources=proofs)
    package_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    assert not O.exists() and not O.with_suffix('.zip').exists()
    O.mkdir()
    (O / 'media').mkdir()
    rng = random.Random(2026111521)
    episodes = [466, 467]
    rng.shuffle(episodes)
    cases, private = [], []
    for ordinal, episode in enumerate(episodes, 1):
        arms = ['native_P4', 'atomic_P4', 'progressive_P4']
        ref = records[(episode, arms[0])]['rows']
        keys = ['index', 'buttons', 'mouse_dx', 'frame_timestamp', 'noise_sha256', 'rng_before', 'rng_after']
        for arm in arms[1:]:
            rows = records[(episode, arm)]['rows']
            assert all(all(x[k] == y[k] for k in keys) for x, y in zip(ref, rows, strict=True))
        rng.shuffle(arms)
        cid = f'case{ordinal:02d}'
        c = dict(id=cid, frames=972, fps=60,
                 controls=[dict(buttons=x['buttons'], mouse_dx=x['mouse_dx']) for x in ref])
        mapping = {}
        for side, arm in zip(['A', 'B', 'C'], arms, strict=True):
            d = records[(episode, arm)]
            rel = f'media/{cid}_{side}.mp4'
            # Same filesystem: an additional name, not another copy of the video.
            os.link(d['video']['path'], O / rel)
            assert sha(O / rel) == d['video']['sha256']
            c[side] = rel
            mapping[side] = arm
        cases.append(c)
        private.append(dict(id=cid, episode=episode, mapping=mapping))
    data = dict(package_id=package_id, cases=cases)
    (O / 'index.html').write_text(render(data), encoding='utf-8')
    (O / 'review_manifest.json').write_text(json.dumps(data, indent=2) + '\n')
    (O / 'README.txt').write_text('完整解压后离线打开 index.html。本批两组三路，共六条完整16.2秒、60FPS视频。分数1最差、5最好，可接受性单独评价，也可选无法判断。复合Q权重可调，缺失分项不补分，不自动判定可接受。请只做本批内比较，完成后导出 waypoint_continuation_review_21_labels.json。原始评分、权重及接受性都会保留。本包用于画面行为评审，不代表生成速度或实机输入延迟。\n', encoding='utf-8')
    mapping_path = O.with_name(O.name + '_private_mapping.json')
    with mapping_path.open('x') as f:
        json.dump(dict(package_id=package_id, identity=identity, cases=private), f, indent=2)
        f.write('\n')
    files = [dict(path=str(p.relative_to(O)), bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(O.rglob('*')) if p.is_file()]
    (O / 'file_manifest.json').write_text(json.dumps(dict(package_id=package_id, files=files), indent=2) + '\n')
    for p in O.glob('*'):
        if p.is_file() and p.suffix in ['.html', '.json', '.txt']:
            text = p.read_text()
            assert not any(name in text for name in ['native_P4', 'atomic_P4', 'progressive_P4', 'private_progressive'])
    archive = O.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x') as z:
        for p in sorted(O.rglob('*')):
            if p.is_file():
                z.write(p, str(p.relative_to(O)), compress_type=zipfile.ZIP_STORED if p.suffix == '.mp4' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith('.mp4')]) == 6
        assert not any('private_mapping' in n or n.endswith('.pt') for n in z.namelist())
    result = dict(status='built_continuation_review21', package_id=package_id, cases=2, unique_clips=6,
        frames_per_clip=972, fps=60, archive=str(archive), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), directory=str(O), private_mapping=str(mapping_path),
        transferred=False, human_feedback_received=False, batch='21',
        checks=dict(archive_CRC=True, public_file_hashes=True, no_method_names_in_public=True,
                    no_private_mapping_or_raw_tensors=True, existing_media_linked_without_copy=True))
    report = R / 'reports/Waypoint_Continuation_Review_21'
    report.mkdir(exist_ok=False)
    (report / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
