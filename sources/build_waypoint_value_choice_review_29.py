"""Encode all eight audited clips locally on5080 and build one blind ZIP."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import zipfile

R=Path('/home/ws/work/kv_video_exp')
B=R/'runs/waypoint_value_choice_29_r1'
O=R/'review_packages/Waypoint_Value_Choice_Review_29'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def render(data):
    s=Path(__file__).with_name('waypoint_value_choice_review_29.html').read_text()
    assert s.count('__DATA__')==1
    return s.replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('</','<\\/'))


def main():
    import torch
    summary_path=R/'reports/Waypoint_Value_Choice_29/summary.json'
    summary=json.loads(summary_path.read_text())
    assert summary['status']=='completed_value_choice29_independent_CPU_audit'
    assert summary['checks']['predecision_exact_pairs']==4
    assert not O.exists() and not O.with_suffix('.zip').exists()
    cases_order=[(ep,c) for ep in [466,467] for c in ['neutral','mouse_plus12']]
    rng=random.Random(2026111529)
    rng.shuffle(cases_order)
    identity=dict(summary_sha256=sha(summary_path),builder_sha256=sha(Path(__file__)),
                  template_sha256=sha(Path(__file__).with_name('waypoint_value_choice_review_29.html')))
    package_id=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    O.mkdir();(O/'media').mkdir()
    public,private=[],[]
    for ordinal,(episode,context) in enumerate(cases_order,1):
        cid=f'case{ordinal:02d}';actions=['F','S'];rng.shuffle(actions)
        c=dict(id=cid,frames=140,fps=60,common_prefix_frames=20)
        mapping={};proofs=[]
        for side,action in zip(['A','B'],actions,strict=True):
            record_path=B/f'{episode}_{context}_{action}.json'
            rec=json.loads(record_path.read_text());p=Path(rec['raw']['path'])
            assert sha(p)==rec['raw']['sha256']
            controls=[x['input'] for x in rec['rows']]
            if 'controls' in c:assert c['controls']==controls
            else:c['controls']=controls
            data=torch.load(p,map_location='cpu',weights_only=True)
            rgb=data['rgb'];assert tuple(rgb.shape)==(140,512,1024,3)
            rel=f'media/{cid}_{side}.mp4';out=O/rel
            command=[str(R/'tools/flashdreams-ffmpeg-01/bin/ffmpeg'),'-hide_banner','-loglevel','error',
                '-f','rawvideo','-pixel_format','rgb24','-video_size','1024x512','-framerate','60','-i','pipe:0',
                '-an','-c:v','libx264','-threads','4','-crf','20','-pix_fmt','yuv420p',str(out)]
            child=subprocess.Popen(command,stdin=subprocess.PIPE)
            try:
                for frame in rgb:child.stdin.write(frame.numpy().tobytes())
                child.stdin.close();assert child.wait()==0
            except BaseException:
                child.kill();child.wait();raise
            probe=json.loads(subprocess.check_output([str(R/'native/bin/ffprobe'),'-v','error','-select_streams','v:0',
                '-show_entries','stream=width,height,nb_frames,r_frame_rate','-of','json',str(out)],text=True))['streams'][0]
            assert (probe['width'],probe['height'],int(probe['nb_frames']),probe['r_frame_rate'])==(1024,512,140,'60/1')
            c[side]=rel;mapping[side]=action
            proofs.append(dict(side=side,record_sha256=sha(record_path),raw=rec['raw'],video_sha256=sha(out),probe=probe))
            del data,rgb
        public.append(c);private.append(dict(id=cid,episode=episode,context=context,mapping=mapping,proofs=proofs))
    data=dict(package_id=package_id,cases=public)
    (O/'index.html').write_text(render(data))
    (O/'review_manifest.json').write_text(json.dumps(data,indent=2)+'\n')
    (O/'README.txt').write_text('完整解压，打开index.html。本批四组A/B、共八段约2.33秒视频；前20帧共同前段，后120帧为主要比较区间。可重复播放，但结论只针对这个短窗口。画面、时序、动作响应1最差至5最好；可接受性独立记录，证据不足可选无法判断。只在本批比较，不沿用review21评分。导出waypoint_value_choice_review_29_labels.json，也接受逐组文字反馈。这不是实机速度测量。\n')
    p=O.with_name(O.name+'_private_mapping.json')
    with p.open('x') as f:json.dump(dict(package_id=package_id,identity=identity,cases=private),f,indent=2);f.write('\n')
    files=[dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file()]
    (O/'file_manifest.json').write_text(json.dumps(dict(package_id=package_id,files=files),indent=2)+'\n')
    for item in files:assert sha(O/item['path'])==item['sha256']
    for name in ['index.html','review_manifest.json','README.txt']:
        s=(O/name).read_text();assert not any(x in s for x in ['episode466','episode467','"action"','"mapping"','_neutral_F','_neutral_S'])
    archive=O.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x') as z:
        for p in sorted(O.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(O)),compress_type=zipfile.ZIP_STORED if p.suffix=='.mp4' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len([n for n in z.namelist() if n.endswith('.mp4')])==8
        assert not any('private_mapping' in n or n.endswith('.pt') for n in z.namelist())
    result=dict(status='built_value_choice_review29',package_id=package_id,cases=4,unique_clips=8,frames_per_clip=140,fps=60,
        seconds_per_clip=140/60,archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),
        private_mapping=str(O.with_name(O.name+'_private_mapping.json')),transferred=False,human_feedback_received=False,
        checks=dict(all_frames_included=True,media_probe=True,archive_CRC=True,public_hashes=True,private_mapping_excluded=True))
    report=R/'reports/Waypoint_Value_Choice_Review_29';report.mkdir(exist_ok=False)
    (report/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
