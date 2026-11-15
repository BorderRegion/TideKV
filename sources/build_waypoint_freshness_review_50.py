"""Two blind paired continuous cases, encoded and kept on5080."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import zipfile

R=Path('/home/ws/work/kv_video_exp')
B=R/'runs/waypoint_freshness_calendar_49'
O=R/'review_packages/Waypoint_Freshness_Review_50'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def render(data):
    template=Path(__file__).with_name('waypoint_freshness_review_50.html').read_text()
    assert template.count('__DATA__')==1
    return template.replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('</','<\\/'))


def main():
    import torch
    assert not torch.cuda.is_initialized()
    summary_path=R/'reports/Waypoint_Freshness_Calendar_49/summary.json'
    summary=json.loads(summary_path.read_text())
    assert summary['status']=='completed_freshness49_analysis'
    assert summary['raw_RGB_frames_hashchecked']==6000
    decision=json.loads((R/'research/Waypoint_Freshness_Calendar_49_decision.json').read_text())
    assert decision['eligible_for_new_FP8_review'] and decision['summary_sha256']==sha(summary_path)
    assert not O.exists() and not O.with_suffix('.zip').exists()
    O.mkdir();(O/'media').mkdir()
    identity=dict(summary_sha256=sha(summary_path),builder_sha256=sha(Path(__file__)),
        template_sha256=sha(Path(__file__).with_name('waypoint_freshness_review_50.html')),
        encoding=dict(codec='libx264',crf=18,pixel_format='yuv420p',fps=60,frames=900))
    package_id=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    from analyze_lingbot_continuous_playout_01 import replay
    records={}
    for a in summary['runs']:
        p=B/f"run{a['ordinal']}.json";r=json.loads(p.read_text())
        assert len(r['rows'])==375 and r['tasks_drained']
        records[(r['episode'],r['policy'])]=(p,r)
    assert len(records)==4
    rng=random.Random(2026111550)
    episodes=[466,467];rng.shuffle(episodes)
    cases,private,proofs=[],[],[]
    for ordinal,ep in enumerate(episodes,1):
        arms=['ordinary','rob'];rng.shuffle(arms)
        cid=f'case{ordinal:02d}';case=dict(id=cid,frames=900,fps=60,controls={})
        mapping={};sideproofs=[]
        for side,arm in zip('AB',arms,strict=True):
            rp,record=records[(ep,arm)];raw=record['raw_frames'];p=Path(raw['path'])
            assert p.stat().st_size==raw['bytes'] and sha(p)==raw['sha256']
            data=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
            origin=record['origin_ns']
            chunks=[dict(index=136,released_ns=origin-1,frames=1,input={'consumed_ids':[],'admitted_ns':origin-1})]+[dict(index=r['index'],released_ns=r['publication']['published_ns'],frames=4,input=r['input']) for r in record['rows']]
            displayed,drops,peak=replay(chunks,origin,'fifo4',0,25,60)
            selected=[x for x in displayed if origin+9*10**9<=x['released_ns']<origin+24*10**9]
            assert len(selected)==900 and all(not x['repeated'] for x in selected)
            assert not any(origin+9*10**9<=x['at_ns']<origin+24*10**9 for x in drops)
            case['controls'][side]=[dict(buttons=x['input']['buttons'],mouse_dx=x['input']['mouse_dx']) for x in selected]
            rgb=[data[x['key'][0]-137][x['key'][1]] for x in selected]
            assert all(x.shape==(512,1024,3) and x.dtype==torch.uint8 for x in rgb)
            path=O/'media'/f'{cid}_{side}.mp4'
            cmd=[str(R/'tools/flashdreams-ffmpeg-01/bin/ffmpeg'),'-hide_banner','-loglevel','error',
                '-f','rawvideo','-pixel_format','rgb24','-video_size','1024x512','-framerate','60',
                '-i','pipe:0','-an','-c:v','libx264','-threads','4','-crf','18','-pix_fmt','yuv420p',str(path)]
            child=subprocess.Popen(cmd,stdin=subprocess.PIPE)
            try:
                for frame in rgb:child.stdin.write(frame.numpy().tobytes())
                child.stdin.close();assert child.wait()==0
            except BaseException:
                child.kill();child.wait();raise
            probe=json.loads(subprocess.check_output([str(R/'native/bin/ffprobe'),'-v','error',
                '-select_streams','v:0','-show_entries','stream=width,height,nb_frames,r_frame_rate',
                '-of','json',str(path)],text=True))['streams'][0]
            assert (probe['width'],probe['height'],int(probe['nb_frames']),probe['r_frame_rate'])==(1024,512,900,'60/1')
            case[side]=str(path.relative_to(O));mapping[side]=arm
            proof=dict(side=side,selected_display_keys=[x['key'] for x in selected],window_seconds=[9,24],phase=0,record_sha256=sha(rp),raw=raw,video_sha256=sha(path),probe=probe)
            sideproofs.append(proof);proofs.append(proof)
            del data,rgb
        cases.append(case);private.append(dict(id=cid,episode=ep,mapping=mapping,proofs=sideproofs))
    data=dict(package_id=package_id,cases=cases)
    (O/'index.html').write_text(render(data),encoding='utf-8')
    (O/'review_manifest.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    (O/'README.txt').write_text('完整解压后打开index.html。本批两组A/B，共四条15秒视频，固定取各次运行第9至24秒的900个显示时隙。各侧使用相同外部动作时间表，但实际接收时刻略不同，页面分别显示控制，运动轨迹不要求完全重合。判断画面、连续性和动作是否仍可接受，特别留意快速转向和后半段退化。1最差5最好，数值评分可选；接受性包含可接受、勉强可接受、不可接受、无法判断。可以直接文字反馈。此次新输出不继承32评分；浏览器回放不用于判断毫秒级性能。导出文件waypoint_freshness_review_50_labels.json。\n',encoding='utf-8')
    mapping_path=O.with_name(O.name+'_private_mapping.json')
    with mapping_path.open('x') as f:
        json.dump(dict(package_id=package_id,identity=identity,cases=private),f,indent=2);f.write('\n')
    files=[dict(path=str(p.relative_to(O)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file()]
    (O/'file_manifest.json').write_text(json.dumps(dict(package_id=package_id,files=files),indent=2)+'\n')
    for p in O.iterdir():
        if p.is_file() and p.suffix in ['.html','.json','.txt']:
            t=p.read_text();assert not any(a in t for a in ['native_P8','liveness_P8','private_mapping'])
    archive=O.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x') as z:
        for p in sorted(O.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(O)),compress_type=zipfile.ZIP_STORED if p.suffix=='.mp4' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.endswith('.mp4')])==4
        assert not any('private_mapping' in n or n.endswith('.pt') for n in z.namelist())
    assert not torch.cuda.is_initialized()
    result=dict(status='built_freshness_review50',package_id=package_id,cases=2,unique_clips=4,
        frames_per_clip=876,fps=60,seconds_per_clip=15.,archive=str(archive),archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive),directory=str(O),private_mapping=str(mapping_path),
        encoding=identity['encoding'],transferred=False,human_feedback_received=False,
        checks=dict(CPU_only=True,all_prespecified_window_slots_included=True,media_probe=True,archive_CRC=True,
                    public_hashes=True,private_mapping_excluded=True))
    report=R/'reports/Waypoint_Freshness_Review_50';report.mkdir(exist_ok=False)
    (report/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
