"""CPU frozen samples from the R60 published-history outputs; no generation."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from flashdreams.infra.runner_io import video_tensor_to_uint8


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    torch.set_num_threads(1)
    raw=a.run/'status.json';s=json.loads(raw.read_text())
    assert s['status']=='completed_paper_window'
    assert [r['arm'] for r in s['runs']]==['native_merged','tf_merged','prefix1_merged']
    out=a.run/'fixed_frame_screen';out.mkdir(exist_ok=False)
    sheet=Image.new('RGB',(5*320,3*212),'#f4f4f4');draw=ImageDraw.Draw(sheet)
    samples=[]
    for row,r in enumerate(s['runs']):
        source=Path(r['fixed_frames']['path']);assert sha(source)==r['fixed_frames']['sha256']
        video=torch.load(source,map_location='cpu',weights_only=True)
        assert video.shape==(5,3,480,832) and torch.isfinite(video).all()
        pixels=video_tensor_to_uint8(video,layout='tchw')
        for col,(number,pixel) in enumerate(zip(r['fixed_frames']['frames'],pixels)):
            image=Image.fromarray(pixel);path=out/f'{r["arm"]}_frame{number:03d}.png';image.save(path)
            draw.text((col*320+4,row*212+5),f'{r["arm"]} | frame {number}',fill='black')
            sheet.paste(image.resize((320,185),Image.Resampling.LANCZOS),(col*320,row*212+25))
            samples.append(dict(arm=r['arm'],frame=number,path=str(path),sha256=sha(path),bytes=path.stat().st_size))
    path=out/'fixed_frame_audit.jpg';sheet.save(path,quality=91)
    assert not torch.cuda.is_initialized()
    result=dict(schema='external95_published_history_fixed_screen/v1',GPU_used=False,
        source_status_sha256=sha(raw),script_sha256=sha(Path(__file__)),samples=samples,
        contact_sheet=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size),
        scope='Five frozen sample frames per three continuous modest-yaw sequences; diagnostic only, not full-motion or human-Q acceptance.')
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
