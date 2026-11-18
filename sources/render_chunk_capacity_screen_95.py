"""CPU-only fixed-frame diagnostic from existing remote RGB tensors.

No new generation, FPS measurement, human scores, or full-video transfer.
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from flashdreams.infra.runner_io import video_tensor_to_uint8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = args.run/'status.json'
    state = json.loads(raw.read_text())
    assert state['status'] == 'completed_fourframe_capacity'
    out = args.run/'fixed_frame_screen'
    out.mkdir(exist_ok=False)
    canvas = Image.new('RGB',(3*416,3*268),'#f4f4f4')
    draw = ImageDraw.Draw(canvas)
    records = []
    for row,arm in enumerate(['native4','tf','prefix1']):
        r = next(x for x in state['runs'] if x['round']==1 and x['arm']==arm)
        file = Path(r['last_RGB_chunk'])
        assert sha(file) == r['last_RGB_file_sha256']
        video = torch.load(file,map_location='cpu',weights_only=True)
        assert tuple(video.shape) == (16,3,480,832)
        assert torch.isfinite(video).all()
        frames = video_tensor_to_uint8(video,layout='tchw')
        for col,index in enumerate([0,7,15]):
            frame = Image.fromarray(frames[index])
            path = out/f'{arm}_frame{237+index:03d}.png'
            frame.save(path)
            draw.text((col*416+8,row*268+6),f'{arm} | frame {237+index}',fill='black')
            canvas.paste(frame.resize((416,240),Image.Resampling.LANCZOS),(col*416,row*268+28))
            records.append(dict(arm=arm,frame=237+index,path=str(path),sha256=sha(path),bytes=path.stat().st_size))
    sheet = out/'fixed_frame_audit.jpg'
    canvas.save(sheet,quality=92)
    assert not torch.cuda.is_initialized()
    result = dict(schema='external95_fourframe_capacity_visual_screen/v1',
        source_status_sha256=sha(raw),source_script_sha256=sha(Path(__file__)),
        samples=records,contact_sheet=dict(path=str(sheet),sha256=sha(sheet),bytes=sheet.stat().st_size),
        GPU_used=False,human_quality_accepted=False,
        scope='Three prespecified frames in the saved final chunk of three round1 static rollouts; no full-sequence/motion acceptance.')
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
