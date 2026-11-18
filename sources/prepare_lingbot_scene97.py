"""Stage the next numbered official Lingbot scene and encode its prompt on the experiment host."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/ws/work/kv_video_exp')
ASSETS = ROOT / 'resources/lingbot_local_realtime_01'
OUT = ROOT / 'runs/tidekv_grid97_scene02'
REV = '1895d300d8ac936401689b26389f51cbd36530eb'


BLOBS = {'image.jpg': '3059d4ab5aefd0e749550c554c0e37933fb57732', 'intrinsics.npy': '1018fc8d0aa5f62165355398699e8d3e8811c053', 'prompt.txt': '24393113e52c270a4ebfcbd8307eadbf6cc0bfeb'}

def check_blob(path, name):
    payload=path.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(payload)).encode()+bytes([0])+payload).hexdigest()==BLOBS[name]

def prepare():
    import torch
    from lingbot.impl.pipeline import LingbotUMT5TextEncoderConfig
    from prepared_lingbot_text_01 import PreparedPromptEncoder
    from PIL import Image
    import numpy as np
    if (OUT/'receipt.json').exists():
        receipt = json.loads((OUT/'receipt.json').read_text())
        for artifact in receipt['files']+[receipt['embedding']]:
            assert digest(Path(artifact['path'])) == artifact['sha256']
        return
    folder = ASSETS/'examples/02'
    folder.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    files = []
    for name in ['image.jpg', 'intrinsics.npy', 'prompt.txt']:
        path = folder/name
        url = f'https://raw.githubusercontent.com/Robbyant/lingbot-world-v2/{REV}/examples/02/{name}'
        temp = OUT/(name+'.partial')
        if path.exists():
            check_blob(path,name)
            temp=path
        else:
            subprocess.run(['curl','-6','-fsSL','--connect-timeout','8','--max-time','30','--max-filesize','2500000','--output',str(temp),url],check=True)
            check_blob(temp,name)
        if name=='image.jpg':
            with Image.open(temp) as im: im.verify()
        elif name=='intrinsics.npy':
            arr=np.load(temp, allow_pickle=False)
            assert arr.size%4==0 and np.isfinite(arr).all()
        else:
            assert len(temp.read_text().strip())>10
        if path!=temp: os.replace(temp,path)
        files.append(dict(path=str(path),bytes=path.stat().st_size,sha256=digest(path),url=url))
    prompt=' '.join((folder/'prompt.txt').read_text().splitlines()[0].split())
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    encoder=LingbotUMT5TextEncoderConfig(model_id_or_local_path=str(ASSETS/'text')).setup().to('cuda').eval()
    with torch.inference_mode():
        vector=encoder([prompt]).cpu()
    assert tuple(vector.shape)==(1,512,4096) and vector.dtype==torch.bfloat16 and torch.isfinite(vector).all()
    assert torch.equal(PreparedPromptEncoder(prompt,vector)([prompt]),vector)
    dest=OUT/'scene02.pt';torch.save(dict(prompt=prompt,embedding=vector),dest)
    receipt=dict(scene='02',revision=REV,transport='See transfer receipt; official Git blobs verified before use',selected='next numbered official example before benchmarking',files=files,
                 downloaded_bytes=sum(f['bytes'] for f in files),embedding=dict(path=str(dest),sha256=digest(dest)),weights_downloaded=0)
    temp=OUT/'receipt.tmp';temp.write_text(json.dumps(receipt,indent=2)+'\n');os.replace(temp,OUT/'receipt.json')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    prepare()
