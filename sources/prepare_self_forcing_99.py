"""Fetch exactly one pinned Self Forcing checkpoint. The payload requires IPv6."""
import concurrent.futures
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

SIZE=5_676_252_553
DIGEST='a0413986d9734e02c09504e1520f5697ba6df731bb2f0f35577485e9cc8f56a3'
DISCOVERY='https://www.modelscope.cn/models/AI-ModelScope/Self-Forcing/resolve/master/checkpoints/self_forcing_dmd.pt'
ROOT=Path('/home/ws/work/kv_video_exp/resources/self_forcing99')
PART=16*1024**2

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def get_cdn():
    req=urllib.request.Request(DISCOVERY,headers={'Range':'bytes=0-0'})
    try:
        with urllib.request.build_opener(NoRedirect).open(req,timeout=15):
            raise RuntimeError('Expected a separate CDN endpoint')
    except urllib.error.HTTPError as exc:
        assert exc.code in (301,302,307,308)
        url=exc.headers['location']
        assert urllib.parse.urlsplit(url).hostname.endswith('.modelscope.cn')
        return url

def get_part(index):
    start=index*PART
    end=min(SIZE,start+PART)-1
    p=ROOT/f'{index:04}.part'
    if p.exists() and p.stat().st_size==end-start+1:return
    for attempt in range(4):
        tmp=p.with_suffix('.partial')
        prior=tmp.stat().st_size if tmp.exists() else 0
        if prior==end-start+1:
            tmp.rename(p)
            return
        if prior>end-start+1:raise RuntimeError('invalid prior range length')
        fragment=p.with_suffix('.fragment')
        headers=p.with_suffix('.headers')
        proc=subprocess.run(['curl','-6','-fsS','--connect-timeout','8','--max-time','120',
             '--range',f'{start+prior}-{end}','--max-filesize',str(end-start-prior+1),
             '--dump-header',str(headers),'-o',str(fragment),'-w','%{http_code} %{remote_ip}',cdn],capture_output=True,text=True)
        header=headers.read_text().lower() if headers.exists() else ''
        correct=f'content-range: bytes {start+prior}-{end}/{SIZE}' in header
        if correct and proc.stdout.startswith('206 ') and ':' in proc.stdout.split()[-1] and fragment.exists():
            if fragment.stat().st_size>end-start-prior+1:raise RuntimeError('oversized range')
            with tmp.open('ab') as dst,fragment.open('rb') as src:
                while block:=src.read(1024**2):dst.write(block)
            if tmp.stat().st_size==end-start+1:
                tmp.rename(p)
                fragment.unlink()
                headers.unlink(missing_ok=True)
                return
        fragment.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
        print('range retry',index,attempt,proc.returncode,proc.stdout[:64],flush=True)
        time.sleep(attempt+1)
    raise RuntimeError(f'IPv6 payload unavailable at range {index}')

def main():
    global cdn
    ROOT.mkdir(parents=True,exist_ok=True)
    dest=ROOT/'self_forcing_dmd.pt'
    if dest.exists():
        with dest.open('rb') as f:
            import hashlib
            assert hashlib.file_digest(f,'sha256').hexdigest()==DIGEST
        return
    cdn=get_cdn()
    count=(SIZE+PART-1)//PART
    get_part(0)
    print('first IPv6 part verified',PART,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i,_ in enumerate(ex.map(get_part,range(1,count)),1):
            if i%12==0:print('complete ranges',i+1,'of',count,flush=True)
    output=dest.with_suffix('.joining')
    digest=sha256()
    with output.open('wb') as dst:
        for i in range(count):
            with (ROOT/f'{i:04}.part').open('rb') as f:
                while b:=f.read(4*1024**2):
                    digest.update(b)
                    dst.write(b)
    assert output.stat().st_size==SIZE and digest.hexdigest()==DIGEST
    output.replace(dest)
    for i in range(count):(ROOT/f'{i:04}.part').unlink()
    receipt=dict(sha256=DIGEST,bytes=SIZE,payload_transport='curl -6, per-range IPv6 peer and Content-Range verified',payload_host=urllib.parse.urlsplit(cdn).hostname,
       huggingface_commit='2f8b779212da279d212c22a509b66ad6552f350e',file='gdhe17/Self-Forcing/checkpoints/self_forcing_dmd.pt')
    (ROOT/'download.json').write_text(json.dumps(receipt,indent=2))
    print('complete',DIGEST,flush=True)

if __name__=='__main__':main()
