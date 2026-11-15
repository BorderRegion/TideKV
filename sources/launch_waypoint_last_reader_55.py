"""Launch the single frozen last-reader diagnostic on the authorized 5080."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'
ROOT=R/'runs/waypoint_last_reader_55'
LOG=R/'runs/waypoint_last_reader_55.launch.log'
RECEIPT=R/'runs/waypoint_last_reader_55.launch.json'
EXPECTED_PROTOCOL='cea9aca6e60d52939d8e40f4df509eca78af897a334a6dc9cd2d0690e7eb95c1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert Path.cwd().resolve()==D.resolve()
    assert not ROOT.exists() and not LOG.exists() and not RECEIPT.exists()
    assert shutil.disk_usage(R).free>20*2**30
    assert not subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout.strip()
    assert sha(D/'Waypoint_Last_Reader_55_protocol.json')==EXPECTED_PROTOCOL
    p=json.loads((D/'Waypoint_Last_Reader_55_preparation.json').read_text())
    assert p['protocol_sha256']==EXPECTED_PROTOCOL
    for e in p['files']:assert sha(D/e['name'])==e['sha256'],e['name']
    f=json.loads((D/'Waypoint_Last_Reader_55_preflight.json').read_text())
    assert f['status']=='passed_remote_CPU_import_and_source_pin' and not f['CUDA_initialized']
    overrides=dict(HF_HUB_OFFLINE='1',LOCAL_FILES_ONLY='1',PYTHONUNBUFFERED='1',
        PYTHONDONTWRITEBYTECODE='1',TORCHINDUCTOR_COMPILE_THREADS='4',TORCH_LOGS='recompiles',
        PYTORCH_ALLOC_CONF='expandable_segments:True',
        TORCHINDUCTOR_CACHE_DIR=str(R/'cache/torchinductor-compact-history-43'),
        TRITON_CACHE_DIR=str(R/'cache/triton-compact-history-43'),
        CUDA_CACHE_PATH=str(R/'cache/cuda-waypoint-official-01'),
        PYTHONPATH=str(D/'Waypoint_Official_Source_01')+':'+str(D))
    assert not os.environ.get('CUDA_LAUNCH_BLOCKING')
    receipt=dict(status='reserved',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=EXPECTED_PROTOCOL,preparation_sha256=sha(D/'Waypoint_Last_Reader_55_preparation.json'),
        launch_sha256=sha(Path(__file__)),probe_sha256=sha(D/'probe_waypoint_last_reader_55.py'),
        remote_root=str(ROOT),log=str(LOG),selected_environment=overrides)
    with RECEIPT.open('x') as out:json.dump(receipt,out,indent=2)
    try:
        with LOG.open('xb') as log:
            child=subprocess.Popen([str(R/'envs/world-engine-waypoint-01/bin/python'),str(D/'probe_waypoint_last_reader_55.py')],
                cwd=D,env={**os.environ,**overrides},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        receipt.update(status='launched',pid=child.pid,proc_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().split(') ',1)[1].split()[19])
    except BaseException:
        receipt['status']='launch_failed'
        raise
    finally:RECEIPT.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
