"""Exactly-once sequential isolated operator/model qualification driver."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/waypoint_compact_gpu_42'


def main():
    assert Path.cwd().resolve()==D.resolve() and not B.exists()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    prep=json.loads((D/'Waypoint_Compact_GPU_42_preparation.json').read_text())
    for x in prep['files']:assert hashlib.sha256((D/x['name']).read_bytes()).hexdigest()==x['sha256']
    B.mkdir();(B/'sources').mkdir()
    for x in prep['files']:shutil.copyfile(D/x['name'],B/'sources'/x['name'])
    shutil.copyfile(D/'Waypoint_Compact_GPU_42_preparation.json',B/'source_manifest.json')
    state=dict(status='running_compact42_driver',pid=os.getpid(),
        proc_start_ticks=Path('/proc/self/stat').read_text().split(') ',1)[1].split()[19],
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),children=[])
    def save():(B/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    env=dict(os.environ,HF_HUB_OFFLINE='1',LOCAL_FILES_ONLY='1',PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1',CUDA_LAUNCH_BLOCKING='1',TORCHINDUCTOR_COMPILE_THREADS='4',
        TORCHINDUCTOR_CACHE_DIR=str(R/'cache/torchinductor-compact-qualification-42'),
        TRITON_CACHE_DIR=str(R/'cache/triton-compact-qualification-42'),
        PYTHONPATH=str(D/'Waypoint_Official_Source_01')+':'+str(D))
    state['selected_environment']={k:env[k] for k in ['CUDA_LAUNCH_BLOCKING','TORCHINDUCTOR_COMPILE_THREADS','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','PYTHONPATH']};save()
    try:
        for mode in ('operator','model'):
            with (B/(mode+'.log')).open('xb') as log:
                child=subprocess.Popen([str(R/'envs/world-engine-waypoint-01/bin/python'),str(D/'probe_waypoint_compact_gpu_42.py'),'--mode',mode],env=env,cwd=D,stdout=log,stderr=subprocess.STDOUT)
                row=dict(mode=mode,pid=child.pid);state['children'].append(row);save()
                row['exit_code']=child.wait();save()
            assert row['exit_code']==0,(mode,row)
            assert json.loads((B/mode/'status.json').read_text())['status']=='passed_compact42_'+mode
        state['status']='passed_compact42_GPU_qualification'
    except BaseException:
        state.update(status='failed_compact42_GPU_qualification',error=traceback.format_exc());raise
    finally:
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
        print(json.dumps({k:v for k,v in state.items() if k!='error'}))


if __name__=='__main__':main()
