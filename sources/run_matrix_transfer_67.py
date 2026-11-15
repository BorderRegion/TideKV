"""One finite fresh-input confirmation; no result-dependent repetitions."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_transfer_67'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    B.mkdir(exist_ok=False)
    p=json.loads((D/'Matrix_Transfer_67_protocol.json').read_text())
    assert shutil.disk_usage(R).free > 20*1024**3
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    (B/'protocol.json').write_bytes((D/'Matrix_Transfer_67_protocol.json').read_bytes())
    (B/'sources').mkdir()
    for name,h in p['research_source_sha256'].items():
        assert sha(D/name)==h,name
        (B/'sources'/name).write_bytes((D/name).read_bytes())
    status=dict(status='running_transfer67',pid=os.getpid(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
        child_pid=None,phase='capture',jobs=[],monitor_interval_seconds=1800,goal_complete=False)
    def save():
        tmp=B/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(B/'status.json')
    save()
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
    child=None
    def run(name,cmd,timeout):
        nonlocal child
        for file,h in p['research_source_sha256'].items():assert sha(D/file)==h,file
        with (B/(name+'.log')).open('x') as f:
            child=subprocess.Popen(cmd,cwd=D,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            status.update(child_pid=child.pid,active_id=name,
                child_start_ticks=Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]);save()
            rc=child.wait(timeout=timeout)
        child=None;status['child_pid']=None;save()
        assert rc==0,(name,rc)
    try:
        run('capture',[str(R/'.venv/bin/python'),'-u',str(D/'capture_matrix_transfer_67.py')],900)
        cap=json.loads((R/'runs/matrix_transfer_67_capture/status.json').read_text());assert cap['status']=='completed'
        status.update(phase='model_workers',capture_status_sha256=sha(R/'runs/matrix_transfer_67_capture/status.json'));save()
        for ep in p['episodes']:
            out=B/ep['id']
            cmd=[str(R/'.venv/bin/python'),'-u',str(D/'probe_matrix_transfer_67.py'),
                '--resources',str(R/'resources'),'--scene',ep['scene'],'--episode-id',ep['id'],
                '--preset','rtx5080-sage','--steps','1000,500','--first-steps','1000,500','--out',str(out)]
            run(ep['id'],cmd,2400)
            result=json.loads((out/'status.json').read_text());assert result['status']=='completed_transfer67'
            status['jobs'].append(dict(id=ep['id'],returncode=0,status_sha256=sha(out/'status.json'),command=cmd));save()
        status.update(status='GPU_complete_awaiting_audit',phase='CPU_audit');save()
        run('audit',[str(R/'.venv/bin/python'),str(D/'analyze_matrix_transfer_67.py')],300)
        result=R/'reports/TideKV_Matrix_Transfer_67/summary.json'
        status.update(status='completed_transfer67_batch',phase='terminal',active_id=None,
            summary_sha256=sha(result),ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
    except BaseException:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        status.update(status='failed_transfer67_batch',error=traceback.format_exc(),child_pid=None);save();raise


if __name__=='__main__':main()
