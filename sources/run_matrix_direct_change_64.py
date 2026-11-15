"""Sequential bounded direct-change qualification, stop on first failure."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_direct_change_64'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def main():
    B.mkdir(exist_ok=False);(B/'sources').mkdir()
    protocol=D/'Matrix_Direct_Change_64_protocol.json';p=json.loads(protocol.read_text())
    shutil.copyfile(protocol,B/'protocol.json')
    for n,h in p['research_source_sha256'].items():
        assert sha(D/n)==h;shutil.copyfile(D/n,B/'sources'/n)
    state=dict(status='running_direct_change64_batch',pid=os.getpid(),jobs=[],child_pid=None,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(B/'status.json',state)
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for scene in p['scenes']:
        command=[str(R/'.venv/bin/python'),'-u',str(D/'probe_matrix_direct_change_64.py'),
            '--resources',str(R/'resources'),'--scene',scene,'--preset','rtx5080-sage',
            '--steps','1000,500','--first-steps','1000,500','--out',str(B/scene)]
        with (B/(scene+'.log')).open('wb') as log:
            child=subprocess.Popen(command,cwd=D,env=env,stdout=log,stderr=subprocess.STDOUT)
            state.update(active_scene=scene,child_pid=child.pid,
                child_start_ticks=Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()[19])
            write(B/'status.json',state);rc=child.wait()
        result=json.loads((B/scene/'status.json').read_text()) if (B/scene/'status.json').exists() else {}
        state['jobs'].append(dict(scene=scene,returncode=rc,result_status=result.get('status'),
            result_sha256=sha(B/scene/'status.json') if (B/scene/'status.json').exists() else None))
        state.update(child_pid=None);write(B/'status.json',state)
        if rc or result.get('status')!='completed_direct_change64':
            state['status']='failed_direct_change64_batch';write(B/'status.json',state);return
    state.update(status='completed_direct_change64_batch',active_scene=None,
        GPU_ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write(B/'status.json',state)
    with (B/'CPU_analysis.log').open('wb') as log:
        child=subprocess.Popen([str(R/'.venv/bin/python'),'-u',str(D/'analyze_matrix_direct_change_64.py')],
            cwd=D,env=env,stdout=log,stderr=subprocess.STDOUT)
        state.update(audit_pid=child.pid,
            audit_start_ticks=Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()[19])
        write(B/'status.json',state);rc=child.wait()
    summary=R/'reports/TideKV_Matrix_Direct_Change_64/summary.json'
    state.update(audit_pid=None,audit_returncode=rc,
        status='completed_and_audited_direct_change64' if rc==0 else 'failed_CPU_audit_direct_change64',
        summary_sha256=sha(summary) if summary.exists() else None,
        ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(B/'status.json',state)
if __name__=='__main__':main()
