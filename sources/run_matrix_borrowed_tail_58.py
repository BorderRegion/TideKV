"""Repeated two-scene confirmation with the ordinary preparation control."""
import json
import os
from pathlib import Path
import subprocess
import traceback
from launch_facts import digest_file

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
B=R/'runs/matrix_borrowed_tail_58'


def main():
    B.mkdir(exist_ok=False)
    status=dict(monitor_interval_seconds=1800,status='running_borrowed_tail58_batch',pid=os.getpid(),
                child_pid=None,jobs=[],goal_complete=False)
    def save():
        tmp=B/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n')
        tmp.replace(B/'status.json')
    save()
    try:
        protocol=D/'Matrix_Borrowed_Tail_58_protocol.json'
        p=json.loads(protocol.read_text());(B/'protocol.json').write_bytes(protocol.read_bytes())
        cpu=R/p['CPU_qualification']['path'];assert digest_file(cpu)==p['CPU_qualification']['sha256']
        assert json.loads(cpu.read_text())['status']=='passed'
        (B/'sources').mkdir()
        for name,sha in p['research_source_sha256'].items():
            assert digest_file(D/name)==sha
            (B/'sources'/name).write_bytes((D/name).read_bytes())
        env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                                        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
        for scene in p['scenes']:
            for name,sha in p['research_source_sha256'].items(): assert digest_file(D/name)==sha
            out=B/scene
            cmd=[str(R/'.venv/bin/python'),'-u',str(D/'probe_matrix_borrowed_tail_58.py'),
                '--resources',str(R/'resources'),'--scene',scene,'--preset','rtx5080-sage',
                '--steps','1000,500','--first-steps','1000,500','--out',str(out)]
            with (B/(scene+'.log')).open('x') as log:
                child=subprocess.Popen(cmd,cwd=D,env=env,stdout=log,stderr=subprocess.STDOUT)
                status.update(child_pid=child.pid,active_scene=scene,child_start_ticks=Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]);save()
                code=child.wait(timeout=2400)
            result=json.loads((out/'status.json').read_text())
            status['jobs'].append(dict(scene=scene,returncode=code,result_status=result['status'],
                        result_sha256=digest_file(out/'status.json'),command=cmd))
            status['child_pid']=None;save()
            assert code==0 and result['status']=='completed_borrowed_tail58'
        status.update(status='completed_borrowed_tail58_batch',active_scene=None);save()
    except BaseException:
        status.update(status='failed_borrowed_tail58_batch',error=traceback.format_exc())
        save();raise


if __name__=='__main__':main()
