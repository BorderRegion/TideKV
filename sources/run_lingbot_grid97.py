import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import os
import datetime
from complete_lingbot_baseline_probes_01 import environment, R, PYTHON, RESEARCH

p=argparse.ArgumentParser()
p.add_argument('folder')
args=p.parse_args()
folder=R/'runs'/args.folder
folder.mkdir(exist_ok=False)
env=environment(True)
names=('probe_lingbot_grid97','run_lingbot_grid97','lingbot_grid97_protocol','lingbot_grid97_recovery',
       'lingbot_candidate_checkpoint_01','lingbot_cancellable_control_01','lingbot_retry_position_95',
       'lingbot_kv_journal_01','lingbot_kv_restore_kernel_01','lingbot_timed_input_01')
state=dict(pid=os.getpid(),started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           source_sha256={n:hashlib.sha256((RESEARCH/(n+'.py')).read_bytes()).hexdigest() for n in names})
def save():
    f=folder/'status.tmp'
    f.write_text(json.dumps(state,indent=2))
    f.replace(folder/'status.json')
save()
for scene in ('00','01','02'):
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    with (folder/f'scene{scene}.log').open('w') as log:
        proc=subprocess.Popen([str(PYTHON),str(RESEARCH/'probe_lingbot_grid97.py'),'--scene',scene,'--out',str(folder/f'scene{scene}')],
                              env=env,cwd=RESEARCH,stdout=log,stderr=subprocess.STDOUT)
        state.update(status='running',scene=scene,child=proc.pid)
        save()
        code=proc.wait()
        if code:
            state.update(status='failed',returncode=code)
            save()
            raise SystemExit(code)
state.update(status='completed',child=None)
save()
