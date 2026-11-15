"""Wait on verified coordinator identity, audit once, never restart a batch."""
import argparse
import datetime
import json
import os
from pathlib import Path
import select
import subprocess
R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_consumer_query_59_r1';OUT=R/'reports/TideKV_Matrix_Consumer_Query_59_r1'
def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--ticks',required=True);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);state=dict(status='waiting',pid=os.getpid(),coordinator_pid=a.pid,coordinator_start_ticks=a.ticks)
    def save(**kw):
        state.update(kw,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        tmp=OUT/'watch.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(OUT/'watch.json')
    try:
        proc=Path('/proc',str(a.pid),'stat')
        if proc.exists():
            assert proc.read_text().rsplit(')',1)[1].split()[19]==a.ticks
            fd=os.pidfd_open(a.pid)
            try:save(handle='pidfd',handle_verified=True);select.select([fd],[],[])
            finally:os.close(fd)
        status=json.loads((B/'status.json').read_text());assert status['status']=='completed_consumer_query59_batch',status['status']
        save(status='auditing')
        r=subprocess.run([str(R/'.venv/bin/python'),str(D/'analyze_matrix_consumer_query_59_r1.py')],cwd=D,capture_output=True,text=True,timeout=180)
        (OUT/'audit_stdout.txt').write_text(r.stdout);(OUT/'audit_stderr.txt').write_text(r.stderr)
        assert r.returncode==0,r.stderr
        save(status='completed_and_audited')
    except BaseException as exc:
        save(status='failed_or_unqualified',error=repr(exc));raise
if __name__=='__main__':main()
