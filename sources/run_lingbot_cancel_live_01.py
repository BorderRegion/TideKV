"""Wait for the real cancellation correctness job, audit, then run live controls."""
import argparse
import datetime
import os
from pathlib import Path
import subprocess
import time
import traceback
import complete_lingbot_baseline_probes_01 as h

B=h.R/'runs/lingbot_cancel_live_01'


def proc(pid):
    p=Path('/proc')/str(pid)
    try:
        stat=(p/'stat').read_text().rsplit(')',1)[1].split()
        if stat[0]=='Z':return None
        return stat[19],(p/'cmdline').read_bytes()
    except FileNotFoundError:return None


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True)
    p.add_argument('--batch-name',default='lingbot_cancel_live_01')
    p.add_argument('--correctness-root',type=Path,default=h.R/'runs/lingbot_predecode_cancel_01')
    p.add_argument('--input-schedule',choices=['periodic','irregular'],default='periodic');a=p.parse_args()
    assert a.batch_name.startswith('lingbot_cancel_live_') and '/' not in a.batch_name
    assert a.correctness_root.is_relative_to(h.R/'runs')
    B=h.R/'runs'/a.batch_name
    B.mkdir(exist_ok=False);h.B=B
    h.state=dict(status='running',pid=os.getpid(),jobs=[],goal_complete=False,
        waiting_for_pid=a.wait_pid,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());h.save()
    try:
        identity=proc(a.wait_pid)
        if identity is not None:
            assert b'run_lingbot_predecode_cancel_01.py' in identity[1]
            while proc(a.wait_pid)==identity:time.sleep(30)
        correctness=a.correctness_root
        assert h.read(correctness/'status.json')['status']=='completed_predecode_cancellation_batch'
        subprocess.run([str(h.PYTHON),str(h.RESEARCH/'audit_lingbot_predecode_cancel_01.py'),
            '--root',str(correctness),'--output',str(B/'correctness_audit.json')],check=True)
        env=h.environment(expandable=True)
        env.update(FLASHDREAMS_NVTX='0',FLASHDREAMS_SYNC_AND_PROFILE='0',TORCH_LOGS='recompiles')
        for scene in ['00','01']:
            folder=B/f'scene{scene}'
            h.run_child(f'scene{scene}','probe_lingbot_cancel_live_01.py',
                ['--scene',scene,'--output',folder,'--correctness-root',correctness,
                 '--correctness-proof',B/'correctness_audit.json','--input-schedule',a.input_schedule],env,folder/'status.json')
        h.state.update(status='completed_actual_arrival_cancellation_batch',active=None);h.save()
        subprocess.run([str(h.PYTHON),str(h.RESEARCH/'analyze_lingbot_cancel_live_01.py'),
            '--root',str(B),'--output',str(B/'live_analysis.json')],check=True)
    except BaseException:h.state.update(status='failed',error=traceback.format_exc());h.save();raise
