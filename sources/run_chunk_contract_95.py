"""Run the two predeclared configuration diagnoses sequentially on the5080."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);a=p.parse_args()
    assert a.output.is_relative_to('/home/ws/work/kv_video_exp/runs')
    a.output.mkdir(exist_ok=False)
    protocol=json.loads(a.protocol.read_text())
    state=dict(status='running_chunk_contract_pair',pid=os.getpid(),jobs=[],created_utc=now(),
               protocol=protocol,protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
               source_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                              for n in ['run_chunk_contract_95.py','probe_chunk_contract_95.py']},
               performance_eligible=False,human_quality_accepted=False)
    def save():
        state['updated_utc']=now();tmp=a.output/'status.tmp'
        tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(a.output/'status.json')
    save()
    try:
        for length in protocol['arm_order']:
            assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            out=a.output/f'length{length}'
            command=[sys.executable,str(Path(__file__).with_name('probe_chunk_contract_95.py')),
                     '--length',str(length),'--output',str(out)]
            with (a.output/f'length{length}.log').open('xb') as log:
                child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                job=dict(length=length,pid=child.pid,command=command,started_utc=now())
                state['jobs'].append(job);state['active_length']=length;save()
                job['returncode']=child.wait();job['finished_utc']=now()
            path=out/'status.json';result=json.loads(path.read_text()) if path.exists() else {}
            job['result_status']=result.get('status','missing');save()
            assert job['returncode']==0 and job['result_status']=='completed_chunk_contract',job
            row=result['runs'][0]
            job.update(initial_noise_shape=row['initial_noise_shape'],initial_noise_sha256=row['initial_noise_sha256'],
                       image_sha256=row['image_sha256'],frames=row['frames'],samples=row['samples'])
            save()
        first,second=state['jobs']
        for key in ['initial_noise_shape','initial_noise_sha256','image_sha256','frames']:
            assert first[key]==second[key],key
        state.update(status='completed_chunk_contract_pair',active_length=None,initial_noise_bank_equal=True)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc());raise
    finally:save()


if __name__=='__main__':main()
