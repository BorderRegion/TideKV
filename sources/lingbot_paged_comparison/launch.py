"""Keep all raw trace and compilation files on the experiment GPU host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path.home()/'work/kv_video_exp'
sys.path.insert(0,str(ROOT/'research'))
from complete_lingbot_baseline_probes_01 import environment
src=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--fixed-only',action='store_true');a=p.parse_args()
    dest=src.parent/a.name
    dest.mkdir(exist_ok=False)
    procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if procs.strip():raise RuntimeError('GPU already in use: '+procs)
    env=environment(True)
    env['PYTHONPATH']=str(ROOT/'research')+os.pathsep+env.get('PYTHONPATH','')
    env['HF_HUB_OFFLINE']='1'
    stages=[('fixed','00')]+([] if a.fixed_only else [('grid',s) for s in ['00','01','02']])
    for stage,scene in stages:
        name=stage+'_'+scene
        with (dest/(name+'.log')).open('x') as log:
            result=subprocess.run([ROOT/'envs/flashdreams-lingbot-01/bin/python',src/'run_comparison.py',dest/name,stage,scene],
                cwd=ROOT/'research',env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise SystemExit(result.returncode)
    (dest/'completed.json').write_text(json.dumps({'stages':stages,'finished_unix':time.time()}))
if __name__=='__main__':main()
