"""Postprocess a finished paired grid; qualify a native paged kernel outside timed runs."""
import os
from pathlib import Path
import subprocess
import sys

source=Path(__file__).resolve().parent
root=Path.home()/"work/kv_video_exp"
research=root/"research"
sys.path.insert(0,str(research))
from complete_lingbot_baseline_probes_01 import environment

batch=source.parent/sys.argv[1]
assert (batch/"completed.json").exists()
small=batch/"summary"
lingbot=root/"envs/flashdreams-lingbot-01/bin/python"
env=environment(True)
env["FLASHINFER_NO_DOWNLOAD"]="1"
env["PYTHONPATH"]=str(research)+os.pathsep+env.get("PYTHONPATH","")
subprocess.run([lingbot,source/"analyze.py",batch,small,"--research",research],check=True,env=env)
sample=batch/"native_layer_input.pt"
result=small/"direct_kernel.json"
if not result.exists():
    assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    if not sample.exists():
        subprocess.run([lingbot,source/"check_native_kernel.py","capture",sample],check=True,env=env,cwd=research)
    subprocess.run([Path.home()/"vllm-repro/bin/python",source/"check_native_kernel.py","compare",sample,"--result",result],
                   check=True,env=env,cwd=research)
