"""CPU-only remote imports and frozen scheduling contract before GPU launch."""
import json,os,subprocess,sys
from pathlib import Path
import torch
import probe_waypoint_ordinary_calendar_45 as probe
import analyze_waypoint_ordinary_calendar_45 as analyzer
from probe_waypoint_confirmation_08 import sha

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    assert probe.PROTOCOL_SHA==analyzer.PROTOCOL_SHA==sha(probe.D/'Waypoint_Ordinary_Calendar_45_protocol.json')
    preparation=json.loads((probe.D/'Waypoint_Ordinary_Calendar_45_preparation.json').read_text())
    checked={}
    for item in preparation['files']:
        assert sha(probe.D/item['name'])==item['sha256'],item['name']
        checked[item['name']]=item['sha256']
    result=subprocess.run([sys.executable,str(probe.D/'check_waypoint_ordinary_calendar_45.py')],capture_output=True,text=True,check=True)
    contract=json.loads(result.stdout)
    assert contract['status']=='passed_calendar45_CPU_contract' and not torch.cuda.is_initialized()
    old=json.loads((probe.R/'runs/waypoint_compact_history_43/status.json').read_text())
    assert old['status']=='completed_history43' and old['sampler_pid'] is None
    output=dict(status='passed_calendar45_remote_CPU_import',protocol_sha256=probe.PROTOCOL_SHA,source_sha256=checked,contract=contract,CUDA_initialized=False)
    with (probe.D/'Waypoint_Ordinary_Calendar_45_preflight.json').open('x') as f:json.dump(output,f,indent=2);f.write('\n')
    print(json.dumps(output))
if __name__=='__main__':main()
