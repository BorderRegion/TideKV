"""CPU-only remote imports and frozen scheduling contract before GPU launch."""
import json,os,subprocess,sys
from pathlib import Path
import torch
import probe_waypoint_freshness_repeat_52 as probe
import analyze_waypoint_freshness_repeat_52 as analyzer
from probe_waypoint_confirmation_08 import sha

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    assert probe.PROTOCOL_SHA==analyzer.PROTOCOL_SHA==sha(probe.D/'Waypoint_Freshness_Repeat_52_protocol.json')
    preparation=json.loads((probe.D/'Waypoint_Freshness_Repeat_52_preparation.json').read_text())
    checked={}
    for item in preparation['files']:
        assert sha(probe.D/item['name'])==item['sha256'],item['name']
        checked[item['name']]=item['sha256']
    result=subprocess.run([sys.executable,str(probe.D/'check_waypoint_freshness_repeat_52.py')],capture_output=True,text=True,check=True)
    contract=json.loads(result.stdout)
    assert contract['status']=='passed_repeat52_CPU_contract' and not torch.cuda.is_initialized()
    old=json.loads((probe.R/'runs/waypoint_compact_history_43/status.json').read_text())
    assert old['status']=='completed_history43' and old['sampler_pid'] is None
    qualified=json.loads((probe.R/'reports/Waypoint_Liveness_48/summary.json').read_text())
    assert qualified['status']=='completed_liveness48_CPU_audit' and qualified['feasibility']['eligible_for_one_frozen_live_comparison']
    gate_test=subprocess.run([sys.executable,str(probe.D/'check_waypoint_review50_gate_52.py')],capture_output=True,text=True,check=True)
    gate_contract=json.loads(gate_test.stdout)
    assert gate_contract['status']=='passed_review50_gate52_CPU_contract'
    from waypoint_review50_gate_52 import NAME,read_review50
    gate_present=(probe.D/NAME).exists()
    if gate_present:read_review50(probe.D)
    output=dict(status='passed_repeat52_remote_CPU_import',protocol_sha256=probe.PROTOCOL_SHA,source_sha256=checked,contract=contract,gate_contract=gate_contract,review50_eligible_at_preflight=gate_present,CUDA_initialized=False)
    with (probe.D/'Waypoint_Freshness_Repeat_52_preflight.json').open('x') as f:json.dump(output,f,indent=2);f.write('\n')
    print(json.dumps(output))
if __name__=='__main__':main()
