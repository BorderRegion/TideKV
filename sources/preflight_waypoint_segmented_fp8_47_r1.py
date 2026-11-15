import json,os,subprocess,sys
import torch
import probe_waypoint_segmented_fp8_47_r1 as probe
from probe_waypoint_confirmation_08 import sha

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    assert probe.PROTOCOL_SHA==sha(probe.D/'Waypoint_Segmented_FP8_47_r1_protocol.json')
    prep=json.loads((probe.D/'Waypoint_Segmented_FP8_47_r1_preparation.json').read_text());checked={}
    for item in prep['files']:
        assert sha(probe.D/item['name'])==item['sha256'],item['name']
        checked[item['name']]=item['sha256']
    audit=json.loads((probe.D/'Waypoint_Segmented_FP8_47_CPU_audit.json').read_text())
    assert audit['status']=='passed_segmented47_CPU_contract' and not audit['CUDA_initialized']
    old=json.loads((probe.R/'runs/waypoint_ordinary_calendar_46/status.json').read_text())
    assert old['status']=='completed_calendar46' and old['sampler_pid'] is None
    output=dict(status='passed_segmented47_remote_CPU_import',protocol_sha256=probe.PROTOCOL_SHA,source_sha256=checked,contract=audit['status'],CUDA_initialized=False)
    with (probe.D/'Waypoint_Segmented_FP8_47_r1_preflight.json').open('x') as f:json.dump(output,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=output['status'],source_files=len(checked),CUDA_initialized=False)))
if __name__=='__main__':main()
