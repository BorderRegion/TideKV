"""Run with the existing remote Torch Python and CUDA_VISIBLE_DEVICES=''."""
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import probe_waypoint_compact_history_43 as probe
import analyze_waypoint_compact_history_43 as analyzer
from probe_waypoint_confirmation_08 import sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    assert Path.cwd().resolve() == probe.D.resolve()
    assert probe.PROTOCOL_SHA == analyzer.PROTOCOL_SHA == sha(probe.D / 'Waypoint_Compact_History_43_protocol.json')
    preparation = json.loads((probe.D / 'Waypoint_Compact_History_43_preparation.json').read_text())
    audit=json.loads((probe.D/'Waypoint_Euler_23_CPU_audit.json').read_text())
    history=json.loads((probe.D/'Waypoint_Extended_History_38_CPU_audit.json').read_text())
    compact=json.loads((probe.D/'Waypoint_Compact_GPU_42_summary.json').read_text())
    assert compact['status']=='passed_compact42_GPU_qualification_audited' and compact['processes_terminal']
    assert history['status']=='passed_extended_history38_CPU_audit' and not history['CUDA_initialized']
    assert audit['status']=='passed_CPU_Euler_subset23_audit' and not audit['CUDA_initialized']
    for item in audit['sources']:
        assert sha(Path(item['path']))==item['sha256']
    checked = {}
    for item in preparation['files']:
        assert sha(probe.D / item['name']) == item['sha256'], item['name']
        checked[item['name']] = item['sha256']
    result = subprocess.run([sys.executable, str(probe.D / 'check_waypoint_compact_history_43.py')],
        capture_output=True, text=True, check=True)
    contract = json.loads(result.stdout)
    assert contract['status'] == 'passed_history43_CPU_accounting' and not torch.cuda.is_initialized()
    output = dict(status='passed_history43_remote_CPU_import', protocol_sha256=probe.PROTOCOL_SHA,
                  source_sha256=checked, contract=contract, CUDA_initialized=False)
    target = probe.D / 'Waypoint_Compact_History_43_preflight.json'
    with target.open('x') as f:
        json.dump(output, f, indent=2)
        f.write('\n')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
