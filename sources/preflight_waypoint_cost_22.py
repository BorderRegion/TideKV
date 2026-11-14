"""Run with the existing remote Torch Python and CUDA_VISIBLE_DEVICES=''."""
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import probe_waypoint_cost_22 as probe
import analyze_waypoint_cost_22 as analyzer
from waypoint_cost_metrics_22 import sha


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    assert Path.cwd().resolve() == probe.D.resolve()
    assert probe.PROTOCOL_SHA == analyzer.PROTOCOL_SHA == sha(probe.D / 'Waypoint_Cost_22_protocol.json')
    preparation = json.loads((probe.D / 'Waypoint_Cost_22_preparation.json').read_text())
    checked = {}
    for item in preparation['files']:
        assert sha(probe.D / item['name']) == item['sha256'], item['name']
        checked[item['name']] = item['sha256']
    result = subprocess.run([sys.executable, str(probe.D / 'check_waypoint_cost_22.py')],
        capture_output=True, text=True, check=True)
    contract = json.loads(result.stdout)
    assert contract['status'] == 'passed_cost22_CPU_contract' and not torch.cuda.is_initialized()
    output = dict(status='passed_cost22_remote_CPU_import', protocol_sha256=probe.PROTOCOL_SHA,
                  source_sha256=checked, contract=contract, CUDA_initialized=False)
    target = probe.D / 'Waypoint_Cost_22_preflight.json'
    with target.open('x') as f:
        json.dump(output, f, indent=2)
        f.write('\n')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
