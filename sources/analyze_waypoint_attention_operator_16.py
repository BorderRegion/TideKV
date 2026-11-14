"""Audit the one frozen operator attempt; never infer model throughput."""
import hashlib
import json
from pathlib import Path

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_attention_operator_16'
O = R / 'reports/Waypoint_Attention_Operator_16'
PROTOCOL_SHA = 'bbc4ae8124541801e1b60422207bd076f30f32556b9c403cb1ee4273e6cea74a'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    state = json.loads((B / 'status.json').read_text())
    assert state['status'] == 'completed_operator16_qualification'
    assert json.loads((B / 'summary.json').read_text()) == state
    assert not Path(f"/proc/{state['pid']}").exists(), 'Inspect exact process before analysis'
    protocol_path = B / 'sources/Waypoint_Attention_16_Operator_protocol.json'
    assert sha(protocol_path) == PROTOCOL_SHA
    protocol = json.loads(protocol_path.read_text())
    manifest = json.loads((B / 'source_manifest.json').read_text())
    for f in manifest['files']: assert sha(Path(f['frozen_path'])) == f['sha256']
    assert len(state['cases']) == 6
    for i, (case, expected) in enumerate(zip(state['cases'], protocol['budget']['cases'], strict=True)):
        assert all(case[k] == v for k, v in expected.items()) and case['ordinal'] == i
        count = 8704 if case['history'] == 128 and case['frame'] % 8 else 8192
        assert case['selected_tokens'] == count
        assert case['cold_rejected'] and case['repeat_exact'] and case['canonical_state_unchanged']
        for key in ['native_to_reference', 'candidate_to_reference']:
            assert case[key]['relative_L2'] <= .01 and case[key]['max_abs'] <= .03
    dispatch = json.loads((B / 'dispatch.json').read_text())
    assert dispatch['backend_flags'] == dict(flash=True, math=False, efficient=False, cudnn=False)
    assert dispatch['flash_forward_names'] and sha(B / 'operator_trace.json') == dispatch['trace_sha256']
    trace = json.loads((B / 'operator_trace.json').read_text())
    names = sorted({e['name'] for e in trace['traceEvents'] if e.get('cat') == 'kernel'})
    assert names == dispatch['kernel_names']
    out = dict(status='completed_operator16_analysis', protocol_sha256=PROTOCOL_SHA,
        cases=state['cases'], backend_flags=dispatch['backend_flags'], actual_flash_forward_names=dispatch['flash_forward_names'],
        candidate_reference_relative_L2_range=[min(r['candidate_to_reference']['relative_L2'] for r in state['cases']),
            max(r['candidate_to_reference']['relative_L2'] for r in state['cases'])],
        source_state_unchanged_all_cases=True, candidate_repeats_exact_all_cases=True,
        raw_trace_bytes=(B / 'operator_trace.json').stat().st_size,
        next='Prepare one bounded actualmodel correctness/cost qualification; no speedup orhumanQclaim from thisoperator test.',
        actualmodel_runs=0, speedup_measured=False)
    O.mkdir(exist_ok=False)
    (O / 'summary.json').write_text(json.dumps(out, indent=2) + '\n')
    paths=[B / n for n in ['status.json','summary.json','source_manifest.json','environment.json','dispatch.json','operator_trace.json']]+[Path(__file__)]
    (O / 'manifest.json').write_text(json.dumps({'files':[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in paths]},indent=2)+'\n')
    print(json.dumps(dict(status=out['status'], cases=6, candidate_reference_relative_L2_range=out['candidate_reference_relative_L2_range'],
        actual_flash_forward_names=out['actual_flash_forward_names'], actualmodel_runs=0)))


if __name__ == '__main__': main()
