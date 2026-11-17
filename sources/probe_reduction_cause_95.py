"""Replay only the first differing compiled reduction with observed configs.

Same raw inputs and exact generated arithmetic/signature; no model load or timing.
Artifacts stay remote. Does not change the existing kernel/autotune cache records.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import torch
import triton


def equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def source_for(row):
    name = row['kernel'].removesuffix('.run')
    tree = ast.parse(Path(row['module']).read_text())
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and ast.unparse(n.targets[0]) == name)
    return name, assignment.value.args[1].value


def main(args):
    status = json.loads((args.parent/'status.json').read_text())
    assert status['status'] == 'completed_first_chunk_diagnostic'
    rows = {r['arm']: r['compiled_prefix'][6] for r in status['runs']}
    native_row, ring_row = rows['native_repeat'], rows['ring']
    assert all(ring_row['exact'][f'actual_argument_{i}'] for i in [0, 1, 2])
    assert native_row['argument_metadata'] == ring_row['argument_metadata']
    configs = {arm: rows[arm]['launcher_configurations'][0]
               for arm in ['native_repeat', 'ring']}
    assert configs['native_repeat'] != configs['ring'], 'No config contrast to test'
    name, source = source_for(native_row)
    other_name, other_source = source_for(ring_row)
    assert (name, source) == (other_name, other_source)
    raw = torch.load(args.parent/'first_compiled_buffer_difference.pt',
                     map_location='cpu', weights_only=True)
    assert raw['row']['index'] == 6
    args.output.mkdir(exist_ok=False)
    kernel_path = args.output/'observed_reduction.py'
    kernel_path.write_text(source)
    namespace = {'__file__': str(kernel_path), '__name__': 'tidekv_reduction_probe'}
    exec(compile(source, str(kernel_path), 'exec'), namespace)
    kernel = namespace[name]
    kernel.save_cache_hook = None
    kernel.inductor_meta['force_disable_caches'] = True
    kernel.inductor_meta['coordinate_descent_tuning'] = False
    kernel.inductor_meta.pop('combo_tuning_groups', None)
    expected = {arm: [raw[arm][f'actual_argument_{i}'] for i in [4, 5, 6]]
                for arm in ['native', 'ring']}
    outputs = {}
    for label, cfg in configs.items():
        config = triton.Config(cfg['kwargs'], num_warps=cfg['num_warps'],
                               num_stages=cfg['num_stages'])
        result = kernel._precompile_config(config)
        kernel.compile_results = [result]
        kernel.launchers = [result.make_launcher()]
        for input_arm in ['native', 'ring']:
            inputs = [raw[input_arm][f'actual_argument_{i}'].to('cuda')
                      for i in [0, 1, 2]]
            out = [torch.empty_like(t, device='cuda') for t in expected['native']]
            meta = native_row['argument_metadata']
            kernel.run(*inputs, meta[3], *out, meta[7], meta[8],
                       stream=torch.cuda.current_stream().cuda_stream)
            outputs[(label, input_arm)] = [t.cpu() for t in out]
    native = outputs[('native_repeat', 'native')]
    ring = outputs[('ring', 'native')]
    results = dict(
        status='completed_reduction_cause_probe',
        parent=str(args.parent),
        kernel_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        observed_configs=configs,
        native_config_matches_observed_native=[equal(a, b) for a, b in zip(native, expected['native'])],
        ring_config_matches_observed_ring=[equal(a, b) for a, b in zip(ring, expected['ring'])],
        same_config_different_input_artifact_exact={label: all(equal(a, b) for a, b in zip(
            outputs[(label, 'native')], outputs[(label, 'ring')])) for label in configs},
        cross_config_exact=[equal(a, b) for a, b in zip(native, ring)],
        changed_FP8_elements=int((native[1].view(torch.uint8) != ring[1].view(torch.uint8)).sum()),
        total_FP8_elements=native[1].numel(),
        performance_eligible=False,
        scope='Causal first-reduction replay only; no fullmodel equivalence, quality or FPS claim.')
    results['configuration_difference_explains_observed_first_divergence'] = (
        all(results['native_config_matches_observed_native'])
        and all(results['ring_config_matches_observed_ring'])
        and all(results['same_config_different_input_artifact_exact'].values())
        and not all(results['cross_config_exact']))
    (args.output/'status.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
