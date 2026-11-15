"""Read-only CPU inventory for a fixed-parent successor-information experiment.

Does not compute a selector, counterfactual output, quality score or GPU timing.
Large tensors are mmap'd on the experiment host and never returned to the client.
"""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import torch

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
OUT = R / 'reports/TideKV_Matrix_Consumer_Counterfactual_60'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert not OUT.exists(), 'Preserve an existing inventory'
    assert not torch.cuda.is_initialized()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R/'src/Matrix-Game-4', text=True).strip()
    clean = not subprocess.check_output(['git', 'status', '--porcelain'], cwd=R/'src/Matrix-Game-4', text=True).strip()
    assert commit == 'ced808a192c5ae26ea7b50ce2fb191fa64382650' and clean
    query_protocol = read(D/'Matrix_Consumer_Query_59_r1_protocol.json')
    dataset_protocol = read(D/'kv_policy_v3_protocol.json')
    cases = []
    for scene in ('ancient-egypt', 'racing'):
        root = R/'runs/matrix_causal_wavefront_02'/scene
        path = root/'dependency_capture.pt'
        digest = sha(path)
        assert digest == query_protocol['capture_sha256'][scene] == read(root/'capture.json')['sha256']
        cap = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        assert set(cap) == {'pre', 'calls', 'sink_rope_mode'}
        assert set(cap['pre']) == {'kv', 'cross', 'context'}
        assert set(cap['calls']) == {'A', 'B'}
        assert len(cap['pre']['kv']) == len(cap['pre']['cross']) == 30
        calls = {}
        for role, call in cap['calls'].items():
            calls[role] = {
                'keys': sorted(call), 'position': call['position'],
                'timestep': float(call['timestep']),
                'latent_shape': list(call['latent'].shape),
                'control_shape': None if call['control'] is None else list(call['control'].shape),
            }
        assert calls['A']['timestep'] == 0 and calls['B']['timestep'] == 1000
        assert calls['B']['position'] == calls['A']['position'] + 1
        ep = next(e for e in dataset_protocol['episodes'] if e['scene'] == scene and e['index'] == 8)
        dataset = R/'datasets/kv_policy_v3'/ep['id']
        complete = read(dataset/'COMPLETE.json')
        assert sha(dataset/'chunks.jsonl') == complete['chunks_sha256']
        rows = [json.loads(line) for line in (dataset/'chunks.jsonl').read_text().splitlines()]
        assert len(rows) == 97
        candidates = []
        for i in range(40, 50):
            name = f'chunk_{i:03}.npy'
            p = dataset/name
            assert p.exists()
            candidates.append(dict(chunk=i, frame_start=rows[i]['frame_start'],
                                   noise_seed=rows[i]['noise_seed'], bytes=p.stat().st_size,
                                   manifest_sha256=complete['array_sha256'][name]))
        historical = R/'runs/matrix_paired_KV_budget_02'/f'{scene}_e09_full30'
        status = read(historical/'status.json')
        historical_outputs = [p.name for p in sorted(historical.glob('*.pt'))]
        cases.append(dict(
            scene=scene, capture_path=str(path), capture_bytes=path.stat().st_size,
            capture_sha256=digest, pre_keys=sorted(cap['pre']), calls=calls,
            sink_rope_mode=cap['sink_rope_mode'], episode=ep,
            dataset_manifest_sha256=sha(dataset/'COMPLETE.json'),
            chunks_sha256=complete['chunks_sha256'], cached_input_chunks=candidates,
            historical_reference=dict(path=str(historical), status=status['status'],
                actual_runtime_steps=status['actual_runtime_steps'], raw_tensor_files=historical_outputs,
                generation_schedule='Alternating two steps on even chunks, one step on odd chunks; see frozen probe_matrix_paired_KV_budget_02.py.'),
            missing_from_pair_capture=['stream index/frame state', 'all generator states',
                'streaming encoder and decoder state', 'B second-denoise inputs and outputs',
                'post-B propagation', 'same-parent alternative successor conditions'],
            reuse_scope='A clean/B first-denoise pair exactness only; cached RGB inputs can regenerate a complete compatible native prefix.',
        ))
        del cap
    source_names = [
        'matrix_consumer_query_59_r1.py', 'probe_matrix_consumer_query_59_r1.py',
        'probe_matrix_causal_wavefront_02.py', 'probe_matrix_paired_KV_budget_02.py',
        'matrix_verification_kv_reference_01.py', 'rob_multistep_journal.py',
    ]
    result = dict(
        schema='matrix_consumer_counterfactual_coverage/v1',
        status='CPU_inventory_complete_no_GPU_experiment',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_sha256=sha(Path(__file__)), upstream_commit=commit, upstream_clean=clean,
        source_files_sha256={n: sha(D/n) for n in source_names},
        native_stream_sha256=sha(R/'src/Matrix-Game-4/matrix_game/inference/rtx5090/stream.py'),
        cases=cases,
        decision='Regenerate a full native prefix once per scene and capture a complete fork; old pair snapshots and alternating-step outcomes cannot establish full two-step successor quality.',
        causal_information_boundary={
            'legal': ['actual arrived input', 'current successor prefix and layer20 query',
                      'already existing parent KV', 'already computed parent refinement residual'],
            'not_early_available': ['full clean upper-layer parent KV delta',
                                    'full-vs-omitted successor outcome', 'future inputs'],
            'rule': 'Do not use the clean upper-layer KV delta as a free feature; producing it performs the work being considered for omission.',
        },
        reference_boundary='Old clean20 reference stops after layer19 KV, whereas the resumable prefix executes layer19 attention/MLP. Raw retained KV may agree, but timing and live activation semantics differ; qualify any reuse explicitly.',
        rollback_boundary='CompactKVJournal covers a one-step write set. A multi-block diagnostic fork needs a full snapshot or validated per-block rollback chain; a single compact journal cannot restore an arbitrary horizon.',
        next_required_work=[
            'Freeze actual successor variation and simple current-input controls before output inspection; distinguish controlled branching from a naturally observed trajectory.',
            'Freeze one causal query score without using completed upper-clean KV; report scorer costs separately.',
            'Pair full and omitted maintenance with identical initial and re-noising RNG and native two-step generation; include subsequent propagation.',
            'First require an exact original full-path reconstruction and complete fork restoration before collecting changed-output evidence.',
        ],
        query_score_or_successor_variants_frozen=False,
        new_GPU_runs=0, model_download_bytes=0, media_or_tensor_transfer_bytes=0,
        CUDA_initialized=torch.cuda.is_initialized(), remote_free_bytes=shutil.disk_usage(R).free,
        GPU_compute_apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'], text=True).strip(),
    )
    assert not result['CUDA_initialized']
    OUT.mkdir()
    (OUT/'preparation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
