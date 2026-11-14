"""Audit all frozen interventions and quantify control/publication contrasts."""
import hashlib
import json
from pathlib import Path
import math
import gc

import torch

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_consumer_deferral_19'
O = R / 'reports/Waypoint_Consumer_Deferral_19'
PROTOCOL_SHA = '06484902225f983c6d0efc4f8f9f8aeea1d9d6fcd35e351ce17bbeda3cccc9bc'
ARMS = ['immediate', 'deferred', 'omitted', 'immediate_repeat']


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def tensor_sha(x):
    a = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_saved_tree(value, expected):
    if torch.is_tensor(value):
        assert value.device.type == 'cpu'
        assert list(value.shape) == expected['shape'] and str(value.dtype) == expected['dtype']
        assert tensor_sha(value) == expected['sha256']
    elif isinstance(value, dict):
        assert value.keys() == expected.keys()
        for k in value:
            check_saved_tree(value[k], expected[k])
    elif isinstance(value, (list, tuple)):
        assert len(value) == len(expected)
        for v, e in zip(value, expected, strict=True):
            check_saved_tree(v, e)
    else:
        assert value == expected


def metrics(a, b):
    delta = a.float() - b.float()
    mse = delta.square().mean().item()
    return dict(exact=bool(torch.equal(a, b)), relative_L2=(delta.norm()/b.float().norm().clamp_min(1e-12)).item(),
                mean_abs=delta.abs().mean().item(), max_abs=delta.abs().max().item(), mean_squared=mse)


def main():
    assert not O.exists(), 'Inspect existing report rather than overwrite it'
    state = read(B / 'status.json')
    assert state['status'] == 'completed_consumer_deferral19' and state['sampler_pid'] is None
    assert not Path(f"/proc/{state['pid']}").exists(), 'Inspect exact process before analysis'
    assert state['total_descendant_blocks'] == 64 and len(state['runs']) == 16
    assert all(state[k] for k in ['same_state_restorations_verified', 'immediate_repeats_exact',
                                 'deferred_omitted_precommit_exact', 'all_crosscontrol_noise_exact'])
    assert sha(B / 'sources/Waypoint_Consumer_Deferral_19_protocol.json') == PROTOCOL_SHA
    source_manifest = read(B / 'source_manifest.json')
    for e in source_manifest['files']:
        assert sha(Path(e['path'])) == e['sha256'], e['path']
    expected_order = [(ep, c, arm) for ep in [466, 467] for c in ['neutral', 'mouse_plus12'] for arm in ARMS]
    assert [(r['episode'], r['control']['name'], r['arm']) for r in state['runs']] == expected_order
    files = [B / 'status.json', B / 'source_manifest.json', B / 'controls.json', Path(__file__)]
    artifacts = []
    parents = []
    cases = []
    interactions = []
    totals = dict(descendant_blocks=0, exact_immediate_repeat_blocks=0, exact_deferred_omitted_precommit_blocks=0,
                  fully_protected_commits=0, rejected_negative_guards=0, all_raw_outputs_hashchecked=0)
    controls = read(B / 'controls.json')
    for episode in [466, 467]:
        parent_path = B / f'episode{episode}_parent.json'
        parent = read(parent_path)
        files.append(parent_path)
        assert parent['negative_commit_guards'] == ['incomplete_correction', 'superseded_owner']
        totals['rejected_negative_guards'] += 2
        assert digest(parent['base_state_signature']) == parent['base_state_sha256']
        assert [r['index'] for r in parent['history']] == list(range(1, 161))
        for row in parent['history'][136:]:
            old = controls[str(episode)][str(row['index'])]
            assert row['buttons'] == old['buttons'] and row['mouse_dx'] == old['mouse_dx']
        artifact = parent['parent_snapshot']
        p = Path(artifact['path'])
        assert p.stat().st_size == artifact['bytes'] and sha(p) == artifact['sha256']
        saved = torch.load(p, map_location='cpu', weights_only=True)
        check_saved_tree(saved['state'], parent['base_state_signature'])
        assert saved['history'] == parent['history']
        assert saved['state']['pool']['latest'] == 160 and saved['state']['pool']['sequence'] == 0
        assert int(saved['state']['frame_ts'].item()) == 161
        for j in range(24):
            kv = saved['state']['cache'][f'layers.{j}.kv']
            provisional = saved['provisional'][j]
            tpf = provisional.shape[3]
            L = kv.shape[3] - tpf
            n_buckets = len(saved['state']['pool']['owners'][j])
            dilation = (L // tpf) // n_buckets
            assert dilation in [1, 8] and 160 % dilation == 0
            slot = (160 // dilation) % n_buckets
            assert saved['state']['pool']['owners'][j][slot] == 160
            assert torch.equal(kv[:, :, :, slot*tpf:(slot+1)*tpf], provisional)
            assert torch.equal(kv[:, :, :, L:], provisional)
        artifacts.append(artifact)
        parents.append(dict(episode=episode, base_state_sha256=parent['base_state_sha256'],
                            full_saved_parent_tensors_verified=True, parent_snapshot_bytes=artifact['bytes']))
        del saved, kv, provisional
        gc.collect()
        tensor_groups = {}
        episode_noise = None
        for control_name in ['neutral', 'mouse_plus12']:
            runs = {}
            tensors = {}
            for arm in ARMS:
                stem = f'episode{episode}_{control_name}_{arm}'
                path = B / (stem + '.json')
                r = read(path)
                files.append(path)
                assert r['protocol_sha256'] == PROTOCOL_SHA and r['episode'] == episode
                assert r['control']['name'] == control_name and r['arm'] == arm
                assert r['restored_parent_state_sha256'] == parent['base_state_sha256']
                assert r['final_frame_ts'] == 165 and r['final_latest'] == 164
                assert r['tasks_drained'] and r['private_tasks_created'] == 0
                assert digest(r['final_state_signature']) == r['final_state_sha256']
                assert [v['index'] for v in r['rows']] == [161, 162, 163, 164]
                assert [v['maintenance']['parts'] for v in r['rows']] == [0, 0, 0, 4]
                commits = r['commits']
                expected_at = [] if arm == 'omitted' else [163 if arm == 'deferred' else 160]
                assert [c['at'] for c in commits] == expected_at
                for commit in commits:
                    assert commit['complete'] and commit['protected_state_unchanged']
                    assert commit['owner_checks_before_all_writes'] and len(commit['corrections']) == 24
                    totals['fully_protected_commits'] += 1
                p = Path(r['output_artifact']['path'])
                assert p.stat().st_size == r['output_artifact']['bytes'] and sha(p) == r['output_artifact']['sha256']
                out = torch.load(p, map_location='cpu', weights_only=True)
                assert out['control'] == r['control'] and out['episode'] == episode and out['arm'] == arm
                assert len(out['outputs']) == 4
                for row, output in zip(r['rows'], out['outputs'], strict=True):
                    assert row['index'] == output['index'] and row['finite']
                    assert output['rgb'].dtype == torch.uint8 and tuple(output['rgb'].shape) == (4, 512, 1024, 3)
                    for kind in ['rgb', 'latent']:
                        assert torch.isfinite(output[kind]).all().item()
                        assert tensor_sha(output[kind]) == row[kind + '_sha256']
                    totals['all_raw_outputs_hashchecked'] += 1
                noise = [(v['noise_sha256'], v['rng_before'], v['rng_after']) for v in r['rows']]
                if episode_noise is None:
                    episode_noise = noise
                else:
                    assert noise == episode_noise
                artifacts.append(r['output_artifact'])
                totals['descendant_blocks'] += 4
                runs[arm] = r
                tensors[arm] = out['outputs']
            assert runs['immediate']['rows'] == runs['immediate_repeat']['rows']
            assert runs['immediate']['final_state_signature'] == runs['immediate_repeat']['final_state_signature']
            assert runs['deferred']['rows'][:3] == runs['omitted']['rows'][:3]
            assert runs['deferred']['pre_commit_boundary_state_sha256'] == runs['omitted']['pre_commit_boundary_state_sha256']
            totals['exact_immediate_repeat_blocks'] += 4
            totals['exact_deferred_omitted_precommit_blocks'] += 3
            contrasts = []
            for candidate, reference in [('deferred', 'immediate'), ('omitted', 'immediate'), ('deferred', 'omitted')]:
                rows = []
                for a, b in zip(tensors[candidate], tensors[reference], strict=True):
                    rows.append(dict(index=a['index'], RGB=metrics(a['rgb'], b['rgb']), latent=metrics(a['latent'], b['latent'])))
                contrasts.append(dict(candidate=candidate, reference=reference, rows=rows))
            d = contrasts[0]['rows'][-1]
            o = contrasts[1]['rows'][-1]
            ratio = d['latent']['relative_L2']/o['latent']['relative_L2'] if o['latent']['relative_L2'] else None
            cases.append(dict(episode=episode, control=control_name, contrasts=contrasts,
                postcommit_child164_deferred_vs_omitted_distance_to_immediate_ratio=ratio,
                new_graphs_by_arm={a: runs[a]['new_graphs'] for a in ARMS}))
            tensor_groups[control_name] = {k: v for k, v in tensors.items() if k != 'immediate_repeat'}
        for candidate in ['deferred', 'omitted']:
            rows = []
            for i in range(4):
                n = tensor_groups['neutral']
                m = tensor_groups['mouse_plus12']
                record = dict(index=161+i)
                for kind in ['rgb', 'latent']:
                    dn = n[candidate][i][kind].float() - n['immediate'][i][kind].float()
                    dm = m[candidate][i][kind].float() - m['immediate'][i][kind].float()
                    change = dm-dn
                    record[kind] = dict(neutral_delta_L2=dn.norm().item(), mouse_delta_L2=dm.norm().item(),
                        mouse_to_neutral_delta_L2_ratio=dm.norm().item()/dn.norm().item() if dn.norm().item() else None,
                        signed_contrast_interaction_L2=change.norm().item(),
                        signed_contrast_interaction_mean_abs=change.abs().mean().item())
                rows.append(record)
            interactions.append(dict(episode=episode, candidate=candidate, reference='immediate', rows=rows))
        del tensor_groups, tensors, out, runs
        gc.collect()
    assert totals == dict(descendant_blocks=64, exact_immediate_repeat_blocks=16,
        exact_deferred_omitted_precommit_blocks=12, fully_protected_commits=12,
        rejected_negative_guards=4, all_raw_outputs_hashchecked=64)
    summary = dict(status='completed_consumer_deferral19_analysis', protocol_sha256=PROTOCOL_SHA,
        checks=totals, parents=parents, cases=cases, control_interactions=interactions,
        artifact_bytes=sum(a['bytes'] for a in artifacts), artifact_count=len(artifacts),
        interpretation='Numerical intervention effects and causal timing only; no preferredQdirection, confidence gate or performance gain inferred.',
        scope=['Two fixed P4 parent states at the same globalwritephase; same noise and supplied controls within every contrast.',
               'Deferred/omitted firstthree descendants match; onlyparent ring values change atcommit. Earlierchildren are not recomputed.',
               'Allstatecopies, originalparentclean, extra forwards andhashing are offline costs, not a free online signal.',
               'The stored four-block sequences are not newly human-rated; priorreview04/09 cannot be relabelled onto these branches.',
               'Allrawparentstates andoutputs stay5080. Native60 meanwork gap andactuallocalpresentation remain open.'])
    O.mkdir()
    (O / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    (O / 'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)) for p in files],
        verified_raw_artifacts=artifacts), indent=2)+'\n')
    print(json.dumps(dict(status=summary['status'], checks=totals, artifact_bytes=summary['artifact_bytes'],
        postcommit_ratios=[dict(episode=c['episode'],control=c['control'],ratio=c['postcommit_child164_deferred_vs_omitted_distance_to_immediate_ratio']) for c in cases],
        final_control_effect_ratios=[dict(episode=c['episode'],candidate=c['candidate'],ratio=c['rows'][-1]['latent']['mouse_to_neutral_delta_L2_ratio']) for c in interactions])))


if __name__ == '__main__':
    # CPU-only analysis. No CUDA initialization or model import is needed.
    torch.set_num_threads(4)
    with torch.inference_mode():
        main()
