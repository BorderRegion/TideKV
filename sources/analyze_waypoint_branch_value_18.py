"""Audit existing causal-branch coverage without model inference or fitted scores."""
import ast
import datetime
import hashlib
import itertools
import json
from pathlib import Path

R = Path('/home/ws/work/kv_video_exp')
O = R / 'reports/Waypoint_Branch_Value_18'
CHECKS = [136, 140, 148, 154, 160, 166, 172, 178]
REPORTS = ['Waypoint_Signal_Numerics_01', 'Waypoint_Signal_Holdout_01',
           'Waypoint_Verified_Prefix_04']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def source_control(path):
    # Execute only the frozen, simple control(i) definition, without importing
    # Torch, model code, or a script's main function.
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'control')
    assert len(node.body) == 1 and isinstance(node.body[0], ast.Return)
    ns = {'CtrlInput': lambda button=None, mouse=None: {
        'button': sorted(button or []), 'mouse': list(mouse)}}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
    return ns['control']


def identity(control):
    return tuple(control['button']), tuple(control['mouse'])


def same_pairs(cases, field, extra_field=None):
    return [(a, b) for a, b in itertools.combinations(cases, 2)
            if identity(a[field]) == identity(b[field])
            and (extra_field is None or a[extra_field] == b[extra_field])]


def pair_row(a, b):
    return dict(parents=[a['parent'], b['parent']],
                parent_controls=[a['parent_control'], b['parent_control']],
                child_controls=[a['child_control'], b['child_control']],
                same_child_control=identity(a['child_control']) == identity(b['child_control']),
                same_written_layers=a['written_layers'] == b['written_layers'],
                child_latent_relative_L2=[a['child_latent_relative_L2'], b['child_latent_relative_L2']],
                child_RGB_MAE_255=[a['child_RGB_MAE_255'], b['child_RGB_MAE_255']])


def spread(values):
    return dict(min=min(values), max=max(values), max_min_ratio=max(values)/min(values))


def main():
    assert not O.exists(), 'Inspect the existing report rather than overwrite it'
    provenance = []
    verified_manifest_files = 0
    for name in REPORTS:
        d = R / 'reports' / name
        for entry in read(d / 'manifest.json')['files']:
            p = Path(entry['path'])
            assert sha(p) == entry['sha256'], p
            if 'bytes' in entry:
                assert p.stat().st_size == entry['bytes'], p
            provenance.append(p)
            verified_manifest_files += 1
        provenance.extend([d / 'summary.json', d / 'manifest.json'])
    old = read(R / 'reports/Waypoint_Signal_Holdout_01/summary.json')
    original = read(R / 'reports/Waypoint_Signal_Numerics_01/summary.json')
    prefix = read(R / 'reports/Waypoint_Verified_Prefix_04/summary.json')
    datasets = []
    for label, relative, terminal, control_file in [
        ('original_seed464', 'runs/waypoint_signal_numerics_01/audit02',
         'completed_fixed_state_numerical_audit', 'probe_waypoint_official_g0_01.py'),
        ('prospective_seed465_reordered', 'runs/waypoint_signal_holdout_01',
         'completed_signal_holdout_audit', 'probe_waypoint_signal_holdout_01.py')]:
        b = R / relative
        s = read(b / 'status.json')
        assert s['status'] == terminal
        assert s['native184_RGB_RNG_finalKV_exact']
        assert s['nine_native_repeats_exact'] and s['eight_child_rollbacks_exact']
        ref, canon = read(b / 'same_engine_reference.json'), read(b / 'canonical.json')
        assert ref == canon and len(ref['rows']) == 184
        assert [c['parent'] for c in s['cases']] == CHECKS
        ctrl = source_control(b / 'sources' / control_file)
        # Confirm the helper reviewed locally is exactly the helper snapshotted
        # by each original run. No assumption about an unsaved new helper.
        for name in ['probe_waypoint_latent_signals_01.py',
                     'probe_waypoint_speculative_tail_01.py',
                     'probe_waypoint_official_g0_01.py']:
            assert sha(b / 'sources' / name) == sha(R / 'research' / name)
            provenance.append(b / 'sources' / name)
        provenance.extend([b / 'sources' / control_file, b / 'status.json',
                           b / 'same_engine_reference.json', b / 'canonical.json'])
        cases = []
        for c in s['cases']:
            assert c['child'] == c['parent'] + 1 and c['restored_teacher_exact']
            parent_control, child_control = ctrl(c['parent']), ctrl(c['child'])
            if 'parent_control' in c:
                assert c['parent_control'] == parent_control
                assert c['child_control'] == child_control
            assert [v['candidate'] for v in c['candidates']] == ['provisional']
            v = c['candidates'][0]
            row = dict(dataset=label, parent=c['parent'], child=c['child'],
                       parent_control=parent_control, child_control=child_control,
                       control_changed=identity(parent_control) != identity(child_control),
                       parent_age_blocks=1,
                       written_layers=[x['layer'] for x in c['layers'] if x['history_written']],
                       child_latent_relative_L2=v['latent_error']['relative_l2'],
                       child_RGB_MAE_255=v['rgb_mae_255'],
                       child_RGB_PSNR_dB=v['rgb_psnr_db'],
                       descendant_blocks_measured=1,
                       canonical_other_history='native clean at every preceding block',
                       human_Q_or_acceptance_label=None)
            prior = next(x for x in old['cases'] if x['dataset'] == label and x['parent'] == c['parent'])
            assert prior['current_buttons'] == parent_control['button']
            assert prior['current_mouse'] == parent_control['mouse']
            for key in ['child_latent_relative_L2', 'child_RGB_MAE_255', 'child_RGB_PSNR_dB']:
                assert row[key] == prior[key]
            for feature, value in c['signals'].items():
                assert prior[feature] == value
            pr = next(x for x in prefix['cases'] if x['dataset'] == label and x['parent'] == c['parent'])
            for key in ['child_latent_relative_L2', 'child_RGB_MAE_255']:
                assert row[key] == pr[key]
            if label == 'original_seed464':
                nr = next(x for x in original['cases'] if x['parent'] == c['parent'])
                assert nr['child_latent_relative_L2'] == row['child_latent_relative_L2']
            p = b / f"parent{c['parent']}_branches.pt"
            assert p.is_file()
            row['retained_branch_output'] = dict(path=str(p), bytes=p.stat().st_size,
                content_from_frozen_writer='teacher/provisional/restored_teacher child latent and RGB only; no parentKV/Q matrices',
                raw_tensor_contents_reread_this_audit=False)
            cases.append(row)
        parent_pairs = same_pairs(cases, 'parent_control')
        child_pairs = same_pairs(cases, 'child_control')
        child_phase_pairs = same_pairs(cases, 'child_control', 'written_layers')
        assert len(parent_pairs) == len(child_pairs) == 4
        datasets.append(dict(dataset=label, cases=cases,
            canonical184_RGB_RNG_fullKV_reverified=True,
            matched_parent_control_pairs=[pair_row(a, b) for a, b in parent_pairs],
            parent_pairs_with_different_child_control=sum(identity(a['child_control']) != identity(b['child_control']) for a, b in parent_pairs),
            child_control_pairs=[pair_row(a, b) for a, b in child_pairs],
            child_control_and_written_layer_pairs=[pair_row(a, b) for a, b in child_phase_pairs],
            child_control_changed_cases=sum(c['control_changed'] for c in cases),
            latent_effect_spread=spread([c['child_latent_relative_L2'] for c in cases]),
            RGB_effect_spread=spread([c['child_RGB_MAE_255'] for c in cases]),
            saved_PT_files=[dict(name=p.name, bytes=p.stat().st_size) for p in sorted(b.glob('*.pt'))]))
    total = [c for d in datasets for c in d['cases']]
    assert len(total) == 16 and {c['parent_age_blocks'] for c in total} == {1}
    out = dict(status='completed_existing_branch_value_audit18',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        verified_prior_manifest_file_entries=verified_manifest_files,
        datasets=datasets,
        coverage=dict(cases=16, independent_rollouts=2, initial_scenes=1,
            parent_age_blocks=[1], descendant_horizons_blocks=[1],
            same_parent_state_with_multiple_child_controls=0,
            P4_history_intervention_cases=0,
            delay_or_commit_boundary_intervention_cases=0,
            branch_specific_human_Q_labels=0,
            raw_GPU_parent_states_retained_by_these_writers=0),
        findings=[
            'All eight old matched-parent-control pairs have different actual child controls. They do not condition out consumer input.',
            'Each individual teacher/provisional intervention still holds child noise, input, decoder and other native history fixed; rollback checks remain valid.',
            'The causal effect on the one child varies, but direction of quality benefit is unlabelled and canonical histories are P1, not the deployed P4/ROB history.',
            'Every probed parent has age one and only one descendant horizon; these data cannot identify a lifetime or safe deferral boundary.',
            'Parent-time risk depends on future as-yet-unarrived consumer input. A causal consumer-time test may use the input after arrival; no action prediction is required.',
            'Retain old feature screen failures without extending them to all internal information. No new feature, threshold or score sign is fitted here.'
        ],
        next_question='At the same realistic P4 parent state, how does changing only an already-arrived consumer control affect the consequence of parentKV correction? Test before selecting a consumer-sensitive internal signal.',
        limitations=['Read-only retrospective coverage audit; not new model, Q, FPS or real-time evidence.',
            'PT files were inventoried, not loaded; payload description comes from the verified frozen writer.',
            'Exact canonical equality is independently rechecked from saved RGB/RNG/fullKV hashes; raw fullKV tensors are not retained in these runs.',
            'No pooling of human review04 or09 with these unlabelled isolated branches.'],
        new_GPU_runs=0, new_model_or_media_transfers=0)
    O.mkdir()
    (O / 'summary.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    provenance.append(Path(__file__))
    unique = sorted(set(provenance))
    (O / 'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)) for p in unique]), indent=2) + '\n')
    print(json.dumps(dict(status=out['status'], coverage=out['coverage'],
        pairs_with_different_child_controls=[d['parent_pairs_with_different_child_control'] for d in datasets],
        child_samephase_pairs=[len(d['child_control_and_written_layer_pairs']) for d in datasets],
        effect_ranges=[dict(dataset=d['dataset'],latent=d['latent_effect_spread'],RGB=d['RGB_effect_spread']) for d in datasets])))


if __name__ == '__main__':
    main()
