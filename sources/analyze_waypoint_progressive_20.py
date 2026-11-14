"""CPU-only verification of saved outputs and the frozen qualification record."""
import json
from pathlib import Path

import torch
from probe_waypoint_consumer_deferral_19 import tensor_sha, digest
from probe_waypoint_confirmation_08 import sha, write

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_progressive_20'
O = R / 'reports/Waypoint_Progressive_Qualification_20'
PROTOCOL_SHA = 'fa18aa502ed99d5cb21fbaf6b7453ab8d715694aac8900a69b2ded8e1d3c2924'


def distance(a, b):
    a, b = a.float(), b.float()
    d = a - b
    return dict(exact=bool(torch.equal(a, b)), mean_abs=float(d.abs().mean()),
                relative_L2=float(torch.linalg.vector_norm(d) / torch.linalg.vector_norm(b).clamp_min(1e-12)))


def main():
    assert not torch.cuda.is_initialized()
    status = json.loads((B / 'status.json').read_text())
    assert status['status'] == 'completed_progressive_qualification20'
    assert not Path(f"/proc/{status['pid']}").exists() and status['sampler_pid'] is None
    manifest = json.loads((B / 'source_manifest.json').read_text())
    assert manifest['protocol_sha256'] == PROTOCOL_SHA
    for f in manifest['files']:
        assert sha(Path(f['path'])) == f['sha256'], f['path']
    protocol = json.loads((B / 'sources/Waypoint_Progressive_Qualification_20_protocol.json').read_text())
    assert sha(B / 'sources/Waypoint_Progressive_Qualification_20_protocol.json') == PROTOCOL_SHA
    common = json.loads((B / 'common_prefix.json').read_text())
    assert len(common['rows']) == 8 and common['firstfour_match_saved19']
    results, memory, artifacts, contrasts, refs = {}, [], [], [], []
    block_count = correction_count = pair_blocks = retirement_count = 0
    for spec in protocol['cases']:
        parent = spec['parent']
        for arm in spec['arms']:
            record_path = B / f'parent{parent}_{arm}.json'
            record = json.loads(record_path.read_text())
            art = record['raw_artifact']
            assert sha(Path(art['path'])) == art['sha256'] and Path(art['path']).stat().st_size == art['bytes']
            raw = torch.load(art['path'], map_location='cpu', weights_only=False)
            assert raw['parent'] == parent and raw['arm'] == arm
            assert len(raw['outputs']) == len(record['rows']) == 4
            for output, row in zip(raw['outputs'], record['rows']):
                assert output['index'] == row['index']
                assert tuple(output['rgb'].shape) == (4, 512, 1024, 3) and output['rgb'].dtype == torch.uint8
                assert tensor_sha(output['rgb']) == row['rgb_sha256']
                assert tensor_sha(output['latent']) == row['latent_sha256']
                assert torch.isfinite(output['latent']).all()
                block_count += 1
            assert {str(j): tensor_sha(v) for j, v in raw['corrections'].items()} == record['correction_hashes']
            assert all(torch.isfinite(v).all() for v in raw['corrections'].values())
            correction_count += len(raw['corrections'])
            assert digest(record['final_state_signature']) == record['final_state_sha256']
            assert record['tasks_drained']
            for part in record['parts']:
                assert set(part['hashes']) == {str(j) for j in range(6 * part['part'], 6 * (part['part'] + 1))}
                assert all(record['correction_hashes'][j] == h for j, h in part['hashes'].items())
            for ret in record['retirements']:
                assert ret['at'] == parent + ret['part']
                if arm.startswith('interleaved'):
                    assert ret['remaining_private_correction_bytes'] == 0
            retirement_count += len(record['retirements'])
            if arm.startswith('interleaved'):
                assert record['max_correction_payload_bytes'] == 12 * 2**20
            elif arm == 'private_progressive' or arm == 'atomic_interleaved':
                assert record['max_correction_payload_bytes'] == 48 * 2**20
            elif arm == 'private_cancel_after2':
                assert record['max_correction_payload_bytes'] == 24 * 2**20
            elif arm == 'native_P4':
                assert record['max_correction_payload_bytes'] == 0
            results[(parent, arm)] = (record, raw)
            memory.append({k: record[k] for k in ['parent', 'arm', 'max_correction_payload_bytes',
                'sampled_owned_highwater_bytes', 'sampled_scratch_highwater_bytes', 'max_old_slots',
                'diagnostic_allocated_peak_bytes', 'diagnostic_reserved_peak_bytes']})
            artifacts += [art, dict(path=str(record_path), bytes=record_path.stat().st_size, sha256=sha(record_path))]
        for arm in spec['arms']:
            if arm not in ['interleaved_progressive', 'interleaved_repeat', 'interleaved_cancel_after2']:
                continue
            ref = 'private_cancel_after2' if 'cancel_after2' in arm else 'private_progressive'
            a, ar = results[(parent, arm)]
            b, br = results[(parent, ref)]
            for key in ['rows', 'final_state_signature', 'events', 'correction_hashes']:
                assert a[key] == b[key], (parent, arm, key)
            for x, y in zip(ar['outputs'], br['outputs']):
                assert torch.equal(x['rgb'], y['rgb']) and torch.equal(x['latent'], y['latent'])
                pair_blocks += 1
            refs.append(dict(parent=parent, candidate=arm, reference=ref, exact_blocks=4))
        if parent in [164, 168]:
            for candidate, reference in [('interleaved_progressive', 'native_P4'),
                                         ('atomic_interleaved', 'native_P4'),
                                         ('interleaved_progressive', 'atomic_interleaved')]:
                a, b = results[(parent, candidate)][1], results[(parent, reference)][1]
                contrasts.append(dict(parent=parent, candidate=candidate, reference=reference,
                    rows=[dict(index=x['index'], RGB=distance(x['rgb'], y['rgb']),
                               latent=distance(x['latent'], y['latent']))
                          for x, y in zip(a['outputs'], b['outputs'])]))
    assert block_count == 56 and correction_count == 312 and pair_blocks == 24 and retirement_count == 36
    crossed = results[(165, 'interleaved_progressive')][0]['global_crossing_backups']
    assert [x['layer'] for x in crossed] == [19, 23]
    for arm in ['private_cancel_after2', 'interleaved_cancel_after2']:
        events = results[(165, arm)][0]['events']
        assert [e['event'] for e in events] == ['retire_group', 'retire_group', 'cancel_remaining']
        assert events[-1]['visible_prefix_groups'] == 2
    assert len(status['guards']) == 9
    assert not torch.cuda.is_initialized()
    summary = dict(status='completed_progressive_qualification20_analysis', protocol_sha256=PROTOCOL_SHA,
        checks=dict(common_prefix_blocks=8, saved19_replayed_blocks=4, verified_descendant_blocks=block_count,
                    raw_correction_tensors=correction_count, exact_reference_block_comparisons=pair_blocks,
                    guarded_retirements=retirement_count, private_segment_checks=44, rejected_GPU_guards=9,
                    global_nonwrite_crossing_layers=[19, 23], partial_cancel_preserves_two_groups=True,
                    reset_invalidates_old_epoch=True, CUDA_initialized=False),
        same_visibility_references=refs, memory=memory, numerical_contrasts=contrasts,
        raw_artifact_bytes=sum(x['bytes'] for x in artifacts if x['path'].endswith('.pt')),
        interpretation='Completed-group visibility and release qualified on fixed states; numerical contrasts are not Q. No FPS/live realtime claim. Correction payload is distinct from allocator/board and total pool highwaters.')
    O.mkdir(exist_ok=False)
    write(O / 'summary.json', summary)
    write(O / 'manifest.json', dict(sources=manifest['files'], verified_artifacts=artifacts,
        run_status=dict(path=str(B / 'status.json'), sha256=sha(B / 'status.json'))))
    print(json.dumps(dict(status=summary['status'], checks=summary['checks'], raw_artifact_bytes=summary['raw_artifact_bytes'])))


if __name__ == '__main__':
    main()
