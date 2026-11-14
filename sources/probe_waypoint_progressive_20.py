"""Finite same-visible-state qualification of progressive clean-KV retirement."""
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

import torch
from world_engine import WorldEngine, CtrlInput
from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_progressive_pool_20 import ProgressiveVersionedPool
from waypoint_versioned_pool_03 import slot_for, slot_view, tensor_bytes
from probe_waypoint_consumer_deferral_19 import (snapshot, restore, tensor_sha,
    tree_signature, digest, cpu, SOURCES as SOURCES19)
from probe_waypoint_confirmation_08 import maintain, sha, utc, write

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
A = R / 'resources/waypoint_local_realtime_01'
OLD = R / 'runs/waypoint_consumer_deferral_19'
B = R / 'runs/waypoint_progressive_20'
PROTOCOL_SHA = 'fa18aa502ed99d5cb21fbaf6b7453ab8d715694aac8900a69b2ded8e1d3c2924'
NEW_SOURCES = ['waypoint_progressive_pool_20.py', 'check_waypoint_progressive_pool_20.py',
    'probe_waypoint_progressive_20.py', 'analyze_waypoint_progressive_20.py',
    'launch_waypoint_progressive_20.py', 'Waypoint_Progressive_Qualification_20_protocol.json']


def physical(engine, pool, exclude=None):
    """All mutable model state; pool accounting/events intentionally separate."""
    buffers = {}
    for name, value in engine.kv_cache.named_buffers():
        target = None
        if exclude is not None:
            parent, group = exclude
            for j in group:
                layer = pool.cache.layers[j]
                if name == f'layers.{j}.kv' and parent % layer.pinned_dilation == 0:
                    lo = slot_for(layer, parent) * layer.tpf
                    target = [lo, lo + layer.tpf]
                    break
        if target is None:
            buffers[name] = tree_signature(value)
        else:
            lo, hi = target
            buffers[name] = dict(shape=list(value.shape), dtype=str(value.dtype),
                excluded=target, before=tensor_sha(value[:, :, :, :lo]), after=tensor_sha(value[:, :, :, hi:]))
    dec = engine.vae.streaming_ae_model
    assert not dec.decoder_work_queue
    return dict(cache=buffers, frozen=engine.kv_cache._is_frozen,
        frame_ts=tree_signature(engine.frame_ts), context=tree_signature(engine._ctx),
        time_position=tree_signature(engine.model._t_pos_1f),
        decoder=tree_signature(dec.decoder_memory), decoder_count=dec.n_frames_decoded,
        cpu_rng=tensor_sha(torch.get_rng_state()), cuda_rng=tensor_sha(torch.cuda.get_rng_state()),
        owners=copy.deepcopy(pool.owners), epoch=pool.epoch, sequence=pool.sequence, latest=pool.latest)


def protected_operation_state(engine, pool):
    task = None if pool.task is None else dict(vars(pool.task))
    if task is not None and task['pos'] is not None:
        # TensorDict is not a Python dict; normalize its flat position tensors
        # before the generic JSON-compatible tensor signature helper.
        task['pos'] = dict(task['pos'].items())
    return dict(physical=physical(engine, pool),
        task=tree_signature(task),
        events=copy.deepcopy(pool.events), counters=[pool.max_owned_bytes, pool.max_scratch_bytes,
            pool.max_old_slots, getattr(pool, 'max_correction_bytes', 0), getattr(pool, 'retired_groups', 0)])


def reject(engine, pool, name, fn, guards):
    before = protected_operation_state(engine, pool)
    try:
        fn()
    except RuntimeError as e:
        guards.append(dict(name=name, error=str(e), protected_sha256=digest(before)))
    else:
        raise AssertionError('Unsafe operation accepted: ' + name)
    assert protected_operation_state(engine, pool) == before, ('rejection_changed_state', name)


def main():
    protocol_path = D / 'Waypoint_Progressive_Qualification_20_protocol.json'
    assert sha(protocol_path) == PROTOCOL_SHA
    protocol = json.loads(protocol_path.read_text())
    B.mkdir(exist_ok=False)
    (B / 'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), runs=[], guards=[])
    def save(**kwargs):
        state.update(kwargs, updated_utc=utc())
        write(B / 'status.json', state)
    save()
    sampler = log = None
    try:
        old_manifest = json.loads((OLD / 'source_manifest.json').read_text())
        files = []
        for item in old_manifest['files']:
            path = Path(item['path'])
            assert sha(path) == item['sha256'], path
            files.append(item)
        for name in dict.fromkeys(NEW_SOURCES + SOURCES19):
            path = D / name
            shutil.copyfile(path, B / 'sources' / name)
            files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
        preflight = R / 'reports/Waypoint_Progressive_Lifecycle_20/summary.json'
        check = json.loads(preflight.read_text())
        assert check['status'] == 'passed_CPU_progressive_lifecycle20' and not check['CUDA_initialized']
        for name, expected in check['sources'].items():
            assert sha(D / name) == expected
        write(B / 'CPU_preflight.json', check)
        old_status = json.loads((OLD / 'status.json').read_text())
        assert old_status['status'] == 'completed_consumer_deferral19'
        parent_meta = json.loads((OLD / 'episode466_parent.json').read_text())
        path = OLD / protocol['fixed']['parent_snapshot19']
        assert sha(path) == protocol['fixed']['parent_snapshot_sha256']
        files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
        write(B / 'source_manifest.json', dict(files=files, protocol_sha256=PROTOCOL_SHA))
        parent19 = torch.load(path, map_location='cpu', weights_only=False)
        assert tree_signature(parent19['state']) == parent_meta['base_state_signature']
        old_reference = json.loads((OLD / 'episode466_mouse_plus12_omitted.json').read_text())
        log = (B / 'gpu.csv').open('x')
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw',
            '--format=csv', '-l', '1'], stdout=log, stderr=subprocess.DEVNULL, env=dict(os.environ, TZ='UTC'))
        save(status='loading', sampler_pid=sampler.pid)
        torch.manual_seed(464)
        torch.cuda.manual_seed_all(464)
        engine = WorldEngine(str(A / 'dit'), quant=None, device='cuda', dtype=torch.bfloat16,
            model_config_overrides={'ae_uri': str(A / 'codec/taehv1_5.pth'), 'auto_aspect_ratio': False})
        assert engine.model_cfg.inference_fps == 60 and engine.ts_mult == 1
        assert engine.model_cfg.prompt_conditioning is None
        assert list(engine.model_cfg.scheduler_sigmas) == [1., .9, .75, .3, 0.]
        runtime = dict(torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
            cached_noise_table_sha256=tensor_sha(engine.model.denoise_step_emb.table),
            cached_cond_sha256=[tensor_sha(b.cond_head.cache) for b in engine.model.transformer.blocks])
        previous_runtime = json.loads((OLD / 'runtime.json').read_text())
        assert all(runtime[k] == previous_runtime[k] for k in runtime), 'Snapshot runtime fingerprint mismatch'
        write(B / 'runtime.json', runtime)
        pool = MaskedVersionedPool(engine)
        restore(engine, pool, parent19['state'])
        assert tree_signature(snapshot(engine, pool)) == parent_meta['base_state_signature']
        del parent19
        gc.collect()

        def generate(index):
            torch.compiler.cudagraph_mark_step_begin()
            rng = tensor_sha(torch.cuda.get_rng_state())
            x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
            noise = tensor_sha(x)
            ctx = engine.prep_inputs(x, CtrlInput(button=set(), mouse=(12., 0.)))
            clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
            rgb = engine.vae.decode(clean.squeeze(1)).cpu()
            assert int(ctx['frame_idx'].item()) == int(ctx['frame_timestamp'].item()) == index
            assert torch.isfinite(clean).all().item()
            assert tuple(rgb.shape) == (4, 512, 1024, 3) and rgb.dtype == torch.uint8
            row = dict(index=index, rgb_sha256=tensor_sha(rgb), latent_sha256=tensor_sha(clean),
                noise_sha256=noise, rng_before=rng, rng_after=tensor_sha(torch.cuda.get_rng_state()))
            return clean, ctx, rgb, row

        cases, common = {}, []
        for i in range(161, 169):
            save(status='building_genuine_premaintenance_states', frame=i)
            clean, ctx, rgb, row = generate(i)
            if i <= 164:
                oldrow = old_reference['rows'][i - 161]
                assert row == {k: oldrow[k] for k in row}, ('snapshot_replay_mismatch', i)
            if i in [164, 165, 168]:
                assert pool.latest == i - 1 and int(engine.frame_ts.item()) == i + 1
                saved = snapshot(engine, pool)
                cases[i] = dict(state=saved, clean=cpu(clean), parent_row=row,
                                signature=tree_signature(saved))
                write(B / f'parent{i}_derivation.json', dict(parent=i, origin=protocol['fixed'],
                    prefix_rows=common + [row], premaintenance_state_signature=cases[i]['signature'],
                    clean_sha256=tensor_sha(clean), no_ledger_rewind=True))
            maintain(engine, pool, 'native_P4', clean, ctx, i)
            common.append(row)
        write(B / 'common_prefix.json', dict(rows=common, firstfour_match_saved19=True))
        del pool, clean, ctx, rgb, saved
        gc.collect()
        total_segments = 0
        for spec in protocol['cases']:
            parent = spec['parent']
            case = cases[parent]
            references = {}
            noise_reference = None
            for arm in spec['arms']:
                save(status='running_progressive_qualification20', parent=parent, arm=arm)
                is_prog = arm not in ['native_P4', 'atomic_interleaved']
                pool = ProgressiveVersionedPool(engine) if is_prog else MaskedVersionedPool(engine)
                restore(engine, pool, case['state'])
                assert tree_signature(snapshot(engine, pool)) == case['signature']
                clean = case['clean'].to(engine.device, copy=True)
                ctx = engine._ctx
                pool.max_owned_bytes = pool.max_scratch_bytes = pool.max_old_slots = 0
                pool.events.clear()
                gc.collect()
                torch.cuda.reset_peak_memory_stats()
                outputs, rows, corrections, parts, retires, isolation = [], [], {}, [], [], []
                max_payload = 0
                cancelled = 'cancel_after2' in arm
                private = arm.startswith('private')
                lease = None
                def advance():
                    nonlocal max_payload, total_segments
                    part = pool.task.next_part
                    before = physical(engine, pool)
                    pool.advance(lease)
                    assert physical(engine, pool) == before, ('private_segment_leak', parent, arm, part)
                    isolation.append(dict(part=part, at=pool.latest, protected_sha256=digest(before)))
                    total_segments += 1
                    vals = {j: cpu(pool.task.corrections[j]) for j in range(6 * part, 6 * (part + 1))}
                    corrections.update(vals)
                    payload = tensor_bytes(pool.task.corrections)
                    max_payload = max(max_payload, payload)
                    parts.append(dict(part=part, at=pool.latest,
                        hashes={j: tensor_sha(v) for j, v in vals.items()}, correction_payload_bytes=payload))

                def retire(part, frame):
                    group = list(range(6 * part, 6 * (part + 1)))
                    before = physical(engine, pool, exclude=(parent, group))
                    pool.retire_group(lease, frame, part)
                    assert physical(engine, pool, exclude=(parent, group)) == before
                    for j in group:
                        layer = pool.cache.layers[j]
                        if parent % layer.pinned_dilation == 0:
                            assert tensor_sha(slot_view(layer, slot_for(layer, parent))) == tensor_sha(corrections[j])
                    assert pool.task is None or not set(group).intersection(pool.task.corrections)
                    retires.append(dict(part=part, at=frame, protected_sha256=digest(before),
                        remaining_private_correction_bytes=0 if pool.task is None else tensor_bytes(pool.task.corrections)))

                if arm == 'native_P4':
                    engine._cache_pass(clean, ctx, engine.kv_cache)
                    pool.note_native(parent)
                    corrections = {j: cpu(l.kv[:, :, :, l.L:]) for j, l in enumerate(pool.cache.layers)}
                else:
                    lease = pool.begin(clean, ctx, parent)
                    if parent == 164 and arm == 'interleaved_progressive':
                        reject(engine, pool, 'unfinished_GPU', lambda: pool.retire_group(lease, parent, 0), state['guards'])
                        reject(engine, pool, 'foreign_GPU', lambda: pool.retire_group((lease[0], lease[1] + 1), parent, 0), state['guards'])
                    if private:
                        for _ in range(2 if cancelled else 4):
                            advance()
                    pool.publish_provisional(parent)
                    if not private:
                        advance()
                    if is_prog:
                        if parent == 164 and arm == 'interleaved_progressive':
                            reject(engine, pool, 'wrong_boundary_GPU', lambda: pool.retire_group(lease, parent + 1, 0), state['guards'])
                            value = pool.task.corrections.pop(5)
                            reject(engine, pool, 'missing_last_copy_GPU', lambda: pool.retire_group(lease, parent, 0), state['guards'])
                            pool.task.corrections[5] = value
                            slot = slot_for(pool.cache.layers[5], parent)
                            owner = pool.owners[5][slot]
                            pool.owners[5][slot] = parent + 16
                            reject(engine, pool, 'superseded_last_owner_GPU', lambda: pool.retire_group(lease, parent, 0), state['guards'])
                            pool.owners[5][slot] = owner
                            del value
                        retire(0, parent)
                        if parent == 164 and arm == 'interleaved_progressive':
                            reject(engine, pool, 'duplicate_GPU', lambda: pool.retire_group(lease, parent, 0), state['guards'])
                del clean, ctx
                crossed = []
                for index in range(parent + 1, parent + 5):
                    save(frame=index)
                    clean, ctx, rgb, row = generate(index)
                    if index <= parent + 3:
                        pool.publish_provisional(index)
                        if pool.task is not None:
                            if parent == 165 and index == 168 and not private:
                                for j in [19, 23]:
                                    layer = pool.cache.layers[j]
                                    slot = slot_for(layer, index)
                                    assert slot == slot_for(layer, parent) and slot in pool.task.old[j]
                                    crossed.append(dict(layer=j, slot=slot, old_sha256=tensor_sha(pool.task.old[j][slot])))
                            if not private:
                                advance()
                            if is_prog:
                                retire(index - parent, index)
                                if cancelled and index == parent + 1:
                                    before = physical(engine, pool)
                                    pool.cancel(lease)
                                    assert physical(engine, pool) == before
                                    reject(engine, pool, f'cancelled_GPU_parent{parent}_{arm}',
                                        lambda: pool.retire_group(lease, index, 2), state['guards'])
                            elif index == parent + 3:
                                before = physical(engine, pool, exclude=(parent, range(24)))
                                pool.commit(lease, index)
                                assert physical(engine, pool, exclude=(parent, range(24))) == before
                    else:
                        maintain(engine, pool, 'native_P4', clean, ctx, index)
                    rows.append(row)
                    outputs.append(dict(index=index, rgb=rgb, latent=cpu(clean)))
                assert pool.task is None and pool.latest == parent + 4
                final = physical(engine, pool)
                noise = [(r['noise_sha256'], r['rng_before'], r['rng_after']) for r in rows]
                if noise_reference is None:
                    noise_reference = noise
                assert noise == noise_reference
                correction_hashes = {j: tensor_sha(v) for j, v in corrections.items()}
                comparable = dict(rows=rows, final=final, events=copy.deepcopy(pool.events), corrections=correction_hashes)
                if arm in ['interleaved_progressive', 'interleaved_repeat', 'interleaved_cancel_after2']:
                    ref = 'private_cancel_after2' if cancelled else 'private_progressive'
                    assert comparable == references[ref], ('same_visibility_reference_mismatch', parent, arm)
                references[arm] = comparable
                raw = B / f'parent{parent}_{arm}.pt'
                torch.save(dict(parent=parent, arm=arm, outputs=outputs, corrections=corrections), raw)
                record = dict(parent=parent, kind=spec['kind'], arm=arm, rows=rows,
                    source_state_sha256=digest(case['signature']), final_state_signature=final,
                    final_state_sha256=digest(final), events=pool.events, correction_hashes=correction_hashes,
                    parts=parts, retirements=retires, private_isolation=isolation, global_crossing_backups=crossed,
                    max_correction_payload_bytes=max_payload, sampled_owned_highwater_bytes=pool.max_owned_bytes,
                    sampled_scratch_highwater_bytes=pool.max_scratch_bytes, max_old_slots=pool.max_old_slots,
                    diagnostic_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                    diagnostic_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                    memory_scope='Same engine compilation caches plus checks; diagnostic highwaters are not independent deployment peaks.',
                    tasks_drained=True, raw_artifact=dict(path=str(raw), bytes=raw.stat().st_size, sha256=sha(raw)))
                write(B / f'parent{parent}_{arm}.json', record)
                state['runs'].append({k: v for k, v in record.items() if k not in ['rows', 'final_state_signature', 'parts', 'retirements', 'private_isolation', 'correction_hashes']})
                save()
                del pool, clean, ctx, rgb, outputs, corrections, final, record
                gc.collect()
        assert total_segments == 44 and len(state['runs']) == 14
        # Explicit reset after one visible group: reset drops the whole world,
        # whereas cancel above kept the published prefix. Do not confuse them.
        pool = ProgressiveVersionedPool(engine)
        restore(engine, pool, cases[168]['state'])
        lease = pool.begin(cases[168]['clean'].to(engine.device, copy=True), engine._ctx, 168)
        pool.publish_provisional(168)
        pool.advance(lease)
        pool.retire_group(lease, 168, 0)
        epoch = pool.epoch
        pool.reset()
        assert pool.epoch == epoch + 1 and pool.latest == -1 and pool.task is None
        assert int(engine.frame_ts.item()) == 0 and all(torch.count_nonzero(l.kv).item() == 0 for l in pool.cache.layers)
        reject(engine, pool, 'reset_epoch_GPU', lambda: pool.retire_group(lease, 168, 0), state['guards'])
        save(status='completed_progressive_qualification20', total_generated_blocks=64,
             descendant_blocks=56, arm_split_segments=44, reset_guard_segments=1,
             saved19_firstfour_replay_exact=True, same_visibility_references_exact=True,
             repeat_references_exact=True, no_timing_or_Q_claim=True)
    except BaseException:
        state.update(status='failed_progressive_qualification20', error=traceback.format_exc())
        raise
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait(timeout=10)
        if log is not None:
            log.close()
        save(sampler_pid=None)


if __name__ == '__main__':
    with torch.inference_mode():
        main()
