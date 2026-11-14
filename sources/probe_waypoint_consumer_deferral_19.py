"""Two matched P4 parent states; fixed consumer/publication interventions."""
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from world_engine import WorldEngine, CtrlInput
from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_versioned_pool_03 import slot_for, slot_view
from probe_waypoint_confirmation_08 import maintain, sha, utc, write
from probe_waypoint_official_g0_01 import sha_tensor

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
A = R / 'resources/waypoint_local_realtime_01'
P = R / 'runs/waypoint_confirmation_08'
B = R / 'runs/waypoint_consumer_deferral_19'
PROTOCOL_SHA = '06484902225f983c6d0efc4f8f9f8aeea1d9d6fcd35e351ce17bbeda3cccc9bc'
PARENT = 160
ARMS = ['immediate', 'deferred', 'omitted', 'immediate_repeat']
POOL_FIELDS = ['epoch', 'sequence', 'latest', 'owners', 'max_owned_bytes',
               'max_scratch_bytes', 'max_old_slots', 'events',
               'elided_slot_copies', 'elided_slot_bytes']
SOURCES = ['probe_waypoint_consumer_deferral_19.py',
           'analyze_waypoint_consumer_deferral_19.py',
           'launch_waypoint_consumer_deferral_19.py',
           'Waypoint_Consumer_Deferral_19_protocol.json',
           'Research_Next_19_design.json', 'waypoint_masked_pool_04.py',
           'waypoint_versioned_pool_03.py', 'probe_waypoint_confirmation_08.py',
           'probe_waypoint_masked_live_04.py', 'probe_waypoint_official_g0_01.py',
           'waypoint_timed_inputs_02.py', 'waypoint_timed_inputs_08.py',
           'analyze_lingbot_continuous_control_01.py', 'lingbot_continuous_control_01.py']


def cpu(x):
    return x.detach().to(device='cpu', copy=True)


def tensor_sha(x):
    data = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data).cast('B')).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def tree_signature(value):
    if torch.is_tensor(value):
        return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=tensor_sha(value))
    if isinstance(value, dict):
        return {k: tree_signature(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tree_signature(v) for v in value]
    return value


def snapshot(engine, pool):
    pool.check()
    assert pool.task is None
    dec = engine.vae.streaming_ae_model
    assert not dec.decoder_work_queue
    return dict(cache={n: cpu(v) for n, v in engine.kv_cache.named_buffers()},
                frozen=engine.kv_cache._is_frozen, frame_ts=cpu(engine.frame_ts),
                context={n: cpu(v) for n, v in engine._ctx.items()},
                model_time_position=cpu(engine.model._t_pos_1f),
                decoder_memory=[None if v is None else cpu(v) for v in dec.decoder_memory],
                decoder_count=dec.n_frames_decoded,
                cpu_rng=torch.get_rng_state().clone(), cuda_rng=torch.cuda.get_rng_state().clone(),
                pool={n: copy.deepcopy(getattr(pool, n)) for n in POOL_FIELDS})


def restore(engine, pool, saved):
    pool.check()
    assert pool.task is None
    buffers = dict(engine.kv_cache.named_buffers())
    assert buffers.keys() == saved['cache'].keys()
    for n, value in saved['cache'].items():
        buffers[n].copy_(value)
    engine.kv_cache.set_frozen(saved['frozen'])
    engine.frame_ts.copy_(saved['frame_ts'])
    for n, v in saved['context'].items():
        engine._ctx[n].copy_(v)
    engine.model._t_pos_1f.copy_(saved['model_time_position'])
    dec = engine.vae.streaming_ae_model
    assert not dec.decoder_work_queue
    dec.decoder_memory = [None if v is None else v.to(engine.device, copy=True)
                          for v in saved['decoder_memory']]
    dec.n_frames_decoded = saved['decoder_count']
    for n, v in saved['pool'].items():
        setattr(pool, n, copy.deepcopy(v))
    torch.set_rng_state(saved['cpu_rng'])
    torch.cuda.set_rng_state(saved['cuda_rng'])
    torch.cuda.synchronize()


def signature(engine, pool, exclude_parent=False):
    saved = snapshot(engine, pool)
    if exclude_parent:
        # Hash every buffer element except exactly the overwritten parent slices.
        # Decoder, inputs, RNG, ownership and tail values remain protected too.
        for j, layer in enumerate(engine.kv_cache.layers):
            if PARENT % layer.pinned_dilation:
                continue
            key = f'layers.{j}.kv'
            value = saved['cache'][key]
            lo = slot_for(layer, PARENT) * layer.tpf
            hi = lo + layer.tpf
            saved['cache'][key] = dict(shape=list(value.shape), dtype=str(value.dtype),
                excluded=[lo, hi], before=tensor_sha(value[:, :, :, :lo]),
                after=tensor_sha(value[:, :, :, hi:]))
    result = tree_signature(saved)
    del saved
    return result


def publish_parent(pool, correction, expected_latest):
    """Offline intervention: publish a fully computed, owner-checked parent."""
    pool.check()
    if pool.task is not None or pool.latest != expected_latest or expected_latest not in [160, 163]:
        raise RuntimeError('Invalid diagnostic publication boundary')
    targets = [(j, layer, slot_for(layer, PARENT))
               for j, layer in enumerate(pool.cache.layers)
               if PARENT % layer.pinned_dilation == 0]
    if set(correction) != {j for j, _, _ in targets}:
        raise ValueError('Incomplete parent correction')
    for j, layer, slot in targets:
        if pool.owners[j][slot] != PARENT:
            raise RuntimeError('Superseded parent owner')
        value = correction[j]
        if value.shape != slot_view(layer, slot).shape or value.dtype != layer.kv.dtype or value.device != layer.kv.device:
            raise ValueError('Correction layout mismatch')
    # Every guard precedes every mutation; no tail, metadata or child repair.
    for j, layer, slot in targets:
        slot_view(layer, slot).copy_(correction[j])


def commit_audit(engine, pool, correction, expected_latest):
    before = signature(engine, pool, exclude_parent=True)
    publish_parent(pool, correction, expected_latest)
    after = signature(engine, pool, exclude_parent=True)
    assert before == after, 'Commit changed protected state'
    checks = []
    for j, layer in enumerate(engine.kv_cache.layers):
        if PARENT % layer.pinned_dilation == 0:
            actual = tensor_sha(slot_view(layer, slot_for(layer, PARENT)))
            assert actual == tensor_sha(correction[j])
            checks.append(dict(layer=j, slot=slot_for(layer, PARENT), sha256=actual))
    return dict(parent=PARENT, at=expected_latest, complete=True,
                protected_state_sha256=digest(before), protected_state_unchanged=True,
                owner_checks_before_all_writes=True, corrections=checks)


def reject_bad_commits(engine, pool, correction, base_sig):
    rejected = []
    missing = dict(correction)
    missing.pop(max(missing))
    try:
        publish_parent(pool, missing, 160)
    except ValueError as e:
        assert str(e) == 'Incomplete parent correction'
        rejected.append('incomplete_correction')
    else:
        raise AssertionError('Incomplete correction accepted')
    assert signature(engine, pool) == base_sig
    layer = pool.cache.layers[0]
    slot = slot_for(layer, PARENT)
    original_owner = pool.owners[0][slot]
    try:
        pool.owners[0][slot] = PARENT + 16
        try:
            publish_parent(pool, correction, 160)
        except RuntimeError as e:
            assert str(e) == 'Superseded parent owner'
            rejected.append('superseded_owner')
        else:
            raise AssertionError('Superseded correction accepted')
    finally:
        pool.owners[0][slot] = original_owner
    assert signature(engine, pool) == base_sig
    return rejected


def main():
    assert sha(D / 'Waypoint_Consumer_Deferral_19_protocol.json') == PROTOCOL_SHA
    protocol = json.loads((D / 'Waypoint_Consumer_Deferral_19_protocol.json').read_text())
    B.mkdir(exist_ok=False)
    (B / 'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), runs=[], parents=[])
    def save(**updates):
        state.update(updates, updated_utc=utc())
        write(B / 'status.json', state)
    save()
    sampler = None
    log = None
    active_rows = None
    try:
        files = []
        official = D / 'Waypoint_Official_Source_01'
        for item in json.loads((official / 'manifest.json').read_text())['files']:
            path = official / item['path']
            assert sha(path) == item['sha256'], path
            files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
        for name in SOURCES:
            path = D / name
            if (P / 'sources' / name).exists():
                assert sha(path) == sha(P / 'sources' / name), path
            shutil.copyfile(path, B / 'sources' / name)
            files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
        for rel, expected in [
            ('dit/model.safetensors', 'b872ad07968bae082a120a29072e61a13565086f042384ad7fdb79a7b0c50994'),
            ('dit/config.yaml', '5f335e4a0e12aa0c99691214ff509fac69449087ae12c5d2073272de96815feb'),
            ('codec/taehv1_5.pth', '806f78a06266ba58bb982d8680add1a249aefcc96237e8a0aa60298617744682'),
            ('crystal_desert_blade.jpg', '32923a2bf576b7d87f06f84a98553194945134cf8d999e48e17e759a1f4f9e02')]:
            path = A / rel
            assert sha(path) == expected, path
            files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=expected))
        controls = {}
        for source in protocol['fixed']['sources']:
            path = P / f"run{source['ordinal']}.json"
            assert sha(path) == source['sha256']
            d = json.loads(path.read_text())
            assert d['episode'] == source['episode'] and d['arm'] == 'maskedROB_P4' and d['round'] == 1
            rows = [dict(index=r['index'], buttons=r['input']['buttons'], mouse_dx=r['input']['mouse_dx'])
                    for r in d['rows'] if 137 <= r['index'] <= PARENT]
            assert [r['index'] for r in rows] == list(range(137, PARENT + 1))
            controls[source['episode']] = {r['index']: r for r in rows}
            files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
        write(B / 'source_manifest.json', dict(files=files, protocol_sha256=PROTOCOL_SHA))
        write(B / 'controls.json', controls)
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
        write(B / 'resolved_config.json', OmegaConf.to_container(engine.model_cfg, resolve=True))
        assert tensor_sha(engine.frame_ts) == sha_tensor(engine.frame_ts)
        write(B / 'runtime.json', dict(torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
            cached_noise_table_sha256=tensor_sha(engine.model.denoise_step_emb.table),
            cached_cond_sha256=[tensor_sha(b.cond_head.cache) for b in engine.model.transformer.blocks],
            scope='Same-engine state intervention; these fingerprints constrain later snapshot reuse.'))
        im = Image.open(A / 'crystal_desert_blade.jpg').convert('RGB').resize((1024, 512), Image.Resampling.BILINEAR)
        seed = torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4, 1, 1, 1)
        pool = MaskedVersionedPool(engine)
        pool.reset()
        save(status='prewarming_native')
        torch.compiler.cudagraph_mark_step_begin()
        engine.append_frame(seed)
        pool.note_native(0)
        for i in range(1, 12):
            torch.compiler.cudagraph_mark_step_begin()
            x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
            ctx = engine.prep_inputs(x, CtrlInput(button={87} if i % 2 else set(), mouse=(1. if i % 2 else -1., 0.)))
            clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
            rgb = engine.vae.decode(clean.squeeze(1)).cpu()
            maintain(engine, pool, 'native_P4', clean, ctx, i)
            assert torch.isfinite(clean).all().item()
        torch.cuda.synchronize()
        del x, ctx, clean, rgb, pool

        for episode in [466, 467]:
            save(status='building_parent19', episode=episode, frame=0)
            pool = MaskedVersionedPool(engine)
            pool.reset()
            torch.manual_seed(episode)
            torch.cuda.manual_seed_all(episode)
            gc.collect()
            torch.cuda.empty_cache()
            torch.compiler.cudagraph_mark_step_begin()
            engine.append_frame(seed)
            pool.note_native(0)
            history = []
            for i in range(1, PARENT + 1):
                torch.compiler.cudagraph_mark_step_begin()
                inp = controls[episode][i] if i >= 137 else dict(buttons=[], mouse_dx=0)
                rng0 = torch.cuda.get_rng_state()
                x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
                ctx = engine.prep_inputs(x, CtrlInput(button=set(inp['buttons']), mouse=(float(inp['mouse_dx']), 0.)))
                clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
                if i == PARENT:
                    provisional = {j: layer.kv[:, :, :, layer.L:].clone()
                                   for j, layer in enumerate(engine.kv_cache.layers)}
                rgb = engine.vae.decode(clean.squeeze(1)).cpu()
                assert torch.isfinite(clean).all().item()
                if i <= 136:
                    engine._cache_pass(clean, ctx, engine.kv_cache)
                    pool.note_native(i)
                else:
                    maintain(engine, pool, 'native_P4', clean, ctx, i)
                assert int(ctx['frame_idx'].item()) == int(ctx['frame_timestamp'].item()) == i
                history.append(dict(index=i, buttons=inp['buttons'], mouse_dx=inp['mouse_dx'],
                    rgb_sha256=tensor_sha(rgb), latent_sha256=tensor_sha(clean),
                    rng_before=tensor_sha(rng0), rng_after=tensor_sha(torch.cuda.get_rng_state())))
                if i % 16 == 0:
                    save(frame=i)
            correction = {j: layer.kv[:, :, :, layer.L:].clone()
                          for j, layer in enumerate(engine.kv_cache.layers)}
            assert len(correction) == 24 and all(PARENT % l.pinned_dilation == 0 for l in engine.kv_cache.layers)
            assert pool.latest == 160 and pool.task is None and pool.sequence == 0
            parent_clean = cpu(clean)
            parent_rgb = rgb
            for j, layer in enumerate(engine.kv_cache.layers):
                slot_view(layer, slot_for(layer, PARENT)).copy_(provisional[j])
                layer.kv[:, :, :, layer.L:].copy_(provisional[j])
            torch.cuda.synchronize()
            save(status='saving_parent19', episode=episode)
            base = snapshot(engine, pool)
            base_sig = tree_signature(base)
            assert int(engine.frame_ts.item()) == 161
            assert all(torch.isfinite(l.kv).all().item() for l in engine.kv_cache.layers)
            parent_file = B / f'episode{episode}_parent_state.pt'
            torch.save(dict(state=base, correction={j: cpu(v) for j, v in correction.items()},
                            provisional={j: cpu(v) for j, v in provisional.items()},
                            clean=parent_clean, rgb=parent_rgb, history=history), parent_file)
            parent = dict(episode=episode, parent=160, history=history,
                base_state_signature=base_sig, base_state_sha256=digest(base_sig),
                parent_snapshot=dict(path=str(parent_file), bytes=parent_file.stat().st_size, sha256=sha(parent_file)),
                negative_commit_guards=reject_bad_commits(engine, pool, correction, base_sig))
            write(B / f'episode{episode}_parent.json', parent)
            state['parents'].append({k: v for k, v in parent.items() if k not in ['history', 'base_state_signature']})
            save(status='running_consumer_deferral19')
            noise_reference = None
            for control in protocol['fixed']['controls']:
                refs = {}
                for arm in ARMS:
                    save(episode=episode, control=control['name'], arm=arm, phase='restore_parent')
                    restore(engine, pool, base)
                    assert signature(engine, pool) == base_sig, 'Parent state restore mismatch'
                    commits = []
                    if arm in ['immediate', 'immediate_repeat']:
                        commits.append(commit_audit(engine, pool, correction, 160))
                    rows = []
                    active_rows = rows
                    outputs = []
                    boundary = None
                    graph0 = int(torch._dynamo.utils.counters['stats']['unique_graphs'])
                    for i in range(161, 165):
                        save(phase='generate_child', frame=i)
                        torch.compiler.cudagraph_mark_step_begin()
                        rng0 = torch.cuda.get_rng_state()
                        x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
                        noise_sha = tensor_sha(x)
                        ctx = engine.prep_inputs(x, CtrlInput(button=set(control['buttons']), mouse=(float(control['mouse_dx']), 0.)))
                        clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
                        rgb = engine.vae.decode(clean.squeeze(1)).cpu()
                        assert torch.isfinite(clean).all().item()
                        assert tuple(rgb.shape) == (4, 512, 1024, 3) and rgb.dtype == torch.uint8
                        m = maintain(engine, pool, 'native_P4', clean, ctx, i)
                        assert int(ctx['frame_idx'].item()) == int(ctx['frame_timestamp'].item()) == i
                        assert ctx['button'].cpu().flatten().nonzero().flatten().tolist() == control['buttons']
                        assert ctx['mouse'].cpu().flatten().tolist() == [control['mouse_dx'], 0.]
                        rows.append(dict(index=i, noise_sha256=noise_sha, rgb_sha256=tensor_sha(rgb),
                            latent_sha256=tensor_sha(clean), rng_before=tensor_sha(rng0),
                            rng_after=tensor_sha(torch.cuda.get_rng_state()), finite=True, maintenance=m))
                        outputs.append(dict(index=i, rgb=rgb, latent=cpu(clean)))
                        if i == 163:
                            boundary = digest(signature(engine, pool))
                            if arm == 'deferred':
                                save(phase='commit_parent_after163')
                                commits.append(commit_audit(engine, pool, correction, 163))
                    save(phase='audit_branch')
                    final_sig = signature(engine, pool)
                    final_digest = digest(final_sig)
                    assert int(engine.frame_ts.item()) == 165 and pool.latest == 164 and pool.task is None and pool.sequence == 0
                    noise_key = [(v['noise_sha256'], v['rng_before'], v['rng_after']) for v in rows]
                    if noise_reference is None:
                        noise_reference = noise_key
                    else:
                        assert noise_key == noise_reference, 'Cross-control/arm noise changed'
                    key = [rows, boundary, final_digest]
                    if arm == 'immediate_repeat':
                        assert key == refs['immediate'], 'Repeated immediate trajectory/state differs'
                    else:
                        refs[arm] = key
                    if arm == 'omitted':
                        assert rows[:3] == refs['deferred'][0][:3]
                        assert boundary == refs['deferred'][1], 'Deferred changed precommit trajectory'
                    stem = f"episode{episode}_{control['name']}_{arm}"
                    raw = B / (stem + '.pt')
                    torch.save(dict(outputs=outputs, control=control, episode=episode, arm=arm), raw)
                    record = dict(episode=episode, control=control, arm=arm, rows=rows,
                        protocol_sha256=PROTOCOL_SHA, restored_parent_state_sha256=digest(base_sig),
                        pre_commit_boundary_state_sha256=boundary, final_state_sha256=final_digest,
                        final_state_signature=final_sig, commits=commits, tasks_drained=True, private_tasks_created=0,
                        final_frame_ts=165, final_latest=164,
                        new_graphs=int(torch._dynamo.utils.counters['stats']['unique_graphs'])-graph0,
                        output_artifact=dict(path=str(raw), bytes=raw.stat().st_size, sha256=sha(raw)))
                    write(B / (stem + '.json'), record)
                    restore(engine, pool, base)
                    assert signature(engine, pool) == base_sig, 'Postbranch restoration mismatch'
                    state['runs'].append({k: v for k, v in record.items() if k not in ['rows', 'final_state_signature']})
                    save()
                    del rows, outputs, rgb, clean, x, ctx, rng0, final_sig, record
                    active_rows = None
                    gc.collect()
            restore(engine, pool, base)
            assert signature(engine, pool) == base_sig
            del base, base_sig, correction, provisional, parent_clean, parent_rgb, parent, pool
            gc.collect()
        assert len(state['runs']) == 16
        save(status='completed_consumer_deferral19', total_descendant_blocks=64,
             same_state_restorations_verified=True, immediate_repeats_exact=True,
             deferred_omitted_precommit_exact=True, all_crosscontrol_noise_exact=True,
             timing_or_Q_trial=False)
    except BaseException:
        state.update(status='failed_consumer_deferral19', error=traceback.format_exc())
        if active_rows is not None:
            write(B / 'failed_partial_rows.json', active_rows)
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
