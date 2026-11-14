"""Fixed four-arm cost trial; all diagnostic work is outside timed windows."""
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np
import torch
from PIL import Image
from world_engine import WorldEngine, CtrlInput
import world_engine.world_engine as official_engine
from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_progressive_pool_20 import ProgressiveVersionedPool
from waypoint_continuation_driver_21 import maintain21
from probe_waypoint_consumer_deferral_19 import snapshot, restore, tree_signature, tensor_sha, digest
from probe_waypoint_progressive_20 import physical
from probe_waypoint_confirmation_08 import write, utc
from waypoint_cost_metrics_22 import ARMS, INDICES, windows, sha, identity, validate_window, validate_family

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
A = R / 'resources/waypoint_local_realtime_01'
B = R / 'runs/waypoint_cost_22'
OLD = R / 'runs/waypoint_continuation_21'
PROTOCOL_SHA = '660b8208d600ce48abb85ba6de7ab0cb6a5063c3461ff19d78bb5bc41baadc4e'
NEW_SOURCES = ['probe_waypoint_cost_22.py', 'analyze_waypoint_cost_22.py',
    'launch_waypoint_cost_22.py', 'preflight_waypoint_cost_22.py',
    'waypoint_cost_metrics_22.py', 'check_waypoint_cost_22.py', 'Waypoint_Cost_22_protocol.json']


def artifact(p):
    return dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))


def graphs():
    return int(torch._dynamo.utils.counters['stats']['unique_graphs'])


def generate(engine, inp):
    torch.compiler.cudagraph_mark_step_begin()
    noise = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
    ctx = engine.prep_inputs(noise, CtrlInput(button=set(inp['buttons']), mouse=(float(inp['mouse_dx']), 0.)))
    clean = engine._denoise_pass(noise, ctx, engine.kv_cache).clone()
    rgb = engine.vae.decode(clean.squeeze(1)).cpu()
    return clean, ctx, rgb, noise


def timed_window(engine, pool, arm, controls, captured, rows):
    start = time.perf_counter_ns()
    for index in INDICES:
        clean, ctx, rgb, noise = generate(engine, controls[index])
        host = time.perf_counter_ns()
        maintenance = maintain21(engine, pool, arm, clean, ctx, index)
        captured.append((rgb, clean, noise))
        rows.append(dict(index=index, host_ns=host, maintenance=maintenance))
    # Include the final parent's work. The next CPU frame copy naturally waits
    # for earlier single-stream maintenance; there is no extra per-block sync.
    torch.cuda.synchronize()
    end = time.perf_counter_ns()
    return start, end


def audit_frame(engine, index, inp, result, rng_before):
    clean, ctx, rgb, noise = result
    assert tuple(rgb.shape) == (4, 512, 1024, 3) and rgb.dtype == torch.uint8
    assert torch.isfinite(clean).all().item()
    assert int(ctx['frame_idx'].item()) == int(ctx['frame_timestamp'].item()) == index
    assert ctx['button'].cpu().flatten().nonzero().flatten().tolist() == inp['buttons']
    assert ctx['mouse'].cpu().flatten().tolist() == [inp['mouse_dx'], 0.]
    return dict(index=index, buttons=inp['buttons'], mouse_dx=inp['mouse_dx'], frame_timestamp=index,
        rgb_sha256=tensor_sha(rgb), latent_sha256=tensor_sha(clean), noise_sha256=tensor_sha(noise),
        rng_before=rng_before[0], cpu_rng_before=rng_before[1],
        rng_after=tensor_sha(torch.cuda.get_rng_state()), cpu_rng_after=tensor_sha(torch.get_rng_state()))


def pack_outputs(captured):
    return {kind: [cap[j].detach().cpu() for cap in captured]
            for j, kind in enumerate(('rgb', 'latent', 'noise'))}


def main():
    assert sha(D / 'Waypoint_Cost_22_protocol.json') == PROTOCOL_SHA
    protocol = json.loads((D / 'Waypoint_Cost_22_protocol.json').read_text())
    assert protocol['windows'] == windows()
    preparation = json.loads((D / 'Waypoint_Cost_22_preparation.json').read_text())
    for item in preparation['files']:
        assert sha(D / item['name']) == item['sha256'], item['name']
    B.mkdir(exist_ok=False)
    (B / 'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), runs=[], prefixes=[], warmups=[],
                 proc_start_ticks=Path('/proc/self/stat').read_text().split(') ', 1)[1].split()[19])
    def save(**updates):
        state.update(updates, updated_utc=utc())
        write(B / 'status.json', state)
    sampler = log = active = None
    save()
    try:
        summary_path = R / 'reports/Waypoint_Continuation_21/summary.json'
        manifest_path = R / 'reports/Waypoint_Continuation_21/manifest.json'
        assert sha(summary_path) == protocol['basis']['summary21_sha256']
        assert sha(manifest_path) == protocol['basis']['manifest21_sha256']
        summary = json.loads(summary_path.read_text())
        assert summary['status'] == 'completed_continuation21_analysis'
        old_manifest = json.loads(manifest_path.read_text())
        files = {}
        # Only dependencies this trial uses: source, assets and supplied controls.
        # Historical raw parent snapshots and old review media are not read again.
        for item in old_manifest['source_files']:
            path = Path(item['path'])
            if str(path).startswith((str(D) + '/', str(A) + '/', str(R / 'runs/waypoint_confirmation_08') + '/')):
                assert sha(path) == item['sha256'], str(path)
                files[str(path)] = item
        source_expected = next(x['sha256'] for x in old_manifest['source_files']
                               if x['path'].endswith('/src/world_engine.py'))
        assert sha(Path(official_engine.__file__)) == source_expected
        for name in NEW_SOURCES:
            path = D / name
            shutil.copyfile(path, B / 'sources' / name)
            files[str(path)] = artifact(path)
        for path in (summary_path, manifest_path, D / 'Waypoint_Cost_22_preparation.json'):
            files[str(path)] = artifact(path)
        old_records = {}
        for item in old_manifest['verified_artifacts']:
            path = Path(item['path'])
            if path.suffix == '.json' and path.parent == OLD:
                assert sha(path) == item['sha256']
                data = json.loads(path.read_text())
                old_records[(data['episode'], data['arm'])] = data
                files[str(path)] = item
        assert len(old_records) == 8
        controls = {}
        for item in protocol['source_controls']:
            path = R / f"runs/waypoint_confirmation_08/run{item['ordinal']}.json"
            assert sha(path) == item['sha256']
            data = json.loads(path.read_text())
            assert data['episode'] == item['episode'] and data['arm'] == 'maskedROB_P4'
            controls[item['episode']] = {r['index']: r['input'] for r in data['rows']}
            assert sorted(controls[item['episode']]) == list(range(137, 380))
            assert all(r['input']['buttons'] in ([], [87]) for r in data['rows'])
        write(B / 'controls.json', controls)
        write(B / 'source_manifest.json', dict(files=list(files.values()), protocol_sha256=PROTOCOL_SHA))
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
        assert runtime == json.loads((OLD / 'runtime.json').read_text())
        write(B / 'runtime.json', runtime)
        im = Image.open(A / 'crystal_desert_blade.jpg').convert('RGB').resize((1024, 512), Image.Resampling.BILINEAR)
        seed = torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4, 1, 1, 1)
        for arm in ARMS:
            save(status='warming_cost22', arm=arm)
            pool = ProgressiveVersionedPool(engine) if 'progressive' in arm else MaskedVersionedPool(engine)
            pool.reset()
            torch.manual_seed(464)
            torch.cuda.manual_seed_all(464)
            torch.compiler.cudagraph_mark_step_begin()
            engine.append_frame(seed)
            pool.note_native(0)
            for index in range(1, 12):
                inp = dict(buttons=[87] if index % 2 else [], mouse_dx=1 if index % 2 else -1)
                rng = (tensor_sha(torch.cuda.get_rng_state()), tensor_sha(torch.get_rng_state()))
                result = generate(engine, inp)
                audit_frame(engine, index, inp, result, rng)
                maintain21(engine, pool, arm, result[0], result[1], index)
            torch.cuda.synchronize()
            assert pool.task is None and pool.latest == 11
            state['warmups'].append(dict(arm=arm, blocks=11, tasks_drained=True))
            del result, pool
            gc.collect()
        all_runs, references, raw_by_semantic = [], {}, {}
        for episode in (466, 467):
            save(status='building_cost22_prefix', episode=episode)
            pool = MaskedVersionedPool(engine)
            pool.reset()
            torch.manual_seed(episode)
            torch.cuda.manual_seed_all(episode)
            torch.compiler.cudagraph_mark_step_begin()
            engine.append_frame(seed)
            pool.note_native(0)
            prefix_rows = []
            for index in range(1, 140):
                inp = dict(buttons=[], mouse_dx=0) if index <= 136 else controls[episode][index]
                rng = (tensor_sha(torch.cuda.get_rng_state()), tensor_sha(torch.get_rng_state()))
                result = generate(engine, inp)
                prefix_rows.append(audit_frame(engine, index, inp, result, rng))
                if index <= 136:
                    engine._cache_pass(result[0], result[1], engine.kv_cache)
                    pool.note_native(index)
                else:
                    maintain21(engine, pool, 'native_P4', result[0], result[1], index)
                if index == 136:
                    state136 = digest(tree_signature(snapshot(engine, pool)))
            prefix = snapshot(engine, pool)
            prefix_sig = tree_signature(prefix)
            assert int(engine.frame_ts.item()) == 140 and pool.latest == 139 and pool.task is None
            bridges = {arm: dict(prefix136_state_exact=state136 == old_records[(episode, arm)]['prefix_state_sha256'],
                first3_rows_exact=prefix_rows[-3:] == old_records[(episode, arm)]['rows'][:3]) for arm in ARMS}
            prefix_record = dict(episode=episode, rows=prefix_rows, state136_sha256=state136,
                prefix_state_signature=prefix_sig, prefix_state_sha256=digest(prefix_sig), bridge21=bridges)
            write(B / f'episode{episode}_prefix.json', prefix_record)
            state['prefixes'].append(dict(episode=episode, state_sha256=digest(prefix_sig), bridge21=bridges))
            del pool, result
            for spec in [w for w in windows() if w['episode'] == episode]:
                arm = spec['arm']
                save(status='running_cost22', **spec)
                pool = ProgressiveVersionedPool(engine) if 'progressive' in arm else MaskedVersionedPool(engine)
                restore(engine, pool, prefix)
                assert tree_signature(snapshot(engine, pool)) == prefix_sig
                captured, rows = [], []
                active = captured
                gc.collect()
                torch.cuda.reset_peak_memory_stats()
                graph0 = graphs()
                torch.cuda.synchronize()
                start, end = timed_window(engine, pool, arm, controls[episode], captured, rows)
                new_graphs = graphs() - graph0
                peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
                save(phase='post_window_verification')
                assert pool.task is None
                final = physical(engine, pool)
                finite = True
                for row, (rgb, clean, noise) in zip(rows, captured, strict=True):
                    assert rgb.shape == (4, 512, 1024, 3) and rgb.dtype == torch.uint8
                    finite = finite and torch.isfinite(clean).all().item() and torch.isfinite(noise).all().item()
                    inp = controls[episode][row['index']]
                    row.update(buttons=inp['buttons'], mouse_dx=inp['mouse_dx'], rgb_sha256=tensor_sha(rgb),
                        latent_sha256=tensor_sha(clean), noise_sha256=tensor_sha(noise))
                retained = sum(t.numel() * t.element_size() for cap in captured for t in cap[1:])
                old_rows = {r['index']: r for r in old_records[(episode, arm)]['rows']}
                bridge = [all(row[k] == old_rows[row['index']][k]
                    for k in ('buttons', 'mouse_dx', 'rgb_sha256', 'latent_sha256', 'noise_sha256')) for row in rows]
                record = dict(**spec, protocol_sha256=PROTOCOL_SHA, rows=rows,
                    prefix_state_sha256=digest(prefix_sig), final_state_signature=final, final_state_sha256=digest(final),
                    events=copy.deepcopy(pool.events), new_graphs=new_graphs, tasks_drained=pool.task is None,
                    all_outputs_finite=bool(finite), final_frame_ts=int(engine.frame_ts.item()), final_latest=pool.latest,
                    full_clean_equivalents=sum(r['maintenance']['clean_units'] for r in rows) / 4,
                    tasks_started=sum(r['maintenance']['started'] for r in rows),
                    tasks_completed=sum(r['maintenance']['completed'] for r in rows), private_tasks_created=pool.sequence,
                    window_start_ns=start, window_end_ns=end, final_sync_inside_window=True,
                    retained_diagnostic_GPU_bytes=retained, allocator_peaks=peaks,
                    bridge21=dict(prefix=bridges[arm], matching_output_blocks=sum(bridge), output_blocks=len(bridge)),
                    quality_or_live_realtime_claim=False)
                path = B / f"run{spec['ordinal']}.json"
                write(path, record)  # Preserve even a graph/repeat-invalid window.
                validate_window(record)
                current = identity(record)
                for key in [(episode, arm), (episode, 'private_progressive_P4' if arm == 'progressive_P4' else 'progressive_P4')]:
                    if key in references and (key[1] == arm or 'progressive' in arm):
                        assert current == references[key], ('same_policy_or_repeat_difference', key, spec)
                references[(episode, arm)] = current
                semantic = 'progressive' if 'progressive' in arm else arm
                key = episode, semantic
                if key not in raw_by_semantic:
                    raw_path = B / f'{episode}_{semantic}_outputs.pt'
                    torch.save(pack_outputs(captured), raw_path)
                    raw_by_semantic[key] = artifact(raw_path)
                record['raw_outputs'] = raw_by_semantic[key]
                write(path, record)
                all_runs.append(record)
                state['runs'].append({k: record[k] for k in ('ordinal', 'episode', 'repeat', 'arm', 'new_graphs', 'bridge21', 'raw_outputs')})
                save(phase='window_complete')
                active = None
                del captured, rows, pool, rgb, clean, noise, current, final, record
                gc.collect()
            del prefix, prefix_sig, prefix_rows, prefix_record
            gc.collect()
        validate_family(all_runs)
        assert len(state['runs']) == 16 and len(raw_by_semantic) == 6
        save(status='completed_cost22', total_generated_blocks=1346, timed_blocks=1024,
             same_visibility_block_comparisons=256, same_arm_repeat_block_comparisons=512)
    except BaseException:
        state.update(status='failed_cost22', error=traceback.format_exc())
        if active is not None:
            try:
                torch.save(pack_outputs(active), B / 'failed_partial_outputs.pt')
            except BaseException:
                state['partial_preservation_error'] = traceback.format_exc()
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
