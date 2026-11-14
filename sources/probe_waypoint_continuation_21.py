"""Eight fixed continuous rollouts; same-visibility proof and matched review media."""
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback

import numpy as np
import torch
from PIL import Image
from world_engine import WorldEngine, CtrlInput
from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_progressive_pool_20 import ProgressiveVersionedPool
from waypoint_versioned_pool_03 import tensor_bytes
from waypoint_continuation_driver_21 import maintain21
from probe_waypoint_consumer_deferral_19 import snapshot, restore, tree_signature, tensor_sha, digest, cpu, SOURCES as SOURCES19
from probe_waypoint_progressive_20 import physical, NEW_SOURCES as SOURCES20
from probe_waypoint_confirmation_08 import canonical, sha, utc, write

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
A = R / 'resources/waypoint_local_realtime_01'
B = R / 'runs/waypoint_continuation_21'
OLD = R / 'runs/waypoint_confirmation_quality_09'
PROTOCOL_SHA = '25f2e3ca2409d5521ac6e3ee94740a6d82ff6ab79b2b2fac2f7696efcf961b46'
SOURCES = ['probe_waypoint_continuation_21.py', 'analyze_waypoint_continuation_21.py',
    'launch_waypoint_continuation_21.py', 'waypoint_continuation_driver_21.py',
    'check_waypoint_continuation_driver_21.py', 'audit_waypoint_media_reuse_21.py',
    'Waypoint_Continuation_21_protocol.json', 'probe_waypoint_confirmation_quality_09.py']
OLD_ARM = {'native_P4': 'native_P4', 'atomic_P4': 'maskedROB_P4'}


def artifact(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def encode_video(frames, path):
    command = [str(R / 'tools/flashdreams-ffmpeg-01/bin/ffmpeg'), '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '1024x512', '-framerate', '60',
        '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '4', '-crf', '20', '-pix_fmt', 'yuv420p', str(path)]
    child = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for rgb in frames:
            child.stdin.write(rgb.numpy().tobytes())
        child.stdin.close()
        assert child.wait() == 0
    except BaseException:
        child.kill()
        child.wait()
        raise
    info = json.loads(subprocess.check_output([str(R / 'native/bin/ffprobe'), '-v', 'error',
        '-select_streams', 'v:0', '-show_entries', 'stream=width,height,nb_frames,r_frame_rate',
        '-of', 'json', str(path)], text=True))['streams'][0]
    assert (info['width'], info['height'], int(info['nb_frames']), info['r_frame_rate']) == (1024, 512, 972, '60/1')
    return info


def main():
    assert sha(D / 'Waypoint_Continuation_21_protocol.json') == PROTOCOL_SHA
    protocol = json.loads((D / 'Waypoint_Continuation_21_protocol.json').read_text())
    B.mkdir(exist_ok=False)
    (B / 'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), runs=[], prefixes=[],
                 timing_trial=False, human_quality_judgment_pending=True)
    def save(**changes):
        state.update(changes, updated_utc=utc())
        write(B / 'status.json', state)
    save()
    sampler = log = None
    active_rows = active_rgb = active_latents = None
    try:
        qualified = json.loads((R / 'reports/Waypoint_Progressive_Qualification_20/summary.json').read_text())
        assert qualified['status'] == 'completed_progressive_qualification20_analysis'
        old_source = json.loads((R / 'runs/waypoint_progressive_20/source_manifest.json').read_text())
        files = {}
        for item in old_source['files']:
            assert sha(Path(item['path'])) == item['sha256'], item['path']
            files[item['path']] = item
        for name in dict.fromkeys(SOURCES + SOURCES20 + SOURCES19):
            path = D / name
            shutil.copyfile(path, B / 'sources' / name)
            files[str(path)] = artifact(path)
        reuse_path = R / 'reports/Waypoint_Continuation_21_Reuse_Audit/summary.json'
        assert sha(reuse_path) == '49c55ffdc3a28b3267824e73b192144b7b48bcb017c9e2c16baa6ff3fb62a6a3'
        reuse = json.loads(reuse_path.read_text())
        assert reuse['status'] == 'completed_existing_media_reuse_audit21' and not reuse['CUDA_initialized']
        files[str(reuse_path)] = artifact(reuse_path)
        old_records, old_assets = {}, {}
        for item in reuse['sources']:
            path = Path(item['record_path'])
            assert sha(path) == item['record_sha256']
            old_records[(item['episode'], item['arm'])] = json.loads(path.read_text())
            old_assets[(item['episode'], item['arm'])] = item
            files[str(path)] = artifact(path)
            # Raw content was just verified by the CPU audit; pin that audit's
            # hash here and recheck full raw content again in final CPU analysis.
            assert sha(Path(item['video']['path'])) == item['video']['sha256']
        controls = {}
        for item in protocol['fixed']['source_controls']:
            path = R / f"runs/waypoint_confirmation_08/run{item['ordinal']}.json"
            assert sha(path) == item['sha256']
            source = json.loads(path.read_text())
            assert source['episode'] == item['episode'] and source['arm'] == 'maskedROB_P4'
            assert [r['index'] for r in source['rows']] == list(range(137, 380))
            controls[item['episode']] = {r['index']: r['input'] for r in source['rows']}
            files[str(path)] = artifact(path)
        schedule = subprocess.run([os.sys.executable, str(D / 'check_waypoint_continuation_driver_21.py')],
            cwd=D, text=True, capture_output=True, check=True)
        schedule_result = json.loads(schedule.stdout)
        assert schedule_result['status'] == 'passed_continuation_schedule21'
        write(B / 'schedule_check.json', schedule_result)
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
        assert runtime == json.loads((R / 'runs/waypoint_progressive_20/runtime.json').read_text())
        write(B / 'runtime.json', runtime)
        im = Image.open(A / 'crystal_desert_blade.jpg').convert('RGB').resize((1024, 512), Image.Resampling.BILINEAR)
        seed = torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4, 1, 1, 1)

        def generate(index, inp):
            torch.compiler.cudagraph_mark_step_begin()
            rng, cpu_rng = tensor_sha(torch.cuda.get_rng_state()), tensor_sha(torch.get_rng_state())
            x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
            noise = tensor_sha(x)
            ctx = engine.prep_inputs(x, CtrlInput(button=set(inp['buttons']), mouse=(float(inp['mouse_dx']), 0.)))
            clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
            rgb = engine.vae.decode(clean.squeeze(1)).cpu()
            assert torch.isfinite(clean).all().item()
            assert tuple(rgb.shape) == (4, 512, 1024, 3) and rgb.dtype == torch.uint8
            assert int(ctx['frame_idx'].item()) == int(ctx['frame_timestamp'].item()) == index
            assert ctx['button'].cpu().flatten().nonzero().flatten().tolist() == inp['buttons']
            assert ctx['mouse'].cpu().flatten().tolist() == [inp['mouse_dx'], 0.]
            row = dict(index=index, buttons=inp['buttons'], mouse_dx=inp['mouse_dx'], frame_timestamp=index,
                rgb_sha256=tensor_sha(rgb), latent_sha256=tensor_sha(clean), noise_sha256=noise,
                rng_before=rng, rng_after=tensor_sha(torch.cuda.get_rng_state()),
                cpu_rng_before=cpu_rng, cpu_rng_after=tensor_sha(torch.get_rng_state()))
            return clean, ctx, rgb, row

        exact_pairs = []
        for episode in [466, 467]:
            save(status='building_common_prefix21', episode=episode, frame=0)
            pool = MaskedVersionedPool(engine)
            pool.reset()
            torch.manual_seed(episode)
            torch.cuda.manual_seed_all(episode)
            torch.compiler.cudagraph_mark_step_begin()
            engine.append_frame(seed)
            pool.note_native(0)
            prefix_rows = []
            for i in range(1, 137):
                clean, ctx, rgb, row = generate(i, dict(buttons=[], mouse_dx=0))
                engine._cache_pass(clean, ctx, engine.kv_cache)
                pool.note_native(i)
                prefix_rows.append(row)
                if i % 32 == 0:
                    save(frame=i)
            prefix = snapshot(engine, pool)
            prefix_sig = tree_signature(prefix)
            assert int(engine.frame_ts.item()) == 137 and pool.latest == 136 and pool.task is None
            prefix_record = dict(episode=episode, rows=prefix_rows, complete_state_signature=prefix_sig,
                complete_state_sha256=digest(prefix_sig), snapshot_storage='CPU RAM only; frozen derivation retained')
            write(B / f'episode{episode}_prefix.json', prefix_record)
            state['prefixes'].append(dict(episode=episode, complete_state_sha256=digest(prefix_sig), blocks=136))
            del pool, clean, ctx, rgb
            gc.collect()
            references = {}
            input_reference = None
            for arm in protocol['fixed'][f'order{episode}']:
                save(status='running_continuation21', episode=episode, arm=arm, frame=136)
                progressive = 'progressive' in arm
                private = arm == 'private_progressive_P4'
                pool = ProgressiveVersionedPool(engine) if progressive else MaskedVersionedPool(engine)
                restore(engine, pool, prefix)
                assert tree_signature(snapshot(engine, pool)) == prefix_sig, 'Prefix restore differs'
                gc.collect()
                torch.cuda.reset_peak_memory_stats()
                rows, captured, latents, corrections, memory_trace = [], [], [], {}, []
                active_rows, active_rgb, active_latents = rows, captured, latents
                total_units = started = completed = 0
                max_payload = 0
                def segment_done(p, part):
                    nonlocal max_payload
                    t = p.task
                    key = f'{t.frame}:{part}'
                    assert key not in corrections
                    corrections[key] = [tensor_sha(t.corrections[j]) for j in range(6 * part, 6 * (part + 1))]
                    max_payload = max(max_payload, tensor_bytes(t.corrections))
                for index in range(137, 380):
                    clean, ctx, rgb, row = generate(index, controls[episode][index])
                    m = maintain21(engine, pool, arm, clean, ctx, index, segment_done)
                    total_units += m['clean_units']
                    started += m['started']
                    completed += m['completed']
                    rows.append(row)
                    if not private:
                        captured.append(rgb)
                        latents.append(cpu(clean))
                    memory_trace.append(dict(index=index, active_parent=None if pool.task is None else pool.task.frame,
                        retained_correction_bytes=0 if pool.task is None else tensor_bytes(pool.task.corrections),
                        sampled_owned_highwater_bytes=pool.max_owned_bytes,
                        sampled_scratch_highwater_bytes=pool.max_scratch_bytes))
                    if arm == 'progressive_P4':
                        assert pool.task is None or not pool.task.corrections
                    if index % 16 == 0:
                        save(frame=index)
                    del clean, ctx, rgb
                assert pool.task is None and pool.latest == 379 and int(engine.frame_ts.item()) == 380
                assert total_units == 240 and started == completed == 60
                assert len(corrections) == (0 if arm == 'native_P4' else 240)
                assert max_payload == (0 if arm == 'native_P4' else (12 if arm == 'progressive_P4' else 48) * 2**20)
                final = physical(engine, pool)
                noise_fields = ['index', 'buttons', 'mouse_dx', 'frame_timestamp', 'noise_sha256',
                    'rng_before', 'rng_after', 'cpu_rng_before', 'cpu_rng_after']
                admitted = [{k: r[k] for k in noise_fields} for r in rows]
                if input_reference is None:
                    input_reference = admitted
                assert admitted == input_reference, 'Input or noise differs between methods'
                same_policy = dict(rows=rows, final=final, events=copy.deepcopy(pool.events), corrections=corrections)
                references[arm] = same_policy
                peer = 'progressive_P4' if private else 'private_progressive_P4'
                if progressive and peer in references:
                    assert same_policy == references[peer], ('continuous_same_visibility_mismatch', episode, arm)
                    exact_pairs.append(dict(episode=episode, blocks=243, correction_groups=240,
                        full_final_state_sha256=digest(final), exact=True))
                save(phase='verify_reuse_and_preserve_outputs', frame=379)
                reused = False
                mismatch = []
                raw_info = video_info = latent_info = video_probe = None
                if arm in OLD_ARM:
                    old = old_records[(episode, OLD_ARM[arm])]
                    for row, previous in zip(prefix_rows + rows, old['rows'], strict=True):
                        bad = [k for k in previous if row[k] != previous[k]]
                        if bad:
                            mismatch.append(dict(index=row['index'], fields=bad))
                    old_kv_exact = canonical(engine.kv_cache) == old['final_KV']
                    reused = not mismatch and old_kv_exact
                    if reused:
                        entry = old_assets[(episode, OLD_ARM[arm])]
                        raw_info, video_info, video_probe = entry['raw'], entry['video'], entry['probe']
                else:
                    old_kv_exact = None
                if not private:
                    path = B / f'{episode}_{arm}_latents.pt'
                    torch.save(torch.stack(latents), path)
                    latent_info = artifact(path)
                    if not reused:
                        path = B / f'{episode}_{arm}_frames.pt'
                        torch.save(torch.cat(captured), path)
                        raw_info = artifact(path)
                        path = B / f'{episode}_{arm}_native60fps.mp4'
                        video_probe = encode_video(captured, path)
                        video_info = artifact(path)
                record = dict(episode=episode, arm=arm, rows=rows, prefix_state_sha256=digest(prefix_sig),
                    final_state_signature=final, final_state_sha256=digest(final), events=pool.events,
                    correction_hashes=corrections, memory_trace=memory_trace,
                    total_clean_units=total_units, started_tasks=started, completed_tasks=completed, tasks_drained=True,
                    max_correction_payload_bytes=max_payload, sampled_owned_highwater_bytes=pool.max_owned_bytes,
                    sampled_scratch_highwater_bytes=pool.max_scratch_bytes, max_old_slots=pool.max_old_slots,
                    diagnostic_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                    diagnostic_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                    memory_scope='Same-engine diagnostic accounting; allocator peaks include checks and compilation; not live performance.',
                    frames=972, fps=60, all_frames_included=not private, raw=raw_info, latents=latent_info,
                    video=video_info, video_probe=video_probe, reused_baseline_media=reused,
                    old_row_mismatches=mismatch, old_final_KV_exact=old_kv_exact,
                    old_record_path=old_assets[(episode, OLD_ARM[arm])]['record_path'] if arm in OLD_ARM else None,
                    input_scope='Frozen actual admitted inputs replayed offline; no wall-clock FPS or visible response proof.')
                write(B / f'{episode}_{arm}.json', record)
                state['runs'].append({k: v for k, v in record.items() if k not in ['rows', 'final_state_signature', 'events', 'correction_hashes', 'memory_trace', 'old_row_mismatches']})
                save(phase='arm_complete')
                active_rows = active_rgb = active_latents = None
                del pool, rows, captured, latents, corrections, record, final, same_policy, admitted, memory_trace
                gc.collect()
            del prefix, prefix_sig, prefix_rows, prefix_record, references
            gc.collect()
        assert len(state['runs']) == 8 and len(exact_pairs) == 2
        save(status='completed_continuation21', total_generated_blocks=2216, arm_generated_blocks=1944,
             same_visibility_replays=exact_pairs, all_input_noise_sequences_equal=True,
             no_performance_or_human_Q_claim=True)
    except BaseException:
        state.update(status='failed_continuation21', error=traceback.format_exc())
        if active_rows is not None:
            write(B / 'failed_partial_rows.json', active_rows)
            torch.save(dict(rgb=active_rgb, latents=active_latents), B / 'failed_partial_CPU_outputs.pt')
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
