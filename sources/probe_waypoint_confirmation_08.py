"""Frozen two-episode confirmation; no action forecast or adaptive trial search."""
import datetime
import gc
import hashlib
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
from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_timed_inputs_08 import TimedControls, audit_admissions
from probe_waypoint_masked_live_04 import shared_maintain
from probe_waypoint_official_g0_01 import sha_tensor

R = Path('/home/ws/work/kv_video_exp')
D = R/'research'
A = R/'resources/waypoint_local_realtime_01'
B = R/'runs/waypoint_confirmation_08'
PROTOCOL = D/'Waypoint_Next_08_protocol.json'
PROTOCOL_SHA = 'b90c1794d76b5e430bad24c5815cec0163b039f1c46351c49e56355c683b0f1b'
SOURCES = ['probe_waypoint_confirmation_08.py', 'Waypoint_Next_08_protocol.json',
           'waypoint_timed_inputs_08.py', 'check_waypoint_inputs_08.py',
           'waypoint_masked_pool_04.py', 'waypoint_versioned_pool_03.py',
           'probe_waypoint_masked_live_04.py', 'probe_waypoint_official_g0_01.py',
           'waypoint_timed_inputs_02.py', 'analyze_waypoint_confirmation_08.py',
           'analyze_lingbot_continuous_playout_01.py', 'analyze_lingbot_continuous_control_01.py',
           'lingbot_continuous_control_01.py', 'check_waypoint_confirmation_08.py']


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def canonical(cache):
    return [dict(name=n, shape=list(v.shape), dtype=str(v.dtype), sha256=sha_tensor(v))
            for n, v in cache.named_buffers()]


def maintain(engine, pool, arm, clean, ctx, i):
    return shared_maintain(engine, pool, 'ROB_P4' if arm == 'maskedROB_P4' else arm, clean, ctx, i)


def graphs():
    return int(torch._dynamo.utils.counters['stats']['unique_graphs'])


def fingerprint_sources():
    assert sha(PROTOCOL) == PROTOCOL_SHA
    official = D/'Waypoint_Official_Source_01'
    manifest = json.loads((official/'manifest.json').read_text())
    files = []
    for entry in manifest['files']:
        path = official/entry['path']
        assert sha(path) == entry['sha256'], path
        files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=entry['sha256']))
    for rel, expected in [
        ('dit/model.safetensors', 'b872ad07968bae082a120a29072e61a13565086f042384ad7fdb79a7b0c50994'),
        ('codec/taehv1_5.pth', '806f78a06266ba58bb982d8680add1a249aefcc96237e8a0aa60298617744682'),
        ('crystal_desert_blade.jpg', '32923a2bf576b7d87f06f84a98553194945134cf8d999e48e17e759a1f4f9e02')]:
        path = A/rel
        assert sha(path) == expected, path
        files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=expected))
    shutil.copyfile(official/'manifest.json', B/'sources/official_manifest.json')
    for name in SOURCES:
        path = D/name
        shutil.copyfile(path, B/'sources'/name)
        files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path)))
    write(B/'source_manifest.json', dict(files=files, protocol_sha256=PROTOCOL_SHA))


def main():
    B.mkdir(exist_ok=False)
    (B/'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), runs=[], replays=[])
    def save(**updates):
        state.update(updates, updated_utc=utc())
        write(B/'status.json', state)
    save()
    sampler = None
    log = None
    source = None
    active_rows = None
    try:
        fingerprint_sources()
        audit = json.loads((R/'runs/waypoint_masked_pool_04/status.json').read_text())
        assert audit['status'] == 'completed_exact_masked_pool_audit' and audit['old_new184_RGB_RNG_finalKV_exact']
        cpu = subprocess.run([os.sys.executable, str(D/'check_waypoint_inputs_08.py')],
                             check=True, text=True, capture_output=True)
        write(B/'input_preflight.json', json.loads(cpu.stdout))
        cpu = subprocess.run([os.sys.executable, str(D/'check_waypoint_confirmation_08.py')],
                             check=True, text=True, capture_output=True)
        write(B/'analysis_preflight.json', json.loads(cpu.stdout))
        protocol = json.loads(PROTOCOL.read_text())
        arms = [a['name'] for a in protocol['arms']]
        order = [(episode, rep, arm) for episode in [466, 467] for rep in [1, 2]
                 for arm in protocol['run_budget'][f'order_seed{episode}_round{rep}']]
        assert len(order) == 16
        log = (B/'gpu.csv').open('x')
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem',
                                    '--format=csv', '-l', '1'], stdout=log, stderr=subprocess.DEVNULL,
                                   env=dict(os.environ, TZ='UTC'))
        save(status='loading', sampler_pid=sampler.pid)
        torch.manual_seed(464)
        torch.cuda.manual_seed_all(464)
        engine = WorldEngine(str(A/'dit'), quant=None, device='cuda', dtype=torch.bfloat16,
                             model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'), 'auto_aspect_ratio':False})
        cfg = engine.model_cfg
        assert cfg.inference_fps == 60 and cfg.temporal_compression == 4 and cfg.base_fps == 15
        assert engine.ts_mult == 1
        assert list(cfg.scheduler_sigmas) == [1.0,.9,.75,.3,0.0]
        save(torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
             time_contract=dict(native_inference_fps=60, temporal_compression=4, base_fps=15,
                                ts_mult=engine.ts_mult, playback_fps=30, native_realtime_claim=False))
        im = Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512), Image.Resampling.BILINEAR)
        seed = torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4,1,1,1)
        for arm in arms:
            save(status='prewarming', arm=arm)
            pool = MaskedVersionedPool(engine)
            pool.reset()
            torch.compiler.cudagraph_mark_step_begin()
            engine.append_frame(seed)
            pool.note_native(0)
            for i in range(1,12):
                torch.compiler.cudagraph_mark_step_begin()
                x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
                ctx = engine.prep_inputs(x, CtrlInput(button={87} if i%2 else set(), mouse=(1. if i%2 else -1.,0.)))
                clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
                rgb = engine.vae.decode(clean.squeeze(1)).cpu()
                maintain(engine, pool, arm, clean, ctx, i)
            assert pool.task is None
            torch.cuda.synchronize()
        del x, ctx, clean, rgb, pool
        prefixes = {}
        references = {}

        def prefill(episode):
            pool = MaskedVersionedPool(engine)
            pool.reset()
            torch.manual_seed(episode)
            torch.cuda.manual_seed_all(episode)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter_ns()
            torch.compiler.cudagraph_mark_step_begin()
            engine.append_frame(seed)
            pool.note_native(0)
            prefix = []
            for i in range(1,137):
                torch.compiler.cudagraph_mark_step_begin()
                rng0 = torch.cuda.get_rng_state()
                x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
                ctx = engine.prep_inputs(x, CtrlInput(mouse=(0.,0.)))
                clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
                rgb = engine.vae.decode(clean.squeeze(1)).cpu()
                engine._cache_pass(clean, ctx, engine.kv_cache)
                pool.note_native(i)
                prefix.append(dict(index=i, rgb_sha256=sha_tensor(rgb), rng_before=sha_tensor(rng0),
                                   rng_after=sha_tensor(torch.cuda.get_rng_state())))
                if i%32 == 0:
                    save(phase='native_prefill', action=i)
            torch.cuda.synchronize()
            if episode in prefixes:
                assert prefix == prefixes[episode], ('Native prefill mismatch', episode)
            else:
                prefixes[episode] = prefix
            return pool, prefix, (time.perf_counter_ns()-t0)/1e9

        def step(pool, arm, index, inp):
            rng0 = torch.cuda.get_rng_state()
            x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
            ctx = engine.prep_inputs(x, CtrlInput(button=set(inp['buttons']), mouse=(float(inp['mouse_dx']),0.)))
            observed = {k:ctx[k].clone() for k in ['button','mouse','frame_idx','frame_timestamp']}
            clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
            rgb = engine.vae.decode(clean.squeeze(1)).cpu()
            host = time.perf_counter_ns()
            m = maintain(engine, pool, arm, clean, ctx, index)
            torch.cuda.synchronize()
            end = time.perf_counter_ns()
            row = dict(index=index, input=inp, host_ns=host, end_ns=end, frames=4, maintenance=m,
                       generation_host_ms=(host-inp['admitted_ns'])/1e6,
                       maintenance_ms=(end-host)/1e6, active_cycle_ms=(end-inp['admitted_ns'])/1e6)
            return row, (rgb, rng0, torch.cuda.get_rng_state()), observed

        def finish_hashes(rows, captured, contexts):
            for row, cap, cc in zip(rows,captured,contexts):
                assert tuple(cap[0].shape) == (4,512,1024,3) and cap[0].dtype == torch.uint8
                assert cc['button'].cpu().flatten().nonzero().flatten().tolist() == row['input']['buttons']
                assert cc['mouse'].cpu().flatten().tolist() == [row['input']['mouse_dx'],0.]
                assert cc['frame_idx'].item() == row['index']
                assert cc['frame_timestamp'].item() == row['index']*engine.ts_mult
                row.update(rgb_sha256=sha_tensor(cap[0]), rng_before=sha_tensor(cap[1]), rng_after=sha_tensor(cap[2]),
                           frame_idx=int(cc['frame_idx'].item()), frame_timestamp=int(cc['frame_timestamp'].item()))

        for ordinal,(episode,rep,arm) in enumerate(order):
            save(status='running_live', ordinal=ordinal, episode=episode, round=rep, arm=arm, phase='prefill', action=0)
            pool,prefix,prefill_seconds = prefill(episode)
            graph0 = graphs()
            rows,captured,contexts = [],[],[]
            active_rows = rows
            save(phase='independent_inputs_25s', action=137)
            anchor = dict(perf_ns=time.perf_counter_ns(), unix_ns=time.time_ns())
            source = TimedControls(episode)
            producer_end = source.origin_ns+25*10**9
            while time.perf_counter_ns()<producer_end or pool.task is not None or not source.done.is_set() or source.has_pending():
                if source.error:
                    raise RuntimeError(source.error)
                i = 137+len(rows)
                torch.compiler.cudagraph_mark_step_begin()
                inp = source.admit()
                row,cap,cc = step(pool,arm,i,inp)
                rows.append(row)
                captured.append(cap)
                contexts.append(cc)
            events = source.finish()
            # Capture allocator peaks before hashing final state or copying audit payloads.
            peaks = dict(peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                         peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            new_graphs = graphs()-graph0
            save(phase='post_timing_audit', action=rows[-1]['index'])
            input_audit = audit_admissions(events,rows)
            finish_hashes(rows,captured,contexts)
            run = dict(ordinal=ordinal, episode=episode, round=rep, arm=arm, input_hz=120,
                       protocol_sha256=PROTOCOL_SHA, origin_ns=source.origin_ns, clock_anchor=anchor,
                       planned_inputs_sha256=source.schedule_sha256, rows=rows, events=events,
                       prefix=prefix, input_audit=input_audit, new_live_graphs=new_graphs,
                       prefill_seconds=prefill_seconds, producer_target_seconds=25,
                       measured_wall_seconds=(rows[-1]['end_ns']-source.origin_ns)/1e9,
                       drain_after_producer_ms=max(0,rows[-1]['end_ns']-producer_end)/1e6,
                       max_owned_MiB=pool.max_owned_bytes/2**20, max_scratch_MiB=pool.max_scratch_bytes/2**20,
                       max_saved_old_slots=pool.max_old_slots, elided_slot_copies=pool.elided_slot_copies,
                       elided_slot_bytes=pool.elided_slot_bytes, tasks_drained=pool.task is None,
                       publication_events=pool.events, owners=pool.owners, final_KV=canonical(engine.kv_cache),
                       final_frame_ts=int(engine.frame_ts.item()), frozen_flag=engine.kv_cache._is_frozen,
                       **peaks)
            # Persist the entire timing attempt before a qualification assertion can fail.
            write(B/f'run{ordinal}.json',run)
            assert new_graphs == 0, ('Live compilation',ordinal,new_graphs)
            assert run['tasks_drained']
            if arm == 'maskedROB_P4' and rep == 1:
                references[episode] = run
            state['runs'].append({k:v for k,v in run.items() if k not in ['rows','events','prefix','owners','final_KV','publication_events']})
            save()
            del rows,events,captured,contexts,row,cap,cc,run,pool,source
            source = None
            active_rows = None
            gc.collect()

        # Same process, same actual controls and RNG. This is correctness, not a timing repeat.
        for episode in [466,467]:
            ref = references[episode]
            save(status='running_same_policy_replay', episode=episode, arm='private_P4', phase='prefill')
            pool,prefix,prefill_seconds = prefill(episode)
            rows,captured,contexts = [],[],[]
            active_rows = rows
            graph0 = graphs()
            save(phase='replay_actual_ROB_controls')
            for orig in ref['rows']:
                torch.compiler.cudagraph_mark_step_begin()
                inp = dict(orig['input'], admitted_ns=time.perf_counter_ns())
                row,cap,cc = step(pool,'private_P4',orig['index'],inp)
                rows.append(row)
                captured.append(cap)
                contexts.append(cc)
                if len(rows)%64 == 0:
                    save(action=row['index'])
            finish_hashes(rows,captured,contexts)
            result = dict(episode=episode, reference_live_ordinal=ref['ordinal'], rows=rows,
                          prefix=prefix, final_KV=canonical(engine.kv_cache), owners=pool.owners,
                          publication_events=pool.events, tasks_drained=pool.task is None,
                          final_frame_ts=int(engine.frame_ts.item()), frozen_flag=engine.kv_cache._is_frozen,
                          new_replay_graphs=graphs()-graph0, timing_trial=False)
            keys = ['index','rgb_sha256','rng_before','rng_after','frame_idx','frame_timestamp']
            checks = dict(native_prefix=prefix==ref['prefix'],
                          all_RGB_RNG_timestamps=len(rows)==len(ref['rows']) and
                          all(all(a[k]==b[k] for k in keys) for a,b in zip(rows,ref['rows'])),
                          final_KV=result['final_KV']==ref['final_KV'], owners=result['owners']==ref['owners'],
                          publication_events=result['publication_events']==ref['publication_events'],
                          final_frame_ts=result['final_frame_ts']==ref['final_frame_ts'],
                          frozen_flag=result['frozen_flag']==ref['frozen_flag'], tasks_drained=result['tasks_drained'],
                          no_new_graphs=result['new_replay_graphs']==0)
            result['checks'] = checks
            write(B/f'replay{episode}.json',result)
            assert all(checks.values()), ('Same-policy replay failed',episode,checks)
            state['replays'].append(dict(episode=episode, blocks=len(rows), checks=checks))
            save()
            del rows,captured,contexts,row,cap,cc,result,pool
            active_rows = None
            gc.collect()
        assert len(state['runs']) == 16 and len(state['replays']) == 2
        save(status='completed_confirmation08', warm_prefill_equal=True, same_policy_replays_exact=True,
             performance_qualification=True)
    except BaseException:
        state.update(status='failed', error=traceback.format_exc(), performance_qualification=False)
        if active_rows is not None:
            write(B/'failed_partial_rows.json',active_rows)
        if source is not None:
            try:
                write(B/'failed_partial_inputs.json',source.finish(abort=True))
            except BaseException:
                state['input_cleanup_error'] = traceback.format_exc()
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
