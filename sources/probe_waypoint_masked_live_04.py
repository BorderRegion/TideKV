"""Old/new masked-slot pool benchmark using the unchanged live03 workload."""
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
from waypoint_timed_inputs_02 import TimedControls
from waypoint_versioned_pool_03 import VersionedPool
from waypoint_masked_pool_04 import MaskedVersionedPool
from probe_waypoint_official_g0_01 import sha_tensor

R = Path('/home/ws/work/kv_video_exp')
A = R/'resources/waypoint_local_realtime_01'
B = R/'runs/waypoint_masked_live_04'
ARMS = ['native_P4', 'private_P4', 'oldROB_P4', 'maskedROB_P4']


def shared_maintain(engine, pool, arm, clean, ctx, i):
    if arm == 'native_P1' or (arm == 'native_P4' and i % 4 == 0):
        engine._cache_pass(clean, ctx, engine.kv_cache)
        pool.note_native(i)
        return dict(kind='native_clean', parts=4, committed=i)
    if arm == 'native_P4':
        pool.publish_provisional(i)
        return dict(kind='provisional', parts=0, committed=None)
    created = i % 4 == 0
    parts = 0
    committed = None
    if created:
        lease = pool.begin(clean, ctx, i, not_before=i if arm == 'split_P4' else i+3)
        if arm != 'ROB_P4':
            for _ in range(4):
                pool.advance(lease); parts += 1
    pool.publish_provisional(i)
    if pool.task is not None:
        lease = pool.task.lease
        if arm == 'ROB_P4':
            pool.advance(lease); parts += 1
        if arm == 'split_P4' or i == pool.task.frame + 3:
            committed = pool.task.frame
            pool.commit(lease, i)
    return dict(kind='versioned', parts=parts, created=created, committed=committed)


def maintain(engine, pool, arm, clean, ctx, i):
    policy = 'ROB_P4' if arm in ['oldROB_P4', 'maskedROB_P4'] else arm
    return shared_maintain(engine, pool, policy, clean, ctx, i)


def new_pool(engine, arm):
    return MaskedVersionedPool(engine) if arm == 'maskedROB_P4' else VersionedPool(engine)


def main():
    audit = json.loads((R/'runs/waypoint_masked_pool_04/status.json').read_text())
    assert audit['status'] == 'completed_exact_masked_pool_audit' and audit['old_new184_RGB_RNG_finalKV_exact']
    B.mkdir(exist_ok=False); (B/'sources').mkdir()
    for name in ['probe_waypoint_masked_live_04.py', 'Waypoint_Masked_Pool_04_protocol.json',
                 'waypoint_masked_pool_04.py', 'waypoint_versioned_pool_03.py', 'waypoint_timed_inputs_02.py']:
        shutil.copyfile(R/'research'/name, B/'sources'/name)
    state = dict(status='loading', pid=os.getpid(), runs=[],
                 created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    def save():
        state['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        p = B/'status.tmp'; p.write_text(json.dumps(state, indent=2)+'\n'); p.replace(B/'status.json')
    save()
    log = (B/'gpu.csv').open('x')
    sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem',
                                '--format=csv', '-l', '1'], stdout=log, stderr=subprocess.DEVNULL, env=dict(os.environ, TZ='UTC'))
    state['sampler_pid'] = sampler.pid
    source = None
    try:
        torch.manual_seed(464); torch.cuda.manual_seed_all(464)
        engine = WorldEngine(str(A/'dit'), quant=None, device='cuda', dtype=torch.bfloat16,
                             model_config_overrides={'ae_uri': str(A/'codec/taehv1_5.pth'), 'auto_aspect_ratio': False})
        im = Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024, 512), Image.Resampling.BILINEAR)
        seed = torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4, 1, 1, 1)
        for arm in ARMS:
            pool = new_pool(engine, arm)
            state.update(status='prewarming_all_arms', arm=arm); save()
            pool.reset(); torch.compiler.cudagraph_mark_step_begin(); engine.append_frame(seed); pool.note_native(0)
            for i in range(1, 12):
                torch.compiler.cudagraph_mark_step_begin()
                x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
                ctx = engine.prep_inputs(x, CtrlInput(button={87} if i % 2 else set(), mouse=(1.0 if i % 2 else -1.0, 0.0)))
                clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
                rgb = engine.vae.decode(clean.squeeze(1)).cpu()
                maintain(engine, pool, arm, clean, ctx, i)
            assert pool.task is None
            torch.cuda.synchronize()
        # Do not retain a previous run's carry or output through a memory peak reset.
        del x, ctx, clean, rgb
        prefixes = []
        order = [(1, a) for a in ARMS] + [(2, a) for a in reversed(ARMS)]
        for ordinal, (round_id, arm) in enumerate(order):
            pool = new_pool(engine, arm)
            pool.reset(); pool.events.clear()
            pool.max_owned_bytes = pool.max_scratch_bytes = pool.max_old_slots = 0
            torch.manual_seed(464); torch.cuda.manual_seed_all(464)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            state.update(status='running_ROB_live', ordinal=ordinal, round=round_id, arm=arm, phase='prefill', action=0); save()
            torch.compiler.cudagraph_mark_step_begin(); engine.append_frame(seed); pool.note_native(0)
            prefix = []
            for i in range(1, 137):
                torch.compiler.cudagraph_mark_step_begin()
                x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
                ctx = engine.prep_inputs(x, CtrlInput(mouse=(0.0, 0.0)))
                clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
                rgb = engine.vae.decode(clean.squeeze(1)).cpu()
                engine._cache_pass(clean, ctx, engine.kv_cache); pool.note_native(i)
                prefix.append(sha_tensor(rgb))
                if i % 32 == 0:
                    state['action'] = i; save()
            torch.cuda.synchronize()
            if prefixes:
                assert prefix == prefixes[0], ('native prefix mismatch', ordinal)
            prefixes.append(prefix)
            graph0 = int(torch._dynamo.utils.counters['stats']['unique_graphs'])
            rows, captured, contexts = [], [], []
            state.update(phase='independent120Hz_inputs'); save()
            source = TimedControls(120)
            anchor = dict(perf_ns=time.perf_counter_ns(), unix_ns=time.time_ns())
            while time.perf_counter_ns() < source.origin_ns + 9 * 10**9 or pool.task is not None:
                i = 137 + len(rows)
                torch.compiler.cudagraph_mark_step_begin()
                inp = source.admit()
                rng0 = torch.cuda.get_rng_state()
                x = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
                ctx = engine.prep_inputs(x, CtrlInput(button=set(inp['buttons']), mouse=(float(inp['mouse_dx']), 0.0)))
                contexts.append({k: ctx[k].clone() for k in ['button', 'mouse', 'frame_idx']})
                clean = engine._denoise_pass(x, ctx, engine.kv_cache).clone()
                rgb = engine.vae.decode(clean.squeeze(1)).cpu()
                th = time.perf_counter_ns()
                maintenance = maintain(engine, pool, arm, clean, ctx, i)
                torch.cuda.synchronize(); te = time.perf_counter_ns()
                rows.append(dict(index=i, input=inp, host_ns=th, end_ns=te, frames=4, maintenance=maintenance,
                                 generation_host_ms=(th-inp['admitted_ns'])/1e6, maintenance_ms=(te-th)/1e6,
                                 active_cycle_ms=(te-inp['admitted_ns'])/1e6))
                captured.append((rgb, rng0, torch.cuda.get_rng_state()))
            events = source.finish()
            assert [j for r in rows for j in r['input']['consumed_ids']] == list(range(len(events)))
            assert sum(e['mouse_dx'] for e in events) == sum(r['input']['mouse_dx'] for r in rows)
            assert sum(abs(e['mouse_dx']) for e in events) == 360.0
            assert all(e['arrived_ns'] <= r['input']['admitted_ns'] for r in rows for j in r['input']['consumed_ids'] for e in [events[j]])
            for r, cc, cap in zip(rows, contexts, captured):
                assert cc['button'].cpu().flatten().nonzero().flatten().tolist() == r['input']['buttons']
                assert cc['mouse'].cpu().flatten().tolist() == [r['input']['mouse_dx'], 0.0]
                assert cc['frame_idx'].item() == r['index']
                r.update(rgb_sha256=sha_tensor(cap[0]), rng_before=sha_tensor(cap[1]), rng_after=sha_tensor(cap[2]))
            run = dict(ordinal=ordinal, round=round_id, arm=arm, input_hz=120, origin_ns=source.origin_ns,
                       clock_anchor=anchor, rows=rows, events=events, prefix_hashes=prefix,
                       new_live_graphs=int(torch._dynamo.utils.counters['stats']['unique_graphs'])-graph0,
                       peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                       peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                       max_owned_MiB=pool.max_owned_bytes/2**20, max_scratch_MiB=pool.max_scratch_bytes/2**20,
                       max_saved_old_slots=pool.max_old_slots, tasks_drained=True,
                       elided_slot_copies=getattr(pool,'elided_slot_copies',0),
                       elided_slot_bytes=getattr(pool,'elided_slot_bytes',0),
                       all_past_inputs_and_mouse_conservation_verified=True)
            assert run['new_live_graphs'] == 0, ('compile contamination', ordinal, run['new_live_graphs'])
            (B/f'run{ordinal}.json').write_text(json.dumps(run, indent=2)+'\n')
            state['runs'].append({k:v for k,v in run.items() if k not in ['rows', 'events', 'prefix_hashes']}); save()
            del rows, events, captured, contexts, cc, cap, run, rgb, x, ctx, clean, source
            source = None
            gc.collect()
        state.update(status='completed_masked_pool_live_4arms', warm_prefill_equal=True)
    except BaseException:
        state.update(status='failed', error=traceback.format_exc()); raise
    finally:
        if source is not None:
            source.finish()
        sampler.terminate(); sampler.wait(timeout=10); log.close(); state['sampler_pid'] = None; save()


if __name__ == '__main__':
    with torch.inference_mode():
        main()
