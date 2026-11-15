"""Paired complete-P8 clean timing; hash checks and raw writes outside timing."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback
import time

import torch
from world_engine import WorldEngine, CtrlInput
from waypoint_progressive_pool_20 import ProgressiveVersionedPool
from waypoint_versioned_pool_03 import slot_for, slot_view
from waypoint_complete_p8_32 import ARMS, maintain32
from probe_waypoint_consumer_deferral_19 import snapshot, restore, tree_signature, tensor_sha, digest, cpu
from probe_waypoint_progressive_20 import physical
from probe_waypoint_value_choice_29_r1 import live_owned
from probe_waypoint_confirmation_08 import sha, utc, write, graphs

R = Path('/home/ws/work/kv_video_exp')
D = R/'research'
A = R/'resources/waypoint_local_realtime_01'
OLD = R/'runs/waypoint_consumer_deferral_19'
B = R/'runs/waypoint_cost_p8_33'


def artifact(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def output_rows(rows):
    return [{k:v for k,v in row.items() if k != 'clean_groups'} for row in rows]


def main(protocol_sha):
    assert torch.is_inference_mode_enabled()
    pp = D/'Waypoint_Cost_P8_33_protocol.json'
    assert sha(pp) == protocol_sha
    protocol = json.loads(pp.read_text())
    assert protocol['quality_basis']['matched_acceptance_band'] == 'borderline'
    quality_path = Path(protocol['quality_basis']['summary_path'])
    assert sha(quality_path) == protocol['quality_basis']['summary_sha256']
    quality = json.loads(quality_path.read_text())
    assert quality['package_id'] == protocol['quality_basis']['package_id']
    assert quality['labels_all_received'] and quality['borderline_sides'] == 4
    assert quality['accepted_sides'] == quality['rejected_sides'] == quality['unknown_sides'] == 0
    assert sorted(p['arm'] for p in quality['policies'] if p['within_selected_borderline_band_both']) == ['native_P8','progressive_P8']
    assert protocol['timed_indices'] == list(range(164,228))
    B.mkdir(exist_ok=False)
    (B/'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), runs=[],
                 timing_trial=True, human_quality_pending=False, total_generated_blocks=0)
    def save(**updates):
        state.update(updates, updated_utc=utc())
        write(B/'status.json', state)
    save()
    sampler = log = None
    rows, frames, latents = [], [], []
    try:
        files = {}
        for item in json.loads((OLD/'source_manifest.json').read_text())['files']:
            path = Path(item['path'])
            assert sha(path) == item['sha256'], path
            files[str(path)] = item
        for name, expected in protocol['sources'].items():
            path = D/name
            assert sha(path) == expected, name
            shutil.copy2(path, B/'sources'/name)
            files[str(path)] = artifact(path)
        shutil.copy2(pp, B/'sources'/pp.name)
        for item in protocol['parent_states']:
            path = Path(item['path'])
            assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
            files[str(path)] = item
        for name, expected in protocol['metadata_sha256'].items():
            path = Path(name)
            assert sha(path) == expected, name
            files[str(path)] = artifact(path)
        controls = {}
        for spec in protocol['controls']:
            path = R/f"runs/waypoint_confirmation_08/run{spec['ordinal']}.json"
            assert sha(path) == spec['sha256']
            controls[spec['episode']] = {x['index']:x['input'] for x in json.loads(path.read_text())['rows']}
            files[str(path)] = artifact(path)
        check = json.loads(subprocess.check_output(
            [os.sys.executable, str(D/'check_waypoint_complete_p8_32.py')], text=True))
        assert check['status'] == 'passed_complete_P8_schedule32'
        write(B/'CPU_check.json', check)
        write(B/'source_manifest.json', dict(files=list(files.values()), protocol_sha256=protocol_sha))
        log = (B/'gpu.csv').open('x')
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw',
            '--format=csv', '-l', '1'], stdout=log, stderr=subprocess.DEVNULL, env=dict(os.environ, TZ='UTC'))
        save(status='loading', sampler_pid=sampler.pid)
        torch.manual_seed(464)
        torch.cuda.manual_seed_all(464)
        engine = WorldEngine(str(A/'dit'), quant=None, device='cuda', dtype=torch.bfloat16,
            model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'), 'auto_aspect_ratio':False})
        assert engine.model_cfg.inference_fps == 60 and engine.ts_mult == 1
        assert list(engine.model_cfg.scheduler_sigmas) == [1., .9, .75, .3, 0.]
        runtime = dict(torch_version=torch.__version__, gpu=torch.cuda.get_device_name(),
            cached_noise_table_sha256=tensor_sha(engine.model.denoise_step_emb.table),
            cached_cond_sha256=[tensor_sha(x.cond_head.cache) for x in engine.model.transformer.blocks])
        prior = json.loads((OLD/'runtime.json').read_text())
        assert all(runtime[k] == prior[k] for k in runtime)
        write(B/'runtime.json', runtime)
        shapes = {}
        for ep in [466,467]:
            for index in range(161,380):
                inp = controls[ep][index]
                shapes.setdefault(len(inp['buttons']), inp['buttons'])
        dummy = torch.zeros(engine.frm_shape, device=engine.device, dtype=engine.dtype)
        for count, buttons in sorted(shapes.items()):
            torch.compiler.cudagraph_mark_step_begin()
            engine.prep_inputs(dummy, CtrlInput(button=set(buttons), mouse=(0.,0.)))
        write(B/'input_shape_warmup.json', dict(cardinalities=sorted(shapes),
            source='Frozen schema only; no policy sees future inputs', full_state_restored_before_generation=True))
        del dummy

        def generate(inp):
            torch.compiler.cudagraph_mark_step_begin()
            noise = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
            ctx = engine.prep_inputs(noise, CtrlInput(button=set(inp['buttons']), mouse=(float(inp['mouse_dx']),0.)))
            clean = engine._denoise_pass(noise,ctx,engine.kv_cache).clone()
            rgb = engine.vae.decode(clean.squeeze(1)).cpu()
            return clean,ctx,rgb,noise

        def normal_start(pool,saved,meta):
            restore(engine,pool,saved['state'])
            assert tree_signature(snapshot(engine,pool)) == meta['base_state_signature']
            for j,layer in enumerate(pool.cache.layers):
                assert 160 % layer.pinned_dilation == 0
                value = saved['correction'][j].to(engine.device)
                slot_view(layer,slot_for(layer,160)).copy_(value)
                layer.kv[:,:,:,layer.L:].copy_(value)
            pool.events.clear()
            pool.max_owned_bytes = pool.max_scratch_bytes = pool.max_old_slots = 0
            pool.elided_slot_copies = pool.elided_slot_bytes = 0
            return digest(tree_signature(snapshot(engine,pool)))

        active = None
        for episode in [466,467]:
            saved = torch.load(OLD/f'episode{episode}_parent_state.pt',map_location='cpu',weights_only=False)
            meta = json.loads((OLD/f'episode{episode}_parent.json').read_text())
            if episode==466:
                for arm in ARMS:
                    save(status='warming_costP8_33',case=arm)
                    pool = ProgressiveVersionedPool(engine)
                    normal_start(pool,saved,meta)
                    for index in range(161,180):
                        clean,ctx,rgb,noise = generate(controls[episode][index])
                        maintain32(engine,pool,arm,clean,ctx,index)
                        state['total_generated_blocks'] += 1
                        del clean,ctx,rgb,noise
                    torch.cuda.synchronize()
                    assert pool.task is None and pool.latest==179
                    del pool
                    gc.collect()
            pool = ProgressiveVersionedPool(engine)
            normal_signature = normal_start(pool,saved,meta)
            for index in range(161,164):
                clean,ctx,rgb,noise = generate(controls[episode][index])
                pool.publish_provisional(index)
                state['total_generated_blocks'] += 1
                del clean,ctx,rgb,noise
            prefix = snapshot(engine,pool)
            prefix_signature = tree_signature(prefix)
            assert pool.latest==163 and int(engine.frame_ts.item())==164 and pool.task is None
            write(B/f'episode{episode}_prefix.json',dict(normal_start_sha256=normal_signature,
                prefix_sha256=digest(prefix_signature),prefix_signature=prefix_signature))
            del pool,saved
            refs,visibility_ref = {},None
            for spec in [w for w in protocol['windows'] if w['episode']==episode]:
                arm = spec['arm']
                save(status='running_costP8_33',case=arm,episode=episode,ordinal=spec['ordinal'])
                pool = ProgressiveVersionedPool(engine)
                restore(engine,pool,prefix)
                assert tree_signature(snapshot(engine,pool)) == prefix_signature
                captured,rows = [],[]
                active = captured
                gc.collect()
                graph0 = graphs()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                wall_start_utc = utc()
                start = time.perf_counter_ns()
                for index in protocol['timed_indices']:
                    clean,ctx,rgb,noise = generate(controls[episode][index])
                    host_ready = time.perf_counter_ns()
                    maintenance = maintain32(engine,pool,arm,clean,ctx,index)
                    captured.append((rgb,clean,noise))
                    rows.append(dict(index=index,host_ns=host_ready,maintenance=maintenance))
                # Charge final maintenance: no hidden unpaid work after the window.
                torch.cuda.synchronize()
                end = time.perf_counter_ns()
                wall_end_utc = utc()
                state['total_generated_blocks'] += len(rows)
                new_graphs = graphs()-graph0
                peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved())
                save(phase='post_window_verification')
                final = physical(engine,pool)
                for row,(rgb,clean,noise) in zip(rows,captured,strict=True):
                    assert tuple(rgb.shape)==(4,512,1024,3) and rgb.dtype==torch.uint8
                    assert torch.isfinite(clean).all().item() and torch.isfinite(noise).all().item()
                    inp = controls[episode][row['index']]
                    row.update(buttons=inp['buttons'],mouse_dx=inp['mouse_dx'],rgb_sha256=tensor_sha(rgb),
                        latent_sha256=tensor_sha(clean),noise_sha256=tensor_sha(noise))
                retained = sum(t.numel()*t.element_size() for cap in captured for t in cap[1:])
                old_path = R/f'runs/waypoint_complete_p8_32/{episode}_{arm}.json'
                old = json.loads(old_path.read_text());old_rows = {r['index']:r for r in old['rows']}
                assert old['normal_start_sha256'] == normal_signature
                bridge = {key:sum(row[key]!=old_rows[row['index']][key] for row in rows)
                          for key in ['rgb_sha256','latent_sha256','noise_sha256']}
                raw = None
                if spec['repeat']==0 and arm!='private_progressive_P8':
                    path = B/f"run{spec['ordinal']}.pt"
                    torch.save({name:[cap[j].detach().cpu() for cap in captured]
                                for j,name in enumerate(['rgb','latent','noise'])},path)
                    raw = artifact(path)
                record = dict(**spec,protocol_sha256=protocol_sha,rows=rows,
                    prefix_state_sha256=digest(prefix_signature),normal_start_sha256=normal_signature,
                    final_state_signature=final,events=copy.deepcopy(pool.events),new_graphs=new_graphs,
                    tasks_drained=pool.task is None,final_latest=pool.latest,final_frame_ts=int(engine.frame_ts.item()),
                    window_start_ns=start,window_end_ns=end,final_sync_inside_window=True,
                    wall_start_utc=wall_start_utc,wall_end_utc=wall_end_utc,
                    retained_diagnostic_GPU_bytes=retained,allocator_peaks=peaks,
                    sampled_task_owned_peak_bytes=pool.max_owned_bytes,
                    max_correction_payload_bytes=pool.max_correction_bytes,
                    total_clean_groups=sum(row['maintenance']['clean_units'] for row in rows),
                    bridge32=dict(mismatched_rows=bridge,blocks=64,
                        scope='Exact output bridge recorded separately from same-configuration reviewed quality evidence.'),
                    raw=raw,quality_evidence=protocol['quality_basis'],native60_claim=False)
                write(B/f"run{spec['ordinal']}.json",record)
                assert new_graphs==0 and record['tasks_drained']
                assert record['final_latest']==227 and record['final_frame_ts']==228
                assert record['total_clean_groups']==32
                assert len(rows)==64 and sum(row['maintenance']['started'] for row in rows)==8
                assert sum(row['maintenance']['completed'] for row in rows)==8
                assert all(start<row['host_ns']<end for row in rows)
                assert all(a['host_ns']<b['host_ns'] for a,b in zip(rows,rows[1:]))
                comparable = dict(rows=[{k:v for k,v in row.items() if k not in ['host_ns','maintenance']}
                                        for row in rows],final=final,events=pool.events)
                if arm in refs:assert comparable==refs[arm], ('same_arm_repeat_differs',episode,arm)
                else:refs[arm] = copy.deepcopy(comparable)
                if arm!='native_P8':
                    if visibility_ref is None:visibility_ref = copy.deepcopy(comparable)
                    else:assert comparable==visibility_ref, ('same_publication_reference_differs',episode)
                if len(refs)==3:
                    inputs=lambda r:[(x['index'],x['buttons'],x['mouse_dx'],x['noise_sha256']) for x in r['rows']]
                    assert all(inputs(r)==inputs(refs['native_P8']) for r in refs.values())
                state['runs'].append(dict(**spec,record=str(B/f"run{spec['ordinal']}.json"),raw=raw))
                save(phase='window_passed')
                del pool,captured,rows,record,final,comparable,clean,ctx,rgb,noise
                rows,active = [],None
                gc.collect()
            del prefix
            gc.collect()
        assert len(state['runs'])==12 and state['total_generated_blocks']==831
        save(status='completed_costP8_33',timed_windows=12,timed_blocks=768,
             all_same_arm_repeats_exact=True,all_same_publication_outputs_exact=True,
             all_tasks_drained=True,quality_scope='Review32 matched marginal acceptance; no automatic labels on new timed outputs')
    except BaseException:
        error = traceback.format_exc()
        try:
            if rows:write(B/'failed_partial_rows.json',rows)
            if 'active' in locals() and active:
                torch.save({name:[cap[j].detach().cpu() for cap in active]
                            for j,name in enumerate(['rgb','latent','noise'])},B/'failed_partial_outputs.pt')
        except BaseException:
            state['partial_preservation_error'] = traceback.format_exc()
        save(status='failed_costP8_33',error=error)
        raise
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol-sha',required=True)
    args = parser.parse_args()
    with torch.inference_mode():main(args.protocol_sha)

