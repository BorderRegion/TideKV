"""Complete P8 coverage: continuous correctness, output and lifetime diagnostic."""
import argparse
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
B = R/'runs/waypoint_complete_p8_32'


def artifact(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def output_rows(rows):
    return [{k:v for k,v in row.items() if k != 'clean_groups'} for row in rows]


def main(protocol_sha):
    assert torch.is_inference_mode_enabled()
    pp = D/'Waypoint_Complete_P8_32_protocol.json'
    assert sha(pp) == protocol_sha
    protocol = json.loads(pp.read_text())
    B.mkdir(exist_ok=False)
    (B/'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), runs=[],
                 timing_trial=False, human_quality_pending=True, total_generated_blocks=0)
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

        def generate(index, inp):
            torch.compiler.cudagraph_mark_step_begin()
            before = tensor_sha(torch.cuda.get_rng_state())
            noise = torch.randn(engine.frm_shape, device=engine.device, dtype=engine.dtype)
            ctx = engine.prep_inputs(noise, CtrlInput(button=set(inp['buttons']), mouse=(float(inp['mouse_dx']),0.)))
            clean = engine._denoise_pass(noise,ctx,engine.kv_cache).clone()
            rgb = engine.vae.decode(clean.squeeze(1)).cpu()
            assert torch.isfinite(clean).all().item()
            assert tuple(rgb.shape) == (4,512,1024,3) and rgb.dtype == torch.uint8
            assert int(ctx['frame_idx'].item()) == int(ctx['frame_timestamp'].item()) == index
            assert ctx['button'].cpu().flatten().nonzero().flatten().tolist() == inp['buttons']
            assert ctx['mouse'].cpu().flatten().tolist() == [inp['mouse_dx'],0.]
            state['total_generated_blocks'] += 1
            row = dict(index=index,input=inp,rgb_sha256=tensor_sha(rgb),latent_sha256=tensor_sha(clean),
                noise_sha256=tensor_sha(noise),rng_before=before,rng_after=tensor_sha(torch.cuda.get_rng_state()))
            return clean,ctx,rgb,row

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

        repeat_refs = {}
        for episode in [466,467]:
            saved = torch.load(OLD/f'episode{episode}_parent_state.pt',map_location='cpu',weights_only=False)
            meta = json.loads((OLD/f'episode{episode}_parent.json').read_text())
            common_start = common_inputs = common_prefix = same_visibility = None
            jobs = ([dict(arm=arm,warm=True,end=179) for arm in ARMS] if episode==466 else [])
            jobs += [dict(arm=arm,end=379) for arm in protocol['order'][str(episode)]]
            if episode==466:
                jobs += [dict(arm=arm,repeat=True,end=379) for arm in ['native_P8','progressive_P8']]
            for job in jobs:
                arm,warm,repeat,end = job['arm'],job.get('warm',False),job.get('repeat',False),job['end']
                name = f'{episode}_{arm}' + ('_warm' if warm else '_repeat' if repeat else '')
                save(status='warming32' if warm else 'running_completeP8_32',case=name,frame=160)
                pool = ProgressiveVersionedPool(engine)
                start_signature = normal_start(pool,saved,meta)
                if common_start is None:common_start = start_signature
                assert start_signature == common_start
                graph0 = graphs()
                torch.cuda.reset_peak_memory_stats()
                rows,frames,latents,memory = [],[],[],[]
                groups = 0
                keep_raw = not warm and not repeat and arm != 'private_progressive_P8'
                for index in range(161,end+1):
                    clean,ctx,rgb,row = generate(index,controls[episode][index])
                    result = maintain32(engine,pool,arm,clean,ctx,index)
                    row['clean_groups'] = result['clean_units']
                    groups += result['clean_units']
                    rows.append(row)
                    if keep_raw:
                        frames.append(rgb)
                        latents.append(cpu(clean))
                    memory.append(dict(index=index,owned_bytes=live_owned(pool),parent=None if pool.task is None else pool.task.frame))
                    if arm=='native_P8' or index%8 in [3,4,5,6,7]:assert pool.task is None
                    if index%16==0:save(frame=index)
                    del clean,ctx,rgb
                assert pool.task is None and pool.latest==end and int(engine.frame_ts.item())==end+1
                if not warm:assert graphs()==graph0, ('new_graph_after_warmup',name)
                final = physical(engine,pool)
                comparable = dict(rows=rows,final=final,events=pool.events)
                bridge = None
                if not warm:
                    assert groups==108 and len(rows)==219
                    if repeat:
                        assert comparable==repeat_refs[arm], ('within_process_repeat_differs',arm)
                    else:
                        admitted = [{k:r[k] for k in ['index','input','noise_sha256','rng_before','rng_after']} for r in rows]
                        prefix = output_rows(rows[:8])
                        if common_inputs is None:common_inputs,common_prefix = admitted,prefix
                        assert admitted==common_inputs and prefix==common_prefix
                        if arm != 'native_P8':
                            comparison = dict(rows=output_rows(rows),final=final,events=pool.events)
                            if same_visibility is None:same_visibility = copy.deepcopy(comparison)
                            else:assert comparison==same_visibility, 'Same-publication execution reference differs'
                        else:
                            old = json.loads((R/f'runs/waypoint_fixed_budget_31_r4/{episode}_full_P8.json').read_text())
                            assert old['normal_start_sha256']==start_signature
                            differences = {k:sum(a[k]!=b[k] for a,b in zip(old['rows'],rows)) for k in rows[0]}
                            assert all(differences[k]==0 for k in ['index','input','noise_sha256','rng_before','rng_after','clean_groups'])
                            bridge = dict(source=f'{episode}_full_P8',mismatched_rows=differences,
                                original31_output_exact=all(v==0 for v in differences.values()),
                                label_reuse_only_if_exact=True)
                        if episode==466 and arm in ['native_P8','progressive_P8']:
                            repeat_refs[arm] = copy.deepcopy(comparable)
                raw = None
                if keep_raw:
                    path = B/(name+'.pt')
                    torch.save(dict(rgb=torch.cat(frames),latents=torch.stack(latents)),path)
                    raw = artifact(path)
                record = dict(name=name,episode=episode,arm=arm,warm=warm,repeat=repeat,rows=rows,
                    normal_start_sha256=start_signature,total_clean_groups=groups,tasks_drained=True,
                    events=pool.events,memory=memory,sampled_private_owned_peak_bytes=pool.max_owned_bytes,
                    sampled_scratch_peak_bytes=pool.max_scratch_bytes,max_correction_payload_bytes=pool.max_correction_bytes,
                    raw=raw,final_state_signature=final,final_state_sha256=digest(final),new_graphs=graphs()-graph0,
                    diagnostic_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                    diagnostic_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                    old31_bridge=bridge,quality=None,timing_scope='Instrumented correctness/quality diagnostic; not FPS')
                write(B/(name+'.json'),record)
                state['runs'].append(dict(name=name,arm=arm,episode=episode,warm=warm,repeat=repeat,
                    record=str(B/(name+'.json')),groups=groups,raw=raw))
                save(frame=end)
                del pool,frames,latents,memory,record,final,comparable
                frames,latents = [],[]
                gc.collect()
            del saved
            gc.collect()
        assert state['total_generated_blocks']==1809 and len(state['runs'])==11
        save(status='completed_completeP8_32',primary_trajectories=6,raw_trajectories=4,
             exact_same_publication_blocks=438,exact_same_process_repeat_blocks=438,
             all_input_noise_equal=True,all_tasks_drained=True,new_human_Q=0)
    except BaseException:
        error = traceback.format_exc()
        try:
            if rows:write(B/'failed_partial_rows.json',rows)
            if frames:torch.save(dict(rgb=frames,latents=latents),B/'failed_partial_CPU_outputs.pt')
        except BaseException:
            state['partial_preservation_error'] = traceback.format_exc()
        save(status='failed_completeP8_32',error=error)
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
