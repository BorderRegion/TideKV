"""Bounded matched-state continue/cancel experiment; no online predictor."""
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
from waypoint_versioned_pool_03 import tensor_bytes
from waypoint_value_choice_29 import decide29, step29
from probe_waypoint_consumer_deferral_19 import snapshot, restore, tree_signature, tensor_sha, digest, cpu
from probe_waypoint_progressive_20 import physical, protected_operation_state
from probe_waypoint_confirmation_08 import sha, utc, write, graphs

R = Path('/home/ws/work/kv_video_exp')
D = R/'research'
A = R/'resources/waypoint_local_realtime_01'
OLD = R/'runs/waypoint_consumer_deferral_19'
B = R/'runs/waypoint_value_choice_29_r1'


def artifact(p):
    return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))


def live_owned(pool):
    if pool.task is None:
        return 0
    return sum(tensor_bytes(getattr(pool.task,k)) for k in
               ['clean','inputs','written','x','v','cond','ctx','rope','old','corrections'])


def main(protocol_sha):
    assert torch.is_inference_mode_enabled(), "Official runtime requires inference mode"
    protocol_path = D/'Waypoint_Value_Choice_29_r1_protocol.json'
    assert sha(protocol_path) == protocol_sha
    protocol = json.loads(protocol_path.read_text())
    B.mkdir(exist_ok=False)
    (B/'sources').mkdir()
    state = dict(status='preflight',pid=os.getpid(),created_utc=utc(),runs=[],
                 timing_trial=False,quality_feedback_received=False)
    def save(**kw):
        state.update(kw,updated_utc=utc())
        write(B/'status.json',state)
    save()
    sampler = log = None
    try:
        files = {}
        # Revalidate the previously pinned environment/model/source closure.
        for item in json.loads((OLD/'source_manifest.json').read_text())['files']:
            p = Path(item['path'])
            assert sha(p) == item['sha256'], p
            files[str(p)] = item
        for name, expected in protocol['sources'].items():
            p = D/name
            assert sha(p) == expected, name
            shutil.copy2(p,B/'sources'/name)
            files[str(p)] = artifact(p)
        shutil.copy2(protocol_path,B/'sources'/protocol_path.name)
        for item in protocol['parent_states']:
            p = Path(item['path'])
            assert sha(p) == item['sha256'] and p.stat().st_size == item['bytes']
            files[str(p)] = item
        for path, expected in protocol['metadata_sha256'].items():
            p = Path(path)
            assert sha(p) == expected, path
            files[str(p)] = artifact(p)
        controls = {}
        for spec in protocol['controls']:
            p = R/f"runs/waypoint_confirmation_08/run{spec['ordinal']}.json"
            assert sha(p) == spec['sha256']
            data = json.loads(p.read_text())
            assert data['episode'] == spec['episode']
            controls[spec['episode']] = {x['index']:x['input'] for x in data['rows']}
            files[str(p)] = artifact(p)
        check = subprocess.check_output([os.sys.executable,str(D/'check_waypoint_value_choice_29.py')],text=True)
        check = json.loads(check)
        assert check['status'] == 'passed_value_choice29_routing'
        write(B/'CPU_check.json',check)
        write(B/'source_manifest.json',dict(files=list(files.values()),protocol_sha256=protocol_sha))
        log = (B/'gpu.csv').open('x')
        sampler = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv','-l','1'],stdout=log,stderr=subprocess.DEVNULL,env=dict(os.environ,TZ='UTC'))
        save(status='loading',sampler_pid=sampler.pid)
        torch.manual_seed(464)
        torch.cuda.manual_seed_all(464)
        engine = WorldEngine(str(A/'dit'),quant=None,device='cuda',dtype=torch.bfloat16,
            model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),'auto_aspect_ratio':False})
        assert engine.model_cfg.inference_fps == 60 and engine.ts_mult == 1
        assert list(engine.model_cfg.scheduler_sigmas) == [1.,.9,.75,.3,0.]
        runtime = dict(torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),
            cached_noise_table_sha256=tensor_sha(engine.model.denoise_step_emb.table),
            cached_cond_sha256=[tensor_sha(x.cond_head.cache) for x in engine.model.transformer.blocks])
        prior = json.loads((OLD/'runtime.json').read_text())
        assert all(runtime[k] == prior[k] for k in runtime)
        write(B/'runtime.json',runtime)

        def generate(index, inp):
            torch.compiler.cudagraph_mark_step_begin()
            rng = tensor_sha(torch.cuda.get_rng_state())
            x = torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
            ctx = engine.prep_inputs(x,CtrlInput(button=set(inp['buttons']),mouse=(float(inp['mouse_dx']),0.)))
            clean = engine._denoise_pass(x,ctx,engine.kv_cache).clone()
            rgb = engine.vae.decode(clean.squeeze(1)).cpu()
            assert torch.isfinite(clean).all().item()
            assert tuple(rgb.shape) == (4,512,1024,3) and rgb.dtype == torch.uint8
            assert int(ctx['frame_idx'].item()) == int(ctx['frame_timestamp'].item()) == index
            assert ctx['button'].cpu().flatten().nonzero().flatten().tolist() == inp['buttons']
            assert ctx['mouse'].cpu().flatten().tolist() == [inp['mouse_dx'],0.]
            row = dict(index=index,input=inp,rgb_sha256=tensor_sha(rgb),latent_sha256=tensor_sha(clean),
                       noise_sha256=tensor_sha(x),rng_before=rng,rng_after=tensor_sha(torch.cuda.get_rng_state()))
            return clean,ctx,rgb,row

        common_cpu_rng = common_cuda_rng = None
        all_future = None
        decision_references = {}
        finish_references = {}
        total_generated = 0
        for episode in [466,467]:
            meta = json.loads((OLD/f'episode{episode}_parent.json').read_text())
            saved = torch.load(OLD/f'episode{episode}_parent_state.pt',map_location='cpu',weights_only=False)
            assert tree_signature(saved['state']) == meta['base_state_signature']
            jobs = ([dict(context='neutral',action='F',warm=True)] if episode == 466 else [])
            jobs += protocol['order'][str(episode)]
            for job in jobs:
                context,action,warm = job['context'],job['action'],job.get('warm',False)
                repeat = job.get('repeat',False)
                name = f'{episode}_{context}_{action}' + ('_warm' if warm else '_repeat' if repeat else '')
                save(status='warming' if warm else 'running_value_choice29',case=name,frame=160)
                pool = ProgressiveVersionedPool(engine)
                restore(engine,pool,saved['state'])
                assert tree_signature(snapshot(engine,pool)) == meta['base_state_signature']
                pool.events.clear()
                pool.max_owned_bytes = pool.max_scratch_bytes = pool.max_old_slots = 0
                pool.elided_slot_copies = pool.elided_slot_bytes = 0
                torch.cuda.reset_peak_memory_stats()
                before_graphs = graphs()
                rows, frames, latents, memory, corrections = [],[],[],[],{}
                groups = 0
                decision = cancellation = None
                def on_segment(p, part):
                    key = f'{p.task.frame}:{part}'
                    assert key not in corrections
                    corrections[key] = [tensor_sha(p.task.corrections[j]) for j in range(6*part,6*(part+1))]
                for index in range(161,196):
                    if index <= 164:
                        inp = controls[episode][index]
                    elif index == 165:
                        inp = dict(buttons=[],mouse_dx=0 if context == 'neutral' else 12)
                    else:
                        inp = controls[466][index]
                    clean,ctx,rgb,row = generate(index,inp)
                    m = step29(engine,pool,clean,ctx,index,on_segment)
                    groups += m['clean_units']
                    row['clean_groups'] = m['clean_units']
                    rows.append(row)
                    if not warm:
                        frames.append(rgb)
                        latents.append(cpu(clean))
                    memory.append(dict(index=index,live_owned_bytes=live_owned(pool),
                        active_parent=None if pool.task is None else pool.task.frame))
                    total_generated += 1
                    if index == 165:
                        if warm:
                            common_cpu_rng = torch.get_rng_state().clone()
                            common_cuda_rng = torch.cuda.get_rng_state().clone()
                            torch.save(dict(cpu=common_cpu_rng,cuda=common_cuda_rng),B/'common_future_rng.pt')
                        assert common_cpu_rng is not None and common_cuda_rng is not None
                        # Offline exogenous-noise control, not a policy observation.
                        native_rng = dict(cpu=tensor_sha(torch.get_rng_state()),cuda=tensor_sha(torch.cuda.get_rng_state()))
                        torch.set_rng_state(common_cpu_rng)
                        torch.cuda.set_rng_state(common_cuda_rng)
                        sig = protected_operation_state(engine,pool)
                        decision = dict(signature=sig,sha256=digest(sig),native_post165_rng=native_rng,
                            common_future_cpu_rng=tensor_sha(common_cpu_rng),common_future_cuda_rng=tensor_sha(common_cuda_rng),
                            known_input=inp,live_owned_bytes=live_owned(pool))
                        if not warm:
                            key = (episode,context)
                            prefix = dict(decision=decision,rows=rows.copy(),corrections=copy.deepcopy(corrections))
                            if key in decision_references:
                                assert prefix == decision_references[key], ('common_decision_differs',name)
                            else:
                                decision_references[key] = prefix
                        before = physical(engine,pool)
                        decide29(pool,action,index)
                        assert physical(engine,pool) == before, 'Decision modified committed canonical state'
                        cancellation = dict(action=action,physical_unchanged=True,
                            private_before=decision['live_owned_bytes'],private_after=live_owned(pool),
                            published_groups_preserved=2)
                    if index % 8 == 0:
                        save(frame=index)
                    del clean,ctx,rgb
                assert pool.task is None and pool.latest == 195 and int(engine.frame_ts.item()) == 196
                assert groups == (32 if action == 'F' else 30) and len(corrections) == groups
                assert [k for k in corrections if k.startswith('164:')] == ['164:'+str(i) for i in range(4 if action == 'F' else 2)]
                if not warm:
                    assert graphs() == before_graphs, ('new_graph_after_warmup',name)
                future = [{k:row[k] for k in ['index','input','noise_sha256','rng_before','rng_after']} for row in rows if row['index']>=166]
                if all_future is None:
                    all_future = future
                assert future == all_future, ('future_input_or_noise_differs',name)
                final = physical(engine,pool)
                comparable = dict(rows=rows,final=final,events=copy.deepcopy(pool.events),corrections=corrections)
                if not warm and action == 'F':
                    key = (episode,context)
                    if repeat:
                        assert comparable == finish_references[key], ('finish_repeat_differs',name)
                    else:
                        finish_references[key] = comparable
                raw = None
                if not warm and not repeat:
                    path = B/(name+'.pt')
                    torch.save(dict(rgb=torch.cat(frames),latents=torch.stack(latents)),path)
                    raw = artifact(path)
                record = dict(name=name,episode=episode,context=context,action=action,warm=warm,repeat=repeat,
                    rows=rows,decision=decision,cancellation=cancellation,corrections=corrections,
                    memory=memory,events=pool.events,total_clean_groups=groups,tasks_drained=True,
                    final_state_signature=final,final_state_sha256=digest(final),raw=raw,
                    sampled_private_owned_peak_bytes=pool.max_owned_bytes,sampled_scratch_peak_bytes=pool.max_scratch_bytes,
                    diagnostic_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                    diagnostic_reserved_peak_bytes=torch.cuda.max_memory_reserved(),new_graphs=graphs()-before_graphs,
                    quality=None,timing_scope='Instrumented diagnostic; no deployment FPS or deadline claim')
                write(B/(name+'.json'),record)
                state['runs'].append(dict(name=name,record=str(B/(name+'.json')),groups=groups,warm=warm,repeat=repeat,raw=raw))
                save(frame=195,total_generated_blocks=total_generated)
                del pool,frames,latents,rows,final,record
                gc.collect()
            del saved
            gc.collect()
        assert total_generated == 385 and len(state['runs']) == 11
        save(status='completed_value_choice29',paired_contexts=4,primary_branches=8,exact_finish_repeats=2,
             common_future_input_noise=True,total_generated_blocks=385,new_human_Q=0)
    except BaseException:
        save(status='failed_value_choice29',error=traceback.format_exc())
        raise
    finally:
        if sampler is not None:
            sampler.terminate()
            try:
                sampler.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sampler.kill();sampler.wait()
        if log is not None:
            log.close()
        state['sampler_closed'] = True
        write(B/'status.json',state)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol-sha',required=True)
    with torch.inference_mode():
        main(parser.parse_args().protocol_sha)
