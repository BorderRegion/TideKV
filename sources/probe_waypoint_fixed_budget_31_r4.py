"""Continuous fixed-budget diagnostic. No measured deployment-speed claim."""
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
from waypoint_versioned_pool_03 import slot_for, slot_view, owned_copy
from waypoint_half_cache_31_r1 import ordinary_half
from waypoint_fixed_budget_31 import ARMS, maintain31
from probe_waypoint_consumer_deferral_19 import snapshot, restore, tree_signature, tensor_sha, digest, cpu
from probe_waypoint_progressive_20 import physical
from probe_waypoint_value_choice_29_r1 import live_owned
from probe_waypoint_confirmation_08 import sha, utc, write, graphs

R = Path('/home/ws/work/kv_video_exp')
D = R/'research'
A = R/'resources/waypoint_local_realtime_01'
OLD = R/'runs/waypoint_consumer_deferral_19'
B = R/'runs/waypoint_fixed_budget_31_r4'


def artifact(p):
    return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))


def main(protocol_sha):
    assert torch.is_inference_mode_enabled()
    pp = D/'Waypoint_Fixed_Budget_31_r4_protocol.json'
    assert sha(pp) == protocol_sha
    protocol = json.loads(pp.read_text())
    B.mkdir(exist_ok=False)
    (B/'sources').mkdir()
    state = dict(status='preflight',pid=os.getpid(),created_utc=utc(),runs=[],
                 timing_trial=False,human_quality_pending=True,total_generated_blocks=0)
    def save(**kw):
        state.update(kw,updated_utc=utc())
        write(B/'status.json',state)
    save()
    sampler = log = None
    try:
        files = {}
        for item in json.loads((OLD/'source_manifest.json').read_text())['files']:
            p = Path(item['path'])
            assert sha(p) == item['sha256'], p
            files[str(p)] = item
        for n,h in protocol['sources'].items():
            p = D/n
            assert sha(p) == h, n
            shutil.copy2(p,B/'sources'/n)
            files[str(p)] = artifact(p)
        shutil.copy2(pp,B/'sources'/pp.name)
        for item in protocol['parent_states']:
            p = Path(item['path'])
            assert sha(p) == item['sha256'] and p.stat().st_size == item['bytes']
            files[str(p)] = item
        for path,h in protocol['metadata_sha256'].items():
            p = Path(path)
            assert sha(p) == h
            files[str(p)] = artifact(p)
        controls = {}
        for spec in protocol['controls']:
            p = R/f"runs/waypoint_confirmation_08/run{spec['ordinal']}.json"
            assert sha(p) == spec['sha256']
            raw = json.loads(p.read_text())
            controls[spec['episode']] = {x['index']:x['input'] for x in raw['rows']}
            files[str(p)] = artifact(p)
        check = json.loads(subprocess.check_output([os.sys.executable,str(D/'check_waypoint_fixed_budget_31.py')],text=True))
        assert check['status'] == 'passed_fixed_budget31_schedule'
        write(B/'CPU_check.json',check)
        write(B/'source_manifest.json',dict(files=list(files.values()),protocol_sha256=protocol_sha))
        log = (B/'gpu.csv').open('x')
        sampler = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw',
                                    '--format=csv','-l','1'],stdout=log,stderr=subprocess.DEVNULL,env=dict(os.environ,TZ='UTC'))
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
        shape_examples={}
        for ep in [466,467]:
            for index in range(161,380):
                value=controls[ep][index]
                shape_examples.setdefault(len(value['buttons']),value['buttons'])
        dummy=torch.zeros(engine.frm_shape,device=engine.device,dtype=engine.dtype)
        for count,buttons in sorted(shape_examples.items()):
            torch.compiler.cudagraph_mark_step_begin()
            engine.prep_inputs(dummy,CtrlInput(button=set(buttons),mouse=(0.,0.)))
        write(B/'input_shape_warmup.json',dict(cardinalities=sorted(shape_examples),
            source='Frozen input schema only; not policy-visible future controls',
            full_state_restored_before_generation=True))
        del dummy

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
            state['total_generated_blocks'] += 1
            row = dict(index=index,input=inp,rgb_sha256=tensor_sha(rgb),latent_sha256=tensor_sha(clean),
                       noise_sha256=tensor_sha(x),rng_before=rng,rng_after=tensor_sha(torch.cuda.get_rng_state()))
            return clean,ctx,rgb,row

        def normal_start(pool, saved, meta):
            restore(engine,pool,saved['state'])
            assert tree_signature(snapshot(engine,pool)) == meta['base_state_signature']
            # Stage19 deliberately removed the already-computed parent160 clean
            # values. Restore them before treating this as an ordinary history.
            for j,layer in enumerate(pool.cache.layers):
                assert 160 % layer.pinned_dilation == 0
                value = saved['correction'][j].to(engine.device)
                slot_view(layer,slot_for(layer,160)).copy_(value)
                layer.kv[:,:,:,layer.L:].copy_(value)
            pool.events.clear()
            pool.max_owned_bytes = pool.max_scratch_bytes = pool.max_old_slots = 0
            pool.elided_slot_copies = pool.elided_slot_bytes = 0
            return digest(tree_signature(snapshot(engine,pool)))

        import world_engine.patch_model as patched
        from world_engine.world_engine import COMPILE_OPTIONS
        original_flex = patched.flex_attention
        sparse_flex = torch.compile(original_flex,fullgraph=True,dynamic=False,options=COMPILE_OPTIONS)
        raw_forward = WorldEngine._cache_pass.__wrapped__
        def eager_prefix_values(clean, ctx, count):
            original_blocks=engine.model.transformer.blocks
            try:
                if count<24:engine.model.transformer.blocks=torch.nn.ModuleList(list(original_blocks)[:count])
                patched.flex_attention=sparse_flex
                raw_forward(engine,clean,ctx,engine.kv_cache)
                return [cpu(l.kv[:,:,:,l.L:]) for l in pool.cache.layers[:12]]
            finally:
                engine.model.transformer.blocks=original_blocks
                patched.flex_attention=original_flex

        noise_references = {}
        prefix_references = {}
        immediate_repeat_ref = None
        full_repeat_ref = None
        for episode in [466,467]:
            saved = torch.load(OLD/f'episode{episode}_parent_state.pt',map_location='cpu',weights_only=False)
            meta = json.loads((OLD/f'episode{episode}_parent.json').read_text())
            common_signature = None
            if episode == 466:
                save(status='qualifying_fused_half31',frame=160)
                pool = ProgressiveVersionedPool(engine)
                normal_start(pool,saved,meta)
                qual = []
                for i in range(161,169):
                    clean,ctx,rgb,row = generate(i,controls[episode][i])
                    if i in [164,168]:
                        before = snapshot(engine,pool)
                        clean_copy, ctx_copy = owned_copy((clean,ctx))
                        rng = tensor_sha(torch.cuda.get_rng_state())
                        engine._cache_pass(clean_copy,ctx_copy,engine.kv_cache)
                        reference = [cpu(l.kv[:,:,:,l.L:]) for l in pool.cache.layers[:12]]
                        restore(engine,pool,before)
                        eager_full=eager_prefix_values(clean_copy,ctx_copy,24)
                        restore(engine,pool,before)
                        eager_half=eager_prefix_values(clean_copy,ctx_copy,12)
                        eager_exact=all(torch.equal(a,b) for a,b in zip(eager_full,eager_half))
                        eager_hashes=dict(full=[tensor_sha(v) for v in eager_full],prefix=[tensor_sha(v) for v in eager_half])
                        restore(engine,pool,before)
                        upper_tails = [cpu(l.kv[:,:,:,l.L:]) for l in pool.cache.layers[12:]]
                        ordinary_half(engine,pool,clean_copy,ctx_copy,i)
                        differences = []
                        for j,reference_value in enumerate(reference):
                            actual = cpu(pool.cache.layers[j].kv[:,:,:,pool.cache.layers[j].L:])
                            delta = actual.float()-reference_value.float()
                            relative = float(delta.norm()/reference_value.float().norm().clamp_min(1e-12))
                            differences.append(dict(layer=j,exact=torch.equal(actual,reference_value),
                                relative_L2=relative,max_abs=float(delta.abs().max())))
                        entry = dict(parent=i,layers=differences,eager_outer_prefix_exact=eager_exact,eager_outer_hashes=eager_hashes,old_1percent_guard_passed=max(x['relative_L2'] for x in differences)<=0.01,
                            all_finite=all(torch.isfinite(l.kv[:,:,:,l.L:]).all().item() for l in pool.cache.layers),
                            no_pending_task=pool.task is None,
                            RNG_unchanged=tensor_sha(torch.cuda.get_rng_state())==rng,
                            upper_provisional_published=all(torch.equal(cpu(slot_view(l,slot_for(l,i))),v)
                                for l,v in zip(pool.cache.layers[12:],upper_tails) if i%l.pinned_dilation==0))
                        qual.append(entry)
                        write(B/'half_qualification.json',dict(checks=qual,threshold=protocol['half_qualification']))
                        assert entry['all_finite'] and entry['no_pending_task'] and entry['RNG_unchanged'] and entry['upper_provisional_published']
                        assert entry['eager_outer_prefix_exact'], 'Official prefix operation semantics differ'
                        del before,clean_copy,ctx_copy,reference,upper_tails,eager_full,eager_half
                    else:
                        pool.publish_provisional(i)
                    del clean,ctx,rgb
                del pool
                gc.collect()

            jobs = ([dict(arm=arm,warm=True,end=179) for arm in ARMS] if episode==466 else [])
            jobs += [dict(arm=arm,end=379) for arm in protocol['order'][str(episode)]]
            if episode == 466:
                jobs.append(dict(arm='half_immediate_P4',repeat=True,end=195))
                jobs.append(dict(arm='full_P4',repeat=True,end=379))
            for job in jobs:
                arm,warm,repeat,end = job['arm'],job.get('warm',False),job.get('repeat',False),job['end']
                name = f'{episode}_{arm}' + ('_warm' if warm else '_repeat' if repeat else '')
                save(status='warming31' if warm else 'running_fixed_budget31',case=name,frame=160)
                pool = ProgressiveVersionedPool(engine)
                sig = normal_start(pool,saved,meta)
                if common_signature is None: common_signature = sig
                assert sig == common_signature
                graph0 = graphs()
                torch.cuda.reset_peak_memory_stats()
                rows,frames,latents,memory = [],[],[],[]
                groups = 0
                cross_attempt_mismatches = None
                for i in range(161,end+1):
                    clean,ctx,rgb,row = generate(i,controls[episode][i])
                    result = maintain31(engine,pool,arm,clean,ctx,i,half_fn=ordinary_half)
                    row['clean_groups'] = result['clean_units']
                    groups += result['clean_units']
                    rows.append(row)
                    if not warm and not repeat:
                        frames.append(rgb)
                        latents.append(cpu(clean))
                    memory.append(dict(index=i,owned_bytes=live_owned(pool),parent=None if pool.task is None else pool.task.frame))
                    if arm == 'half_progressive_P4' and i%4 in [1,2,3]: assert pool.task is None
                    if arm in ['full_P8','half_immediate_P4']: assert pool.task is None
                    if i%16 == 0:save(frame=i)
                    del clean,ctx,rgb
                assert pool.task is None and pool.latest == end and int(engine.frame_ts.item()) == end+1
                if not warm:assert graphs()==graph0, ('new_graph_after_warmup',name)
                admitted = [{k:r[k] for k in ['index','input','noise_sha256','rng_before','rng_after']} for r in rows]
                common_prefix = [{k:v for k,v in r.items() if k!='clean_groups'} for r in rows[:4]]
                if not warm and not repeat:
                    assert groups == (216 if arm=='full_P4' else 108)
                    if episode==466 and arm=='full_P4':
                        previous=json.loads((R/'runs/waypoint_fixed_budget_31_r3/failed_partial_rows.json').read_text())
                        cross_attempt_mismatches={k:sum(a[k]!=b[k] for a,b in zip(previous,rows)) for k in rows[0]}
                        assert all(cross_attempt_mismatches[k]==0 for k in ['index','input','noise_sha256','rng_before','rng_after','clean_groups'])
                    if episode not in noise_references:
                        noise_references[episode] = admitted
                        prefix_references[episode] = common_prefix
                    assert admitted == noise_references[episode]
                    assert common_prefix == prefix_references[episode]
                if episode==466 and arm=='half_immediate_P4' and not warm:
                    if repeat: assert rows==immediate_repeat_ref, 'Fused baseline prefix repeat differs'
                    else: immediate_repeat_ref=copy.deepcopy(rows[:35])
                raw = None
                if not warm and not repeat:
                    p=B/(name+'.pt')
                    torch.save(dict(rgb=torch.cat(frames),latents=torch.stack(latents)),p)
                    raw=artifact(p)
                final=physical(engine,pool)
                if episode==466 and arm=='full_P4' and not warm:
                    comparable=dict(rows=rows,final=final,events=pool.events)
                    if repeat:assert comparable==full_repeat_ref, 'Within-process full-reference repeat differs'
                    else:full_repeat_ref=copy.deepcopy(comparable)
                record=dict(name=name,episode=episode,arm=arm,warm=warm,repeat=repeat,rows=rows,cross_attempt_mismatches=cross_attempt_mismatches,
                    normal_start_sha256=sig,total_clean_groups=groups,tasks_drained=True,
                    events=pool.events,memory=memory,sampled_private_owned_peak_bytes=pool.max_owned_bytes,
                    sampled_scratch_peak_bytes=pool.max_scratch_bytes,raw=raw,
                    final_state_signature=final,final_state_sha256=digest(final),new_graphs=graphs()-graph0,
                    diagnostic_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                    diagnostic_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                    quality=None,timing_scope='Instrumented diagnostic; no measured FPS or realtime claim')
                write(B/(name+'.json'),record)
                state['runs'].append(dict(name=name,arm=arm,episode=episode,warm=warm,repeat=repeat,
                    record=str(B/(name+'.json')),groups=groups,raw=raw))
                save(frame=end)
                del pool,rows,frames,latents,memory,record,final
                gc.collect()
            del saved
            gc.collect()
        assert state['total_generated_blocks']==2090 and len(state['runs'])==14
        save(status='completed_fixed_budget31',primary_branches=8,exact_repeat_prefix_blocks=35,exact_full_reference_repeat_blocks=219,
             all_input_noise_equal=True,all_tasks_drained=True,new_human_Q=0)
    except BaseException:
        original_error=traceback.format_exc()
        if 'rows' in locals() and rows:
            try:
                write(B/'failed_partial_rows.json',rows)
                if 'frames' in locals() and frames:
                    torch.save(dict(rgb=frames,latents=latents),B/'failed_partial_CPU_outputs.pt')
            except BaseException:
                state['partial_preservation_error']=traceback.format_exc()
        save(status='failed_fixed_budget31',error=original_error)
        raise
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--protocol-sha',required=True)
    a=p.parse_args()
    with torch.inference_mode():main(a.protocol_sha)
