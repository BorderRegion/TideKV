"""Paired-process grouped-maintenance attribution; never a timing trial."""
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
B = None


def artifact(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def output_rows(rows):
    return [{k:v for k,v in row.items() if k != 'clean_groups'} for row in rows]


import waypoint_versioned_pool_03 as pool_base
from torch._inductor.codecache import PyCodeCache

ORIGINAL_PREPARE = pool_base.prepare
ORIGINAL_SEGMENT = pool_base.segment
TRACE = None


def to_cpu_tree(value):
    if torch.is_tensor(value):return cpu(value)
    if isinstance(value,dict):return {k:to_cpu_tree(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [to_cpu_tree(v) for v in value]
    return value


def traced_prepare(model,clean,ctx):
    before=dict(clean=clean,ctx=ctx,spatial_y=model._y_pos_1f,spatial_x=model._x_pos_1f)
    entry=dict(kind='prepare',before=tree_signature(before))
    saved=to_cpu_tree(before)
    result=ORIGINAL_PREPARE(model,clean,ctx)
    entry['after']=tree_signature(result)
    TRACE['events'].append(entry)
    TRACE['raw'].append(dict(kind='prepare',before=saved,after=to_cpu_tree(result)))
    return result


def traced_segment(model,cache,start,x,v,pos,cond,ctx,rope):
    before=dict(start=start,x=x,v=v,pos={k:pos[k] for k in pos.keys()},cond=cond,ctx=ctx,rope=rope)
    entry=dict(kind='segment',start=start,before=tree_signature(before),
        cache_before={str(j):tree_signature(dict(cache.layers[j].named_buffers())) for j in range(start,start+6)},
        frozen_before=cache._is_frozen)
    saved=to_cpu_tree(before)
    result=ORIGINAL_SEGMENT(model,cache,start,x,v,pos,cond,ctx,rope)
    tails={str(j):cache.layers[j].kv[:,:,:,cache.layers[j].L:] for j in range(start,start+6)}
    entry.update(after=tree_signature(result),tails=tree_signature(tails),
        masks_after={str(j):tree_signature(dict(written=cache.layers[j].written,mask=cache.layers[j]._mask_written)) for j in range(start,start+6)})
    TRACE['events'].append(entry)
    TRACE['raw'].append(dict(kind='segment',start=start,before=saved,after=to_cpu_tree(result),tails=to_cpu_tree(tails)))
    return result


def compiled_catalog():
    directory=B/'compiled_sources';directory.mkdir(exist_ok=True)
    seen={}
    for module in PyCodeCache.modules:
        path=Path(module.__file__);h=sha(path)
        target=directory/(h+'.py')
        if not target.exists():shutil.copy2(path,target)
        text=path.read_text()
        seen[h]=dict(path=str(path),sha256=h,bytes=path.stat().st_size,frozen_copy=str(target),
                     references_pool_source='waypoint_versioned_pool_03' in text,
                     contains_prepare='prepare' in text,contains_segment='segment' in text)
    return list(seen.values())


def main(protocol_sha):
    assert torch.is_inference_mode_enabled()
    pp = D/'Waypoint_Group_Attribution_36_protocol.json'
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
    assert protocol['timed_indices'] == list(range(164,172))
    B.mkdir(exist_ok=False)
    (B/'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), runs=[],
                 timing_trial=False, human_quality_pending=False, total_generated_blocks=0)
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

        saved = torch.load(OLD/'episode466_parent_state.pt',map_location='cpu',weights_only=False)
        meta = json.loads((OLD/'episode466_parent.json').read_text())
        for arm in ARMS:
            save(status='warming_group36',case=arm)
            pool = ProgressiveVersionedPool(engine)
            normal_start(pool,saved,meta)
            for index in range(161,180):
                clean,ctx,rgb,noise = generate(controls[466][index])
                maintain32(engine,pool,arm,clean,ctx,index)
                state['total_generated_blocks'] += 1
                del clean,ctx,rgb,noise
            torch.cuda.synchronize()
            assert pool.task is None and pool.latest==179
            del pool
            gc.collect()
        del saved
        catalog=compiled_catalog()
        write(B/'compiled_catalog.json',catalog)
        write(B/'parameter_fingerprints.json',tree_signature(dict(engine.model.named_parameters())))
        write(B/'backend_flags.json',dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            float32_precision=torch.get_float32_matmul_precision(),cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            process_hash_seed=os.environ.get('PYTHONHASHSEED'),cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG')))
        episode=467
        saved=torch.load(OLD/'episode467_parent_state.pt',map_location='cpu',weights_only=False)
        meta=json.loads((OLD/'episode467_parent.json').read_text())
        pool=ProgressiveVersionedPool(engine)
        normal_signature=normal_start(pool,saved,meta)
        for index in range(161,164):
            clean,ctx,rgb,noise=generate(controls[episode][index])
            pool.publish_provisional(index)
            state['total_generated_blocks']+=1
            del clean,ctx,rgb,noise
        prefix=snapshot(engine,pool);prefix_signature=tree_signature(prefix)
        del pool,saved
        results=[]
        global TRACE
        for spec in protocol['windows']:
            arm,traced=spec['arm'],spec['traced']
            save(status='running_group36',ordinal=spec['ordinal'],case=arm,traced=traced)
            pool=ProgressiveVersionedPool(engine)
            restore(engine,pool,prefix)
            assert tree_signature(snapshot(engine,pool))==prefix_signature
            rows,captured=[],[]
            TRACE=dict(events=[],raw=[])
            pool_base.prepare=traced_prepare if traced else ORIGINAL_PREPARE
            pool_base.segment=traced_segment if traced else ORIGINAL_SEGMENT
            gc.collect();graph0=graphs()
            for index in protocol['timed_indices']:
                clean,ctx,rgb,noise=generate(controls[episode][index])
                maintenance=maintain32(engine,pool,arm,clean,ctx,index)
                captured.append((rgb,clean,noise))
                rows.append(dict(index=index,maintenance=maintenance))
            torch.cuda.synchronize()
            state['total_generated_blocks']+=len(rows)
            new_graphs=graphs()-graph0
            final=physical(engine,pool)
            for row,(rgb,clean,noise) in zip(rows,captured,strict=True):
                assert torch.isfinite(clean).all().item()
                row.update(rgb_sha256=tensor_sha(rgb),latent_sha256=tensor_sha(clean),noise_sha256=tensor_sha(noise))
            del clean,ctx,rgb,noise
            assert new_graphs==0 and pool.task is None and pool.latest==171
            assert sum(row['maintenance']['clean_units'] for row in rows)==4
            assert int(engine.frame_ts.item())==172
            trace_path=None
            if traced:
                assert [x['kind'] for x in TRACE['events']]==['prepare']+['segment']*4
                assert [x['start'] for x in TRACE['events'][1:]]==[0,6,12,18]
                if spec['ordinal']==2:
                    path=B/'group_tensors.pt';torch.save(TRACE['raw'],path);trace_path=artifact(path)
                    assert trace_path['bytes']<256*1024**2
            record=dict(**spec,episode=episode,rows=rows,trace=TRACE['events'],raw=trace_path,
                new_graphs=new_graphs,tasks_drained=True,final_state_signature=final,events=copy.deepcopy(pool.events),
                prefix_state_sha256=digest(prefix_signature),normal_start_sha256=normal_signature,
                protocol_sha256=protocol_sha,performance_trial=False)
            write(B/f"run{spec['ordinal']}.json",record)
            results.append(record)
            state['runs'].append(dict(ordinal=spec['ordinal'],record=str(B/f"run{spec['ordinal']}.json"),raw=trace_path))
            pool_base.prepare=ORIGINAL_PREPARE;pool_base.segment=ORIGINAL_SEGMENT
            del pool,captured,rows,record
            TRACE=None;gc.collect()
        comparable=lambda x:{k:x[k] for k in ['rows','final_state_signature','events']}
        assert comparable(results[1])==comparable(results[2]),'Group observer changes output/state'
        assert comparable(results[2])==comparable(results[3]),'Group observer repeat differs'
        assert results[2]['trace']==results[3]['trace'],'Group input/output trace repeat differs'
        assert state['total_generated_blocks']==92
        assert compiled_catalog()==catalog,'New compiled modules afterwarmup'
        save(status='completed_group36',observer_output_exact=True,group_trace_repeat_exact=True,
             new_graphs_after_warmup=0,all_tasks_drained=True)
    except BaseException:
        save(status='failed_group36',error=traceback.format_exc())
        raise
    finally:
        pool_base.prepare=ORIGINAL_PREPARE;pool_base.segment=ORIGINAL_SEGMENT
        if sampler is not None:
            sampler.terminate()
            try:sampler.wait(timeout=10)
            except subprocess.TimeoutExpired:sampler.kill();sampler.wait()
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol-sha',required=True)
    parser.add_argument('--replica',choices=['a','b'],required=True)
    args=parser.parse_args()
    B=R/('runs/waypoint_group_attribution_36_'+args.replica)
    with torch.inference_mode():main(args.protocol_sha)
