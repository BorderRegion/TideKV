"""Same-engine collection-contract diagnostic; not a performance trial."""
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
B = R/'runs/waypoint_collection_35'


def artifact(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def output_rows(rows):
    return [{k:v for k,v in row.items() if k != 'clean_groups'} for row in rows]


def main(protocol_sha):
    assert torch.is_inference_mode_enabled()
    pp = D/'Waypoint_Collection_35_protocol.json'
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
    assert protocol['timed_indices'] == list(range(164,180))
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

        # Use the same existing warmup as33, followed by one restored episode467.
        saved = torch.load(OLD/'episode466_parent_state.pt',map_location='cpu',weights_only=False)
        meta = json.loads((OLD/'episode466_parent.json').read_text())
        for arm in ARMS:
            save(status='warming_collection35',case=arm)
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
        episode = 467
        saved = torch.load(OLD/'episode467_parent_state.pt',map_location='cpu',weights_only=False)
        meta = json.loads((OLD/'episode467_parent.json').read_text())
        pool = ProgressiveVersionedPool(engine)
        normal_signature = normal_start(pool,saved,meta)
        for index in range(161,164):
            clean,ctx,rgb,noise = generate(controls[episode][index])
            pool.publish_provisional(index)
            state['total_generated_blocks'] += 1
            del clean,ctx,rgb,noise
        prefix = snapshot(engine,pool)
        prefix_signature = tree_signature(prefix)
        del pool,saved
        results = []
        for spec in protocol['windows']:
            arm, mode = spec['arm'], spec['capture_mode']
            save(status='running_collection35',ordinal=spec['ordinal'],case=arm,capture_mode=mode)
            pool = ProgressiveVersionedPool(engine)
            restore(engine,pool,prefix)
            assert tree_signature(snapshot(engine,pool)) == prefix_signature
            rows,captured = [],[]
            gc.collect()
            graph0 = graphs()
            for index in protocol['timed_indices']:
                inp = controls[episode][index]
                before = tensor_sha(torch.cuda.get_rng_state()) if mode=='diagnostic32' else None
                clean,ctx,rgb,noise = generate(inp)
                row = dict(index=index)
                if mode=='diagnostic32':
                    assert torch.isfinite(clean).all().item()
                    assert tuple(rgb.shape)==(4,512,1024,3) and rgb.dtype==torch.uint8
                    assert int(ctx['frame_idx'].item()) == int(ctx['frame_timestamp'].item()) == index
                    assert ctx['button'].cpu().flatten().nonzero().flatten().tolist()==inp['buttons']
                    assert ctx['mouse'].cpu().flatten().tolist()==[inp['mouse_dx'],0.]
                    row.update(rgb_sha256=tensor_sha(rgb),latent_sha256=tensor_sha(clean),
                               noise_sha256=tensor_sha(noise))
                    # Match32's pre-maintenance RNG observations; never modify RNG.
                    assert before and tensor_sha(torch.cuda.get_rng_state())
                    del noise
                row['maintenance'] = maintain32(engine,pool,arm,clean,ctx,index)
                if mode=='diagnostic32':
                    captured.append((rgb,cpu(clean)))
                    live_owned(pool)
                    del clean,ctx,rgb
                else:
                    assert mode=='timing33'
                    captured.append((rgb,clean,noise))
                rows.append(row)
            torch.cuda.synchronize()
            state['total_generated_blocks'] += len(rows)
            if mode=='timing33':
                for row,(rgb,clean,noise) in zip(rows,captured,strict=True):
                    assert torch.isfinite(clean).all().item() and torch.isfinite(noise).all().item()
                    row.update(rgb_sha256=tensor_sha(rgb),latent_sha256=tensor_sha(clean),noise_sha256=tensor_sha(noise))
                del clean,ctx,rgb,noise
            new_graphs=graphs()-graph0
            final=physical(engine,pool)
            assert new_graphs==0 and pool.task is None and pool.latest==179
            assert sum(row['maintenance']['clean_units'] for row in rows)==8
            assert int(engine.frame_ts.item())==180
            bridges={}
            for stage,path in [('review32',R/f'runs/waypoint_complete_p8_32/467_{arm}.json'),
                               ('timing33',R/f"runs/waypoint_cost_p8_33/run{6 if arm=='progressive_P8' else 8}.json")]:
                old=json.loads(path.read_text());oldrows={r['index']:r for r in old['rows']}
                assert old['normal_start_sha256']==normal_signature
                bridges[stage]={key:[r['index'] for r in rows if r[key]!=oldrows[r['index']][key]]
                                for key in ['rgb_sha256','latent_sha256','noise_sha256']}
                assert not bridges[stage]['noise_sha256']
            record=dict(**spec,episode=episode,rows=rows,new_graphs=new_graphs,tasks_drained=True,
                prefix_state_sha256=digest(prefix_signature),normal_start_sha256=normal_signature,
                final_state_signature=final,events=copy.deepcopy(pool.events),bridges=bridges,
                protocol_sha256=protocol_sha,performance_trial=False)
            write(B/f"run{spec['ordinal']}.json",record)
            state['runs'].append(dict(ordinal=spec['ordinal'],record=str(B/f"run{spec['ordinal']}.json")))
            results.append(record)
            del pool,captured,rows,record
            gc.collect()
        def comparable(x):
            return dict(rows=x['rows'],final=x['final_state_signature'],events=x['events'])
        assert comparable(results[1])==comparable(results[5]), 'diagnostic repeat differs'
        assert comparable(results[2])==comparable(results[4]), 'timing repeat differs'
        comparisons=[]
        for a,b in [(0,3),(1,2)]:
            x,y=results[a],results[b]
            assert x['arm']==y['arm']
            comparisons.append(dict(arm=x['arm'],first_contract=x['capture_mode'],second_contract=y['capture_mode'],
                mismatched_indices={key:[r['index'] for r,s in zip(x['rows'],y['rows'],strict=True) if r[key]!=s[key]]
                    for key in ['rgb_sha256','latent_sha256','noise_sha256']},
                final_state_exact=x['final_state_signature']==y['final_state_signature'],events_exact=x['events']==y['events']))
        assert state['total_generated_blocks']==156
        write(B/'comparison.json',dict(status='completed_same_engine_collection35',comparisons=comparisons,
            same_contract_repeats_exact=True,new_graphs_after_warmup=0,performance_trial=False,
            bridges=[dict(ordinal=r['ordinal'],arm=r['arm'],capture_mode=r['capture_mode'],bridges=r['bridges']) for r in results]))
        save(status='completed_collection35',comparisons=comparisons,same_contract_repeats_exact=True)
    except BaseException:
        save(status='failed_collection35',error=traceback.format_exc())
        raise
    finally:
        if sampler is not None:
            sampler.terminate()
            try:sampler.wait(timeout=10)
            except subprocess.TimeoutExpired:sampler.kill();sampler.wait()
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol-sha',required=True)
    args=parser.parse_args()
    with torch.inference_mode():main(args.protocol_sha)
