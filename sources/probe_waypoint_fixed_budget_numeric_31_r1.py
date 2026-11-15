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
B = R/'runs/waypoint_fixed_budget_numeric_31_r1'


def artifact(p):
    return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))


def main(protocol_sha):
    assert torch.is_inference_mode_enabled()
    pp = D/'Waypoint_Fixed_Budget_Numeric_31_r1_protocol.json'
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

        saved = torch.load(OLD/'episode466_parent_state.pt',map_location='cpu',weights_only=False)
        meta = json.loads((OLD/'episode466_parent.json').read_text())
        pool = ProgressiveVersionedPool(engine)
        normal_start(pool,saved,meta)
        del saved
        for i in range(161,165):
            clean,ctx,rgb,row = generate(i,controls[466][i])
            if i<164:pool.publish_provisional(i)
        checkpoint = snapshot(engine,pool)
        inputs, clean_value = owned_copy((ctx,clean))
        reference_signature = tree_signature(checkpoint)
        original_blocks = engine.model.transformer.blocks
        raw_forward = WorldEngine._cache_pass.__wrapped__
        import world_engine.patch_model as patched
        from world_engine.world_engine import COMPILE_OPTIONS
        original_flex = patched.flex_attention
        sparse_flex = torch.compile(original_flex,fullgraph=True,dynamic=False,options=COMPILE_OPTIONS)
        outputs,records = {},[]
        def compare(a,b):
            out=[]
            for j,(av,bv) in enumerate(zip(a,b)):
                delta=av.float()-bv.float()
                out.append(dict(layer=j,exact=torch.equal(av,bv),relative_L2=float(delta.norm()/bv.float().norm().clamp_min(1e-12)),max_abs=float(delta.abs().max())))
            return out
        for name,compiled,count in protocol['numeric_order']:
            save(status='running_numeric31',variant=name,frame=164)
            restore(engine,pool,checkpoint)
            assert tree_signature(snapshot(engine,pool))==reference_signature
            rng=tensor_sha(torch.cuda.get_rng_state())
            try:
                engine.model.transformer.blocks=torch.nn.ModuleList(list(original_blocks)[:count]) if count<24 else original_blocks
                if compiled:engine._cache_pass(clean_value,inputs,engine.kv_cache)
                else:
                    # Eager FlexAttention otherwise falls back to a dense O(T*K)
                    # reference that does not fit. Keep the official sparse
                    # attention compiled, with all surrounding operations eager.
                    patched.flex_attention=sparse_flex
                    raw_forward(engine,clean_value,inputs,engine.kv_cache)
            finally:
                engine.model.transformer.blocks=original_blocks
                patched.flex_attention=original_flex
            values=[cpu(l.kv[:,:,:,l.L:]) for l in pool.cache.layers[:12]]
            assert all(torch.isfinite(v).all().item() for v in values)
            assert rng==tensor_sha(torch.cuda.get_rng_state())
            outputs[name]=values
            path=B/(name+'.pt');torch.save(values,path)
            records.append(dict(name=name,compiled=compiled,layers=count,raw=artifact(path),tail_hashes=[tensor_sha(v) for v in values],RNG_unchanged=True))
            write(B/'numeric_records.json',records)
        comparisons={a+'_vs_'+b:compare(outputs[a],outputs[b]) for a,b in [('compiled12','compiled24'),('eager12','eager24'),('compiled24','eager24'),('compiled12','eager12'),('compiled24_repeat','compiled24')]}
        result=dict(status='completed_numeric31',generated_blocks=4,records=records,comparisons=comparisons,
                    normal_input_state_sha256=digest(reference_signature),original24_layers_restored=len(engine.model.transformer.blocks)==24,
                    quality_claim=False,continuous_branches=0,timing_trial=False,
                    eager_scope='Official outer ops eager; unchanged FlexAttention explicitly compiled to retain sparse execution')
        write(B/'numeric_summary.json',result)
        save(status='completed_numeric31',total_generated_blocks=4,continuous_branches=0)
    except BaseException:
        save(status='failed_fixed_budget31',error=traceback.format_exc())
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
