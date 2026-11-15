"""One FP8 full-history parent: segmented math, version isolation and real costs."""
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
from omegaconf import OmegaConf
from PIL import Image
from world_engine import WorldEngine, CtrlInput
from world_engine.quantize import FP8W8A8Linear
from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_process_inputs_10 import ProcessControls
from waypoint_timed_inputs_08 import audit_admissions
from probe_waypoint_confirmation_08 import maintain as maintain4, canonical, sha, write, utc
from probe_waypoint_official_g0_01 import sha_tensor
from probe_waypoint_consumer_deferral_19 import snapshot, restore, tree_signature, digest
from tensordict import TensorDict
import waypoint_versioned_pool_03 as versioned
from waypoint_versioned_pool_03 import slot_for, slot_view
from waypoint_progressive_pool_20 import ProgressiveVersionedPool
from waypoint_complete_p8_32 import maintain32
from probe_waypoint_consumer_deferral_19 import cpu
from probe_waypoint_progressive_20 import physical, reject
from waypoint_euler_subset_23 import EulerSubset23
from waypoint_compact_history_41 import install_before_first_frame

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'
A=R/'resources/waypoint_local_realtime_01'
B=R/'runs/waypoint_segmented_fp8_47_r1'
PROTOCOL_SHA='0fa1c334584744ce96a3ffae28bb8f11819ad98c0b3b11087e696e9615f5964d'
CONFIG_SHA='5f335e4a0e12aa0c99691214ff509fac69449087ae12c5d2073272de96815feb'
SOURCES=[x['name'] for x in json.loads((D/'Waypoint_Segmented_FP8_47_r1_preparation.json').read_text())['files']]


def maintain(engine, pool, arm, clean, ctx, i):
    assert arm == 'native_P8'
    if i % 8 == 0:
        return maintain4(engine, pool, 'native_P4', clean, ctx, i)
    pool.publish_provisional(i)
    return dict(kind='provisional', parts=0, committed=None)


def history_audit(engine, frame):
    result=[]
    for i,l in enumerate(engine.kv_cache.layers):
        persistent=int(l.written[:l.L].sum().item())//l.tpf
        attended=int(l._mask_written.sum().item())//l.tpf
        global_layer=i in [3,7,11,15,19,23]
        expected=32 if global_layer else 16
        assert persistent == expected, (frame,i,persistent)
        assert attended == expected, (frame,i,attended)
        assert not l.written[l.num_buckets*l.tpf:l.L].any().item()
        result.append(dict(layer=i,persistent_blocks=persistent,attended_including_tail=attended))
    return dict(frame=frame,layers=result)


def conditioning(engine):
    return dict(noise_table=sha_tensor(engine.model.denoise_step_emb.table),
        heads=[sha_tensor(b.cond_head.cache) for b in engine.model.transformer.blocks])


def artifact(path):
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))


class ComponentMeter:
    def __init__(self):
        self.enabled=False
        self.records=[]
        self.current_frame=None
    def measure(self,label,fn):
        if not self.enabled:return fn()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();begin=time.perf_counter_ns()
        result=fn()
        end=time.perf_counter_ns();b.record()
        self.records.append((label,self.current_frame,begin,end,a,b))
        return result
    def wrap(self,label,fn,segment=False):
        def wrapped(*args,**kwargs):
            name=f'{label}_{args[2]//6}' if segment else label
            return self.measure(name,lambda:fn(*args,**kwargs))
        return wrapped
    def finalize(self):
        return [dict(label=n,frame=f,host_enqueue_ms=(e-s)/1e6,GPU_span_ms=a.elapsed_time(b))
                for n,f,s,e,a,b in self.records]


def tensor_difference(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and torch.isfinite(a).all() and torch.isfinite(b).all()
    delta=a.float()-b.float()
    return dict(elements=a.numel(),different=int(torch.count_nonzero(a!=b)),
        max_abs=float(delta.abs().max()),relative_L2=float(delta.norm()/a.float().norm().clamp_min(1e-30)))


def main():
    assert sha(D/'Waypoint_Segmented_FP8_47_r1_protocol.json')==PROTOCOL_SHA
    protocol=json.loads((D/'Waypoint_Segmented_FP8_47_r1_protocol.json').read_text())
    assert sha(D/'Waypoint_Segmented_FP8_47_CPU_audit.json') == protocol['CPU_contract_sha256']
    preparation=json.loads((D/'Waypoint_Segmented_FP8_47_r1_preparation.json').read_text())
    for item in preparation['files']:
        assert sha(D/item['name'])==item['sha256'],item['name']
    B.mkdir(exist_ok=False);(B/'sources').mkdir()
    state=dict(status='preflight',pid=os.getpid(),proc_start_ticks=Path('/proc/self/stat').read_text().split(') ',1)[1].split()[19],created_utc=utc(),runs=[],method='segmented_FP8_qualification')
    def save(**updates):
        state.update(updates,updated_utc=utc());write(B/'status.json',state)
    save();source=None;publisher=None;sampler=None;log=None;active_rows=None;active_frames=None
    try:
        assert json.loads((R/'reports/Waypoint_Process_Input_10/summary.json').read_text())['status']=='passed_process_input10_checks'
        files=[]
        official=D/'Waypoint_Official_Source_01'
        for e in json.loads((official/'manifest.json').read_text())['files']:
            path=official/e['path'];assert sha(path)==e['sha256']
            files.append(dict(path=str(path),bytes=path.stat().st_size,sha256=e['sha256']))
        for rel,expected in [('dit/config.yaml',CONFIG_SHA),
            ('dit/model.safetensors','b872ad07968bae082a120a29072e61a13565086f042384ad7fdb79a7b0c50994'),
            ('codec/taehv1_5.pth','806f78a06266ba58bb982d8680add1a249aefcc96237e8a0aa60298617744682'),
            ('crystal_desert_blade.jpg','32923a2bf576b7d87f06f84a98553194945134cf8d999e48e17e759a1f4f9e02')]:
            path=A/rel;assert sha(path)==expected
            files.append(dict(path=str(path),bytes=path.stat().st_size,sha256=expected))
        shutil.copyfile(A/'dit/config.yaml',B/'sources/original_config.yaml')
        shutil.copyfile(official/'manifest.json',B/'sources/official_manifest.json')
        for name in SOURCES:
            path=D/name;shutil.copyfile(path,B/'sources'/name)
            files.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
        write(B/'source_manifest.json',dict(files=files,protocol_sha256=PROTOCOL_SHA))
        check=subprocess.run([os.sys.executable,str(B/'sources/check_waypoint_segmented_fp8_47.py')],
                             check=True,capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
        write(B/'CPU_preflight.json',json.loads(check.stdout))
        log=(B/'gpu.csv').open('x')
        sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem',
                                  '--format=csv','-l','1'],stdout=log,stderr=subprocess.DEVNULL,env=dict(os.environ,TZ='UTC'))
        save(status='loading',sampler_pid=sampler.pid)
        torch.manual_seed(464);torch.cuda.manual_seed_all(464)
        engine=WorldEngine(str(A/'dit'),quant='fp8w8a8',device='cuda',dtype=torch.bfloat16,
                           model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),'auto_aspect_ratio':False,'inference_fps':60,'global_window':256})
        compact_changes=install_before_first_frame(engine)
        assert len(compact_changes)==6 and all(c['num_buckets']==32 for c in compact_changes)
        write(B/'compact_installation.json',compact_changes)
        resolved=OmegaConf.to_container(engine.model_cfg,resolve=True)
        original=OmegaConf.to_container(OmegaConf.load(A/'dit/config.yaml'),resolve=True)
        for key,value in original.items():
            if key not in ['inference_fps','ae_uri','auto_aspect_ratio','global_window']:assert resolved[key]==value,key
        assert resolved['inference_fps']==60 and resolved['base_fps']==15 and resolved['temporal_compression']==4
        assert list(resolved['scheduler_sigmas'])==[1.,.9,.75,.3,0.] and engine.ts_mult==1
        assert resolved['global_window']==256 and resolved['global_pinned_dilation']==8
        write(B/'resolved_config.json',resolved)
        modules=[]
        for name,module in engine.model.named_modules():
            if isinstance(module,FP8W8A8Linear):
                assert module.wT.dtype==torch.float8_e4m3fn and module.ws.numel()==1
                assert torch.isfinite(module.wT.float()).all().item() and torch.isfinite(module.ws).all().item()
                modules.append(dict(name=name,in_features=module.in_features,out_features=module.out_features,
                                    weight_dtype=str(module.wT.dtype),scale_dtype=str(module.ws.dtype)))
            elif isinstance(module,torch.nn.Linear) and module.weight.dtype==torch.bfloat16:
                eligible=all(x not in ('.'+name) for x in ['.ctrl_emb','.out_norm','.unpatchify']) and all(n%32==0 for n in module.weight.shape)
                assert not eligible,('Eligible layer was not quantized',name)
        assert modules,'No actualFP8 layers'
        kvs=[dict(layer=i,dtype=str(l.kv.dtype),shape=list(l.kv.shape),bytes=l.kv.numel()*l.kv.element_size()) for i,l in enumerate(engine.kv_cache.layers)]
        assert sum(v['bytes'] for v in kvs)==1008*2**20
        assert len(kvs)==24 and all(l.kv.dtype==torch.bfloat16 for l in engine.kv_cache.layers)
        write(B/'quantization_inventory.json',dict(argument='fp8w8a8',modules=modules,KV=kvs,KV_bytes=sum(v['bytes'] for v in kvs)))

        adapter=EulerSubset23(engine)
        cond_reference=conditioning(engine)
        runtime=dict(torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(),
            conditioning=cond_reference,configured_sigmas=list(resolved['scheduler_sigmas']),
            original_BF16_sigmas=adapter.original.float().tolist(),three_BF16_sigmas=adapter.three.float().tolist())
        write(B/'runtime.json',runtime)
        save(torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),ts_mult=1,model_fps=60,playback_fps=60)
        im=Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512),Image.Resampling.BILINEAR)
        seed=torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4,1,1,1)
        for mode in ('four','three'):
            adapter.select(mode)
            pool=MaskedVersionedPool(engine);pool.reset()
            torch.manual_seed(464);torch.cuda.manual_seed_all(464)
            save(status='prewarming',mode=mode)
            torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);pool.note_native(0)
            for i in range(1,12):
                torch.compiler.cudagraph_mark_step_begin()
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(button={87} if i%2 else set(),mouse=(1. if i%2 else -1.,0.)))
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone()
                rgb=engine.vae.decode(clean.squeeze(1)).cpu()
                maintain(engine,pool,'native_P8',clean,ctx,i)
                assert torch.isfinite(clean).all().item()
            torch.cuda.synchronize();del x,ctx,clean,rgb,pool
            assert conditioning(engine)==cond_reference
        # Reuse the immutable43 prefix; extend only to the first full-history wrap.
        oldroot=R/'runs/waypoint_compact_history_43'
        old=json.loads((oldroot/'run0.json').read_text())
        a=old['prefix_state'];assert sha(Path(a['path']))==a['sha256']
        saved_file=torch.load(a['path'],map_location='cpu',weights_only=True,mmap=True)
        pool=ProgressiveVersionedPool(engine)
        restore(engine,pool,saved_file['snapshot'])
        assert tree_signature(snapshot(engine,pool))==old['prefix_state_signature']
        del saved_file;gc.collect();adapter.select('three')
        state['total_generated_blocks']=22

        def generate(index, held=False):
            torch.compiler.cudagraph_mark_step_begin()
            rng0=torch.cuda.get_rng_state()
            noise=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
            ctx=engine.prep_inputs(noise,CtrlInput(button={87} if held else set(),mouse=(1. if held else 0.,0.)))
            clean=engine._denoise_pass(noise,ctx,engine.kv_cache).clone()
            rgb=engine.vae.decode(clean.squeeze(1)).cpu()
            state['total_generated_blocks']+=1
            return clean,ctx,rgb,noise,rng0

        bridge=[]
        for index in range(137,257):
            if index==256:
                before_parent=snapshot(engine,pool)
                before_signature=tree_signature(before_parent)
            clean,ctx,rgb,noise,rng0=generate(index)
            assert torch.isfinite(clean).all().item()
            bridge.append(dict(index=index,rgb_sha256=sha_tensor(rgb),latent_sha256=sha_tensor(clean),rng_before=sha_tensor(rng0),rng_after=sha_tensor(torch.cuda.get_rng_state())))
            if index<256:maintain32(engine,pool,'native_P8',clean,ctx,index)
        parent=snapshot(engine,pool)
        parent_clean=cpu(clean)
        parent_signature=tree_signature(parent)
        assert pool.latest==255 and int(engine.frame_ts.item())==257
        for j,l in enumerate(engine.kv_cache.layers):
            assert int(l.written[:l.L].sum().item())//l.tpf==(32 if j%4==3 else 16)
        parent_path=B/'parent256.pt'
        torch.save(dict(snapshot=parent,before_generation=before_parent,clean=parent_clean,source_prefix=a,bridge=bridge,configuration=resolved),parent_path)
        write(B/'parent_derivation.json',dict(parent=256,source_prefix=a,bridge=bridge,parent_signature=parent_signature,before_signature=before_signature,clean_sha256=sha_tensor(parent_clean),artifact=artifact(parent_path)))
        del clean,ctx,rgb,noise,rng0,pool;gc.collect()

        meter=ComponentMeter()
        original_prepare,original_segment=versioned.prepare,versioned.segment
        versioned.prepare=meter.wrap('prepare',original_prepare)
        versioned.segment=meter.wrap('segment',original_segment,segment=True)

        def start_case():
            p=ProgressiveVersionedPool(engine)
            restore(engine,p,before_parent)
            assert tree_signature(snapshot(engine,p))==before_signature
            p.events.clear()
            p.max_owned_bytes=p.max_scratch_bytes=p.max_old_slots=0
            p.elided_slot_copies=p.elided_slot_bytes=0
            # The real parent generation immediately precedes maintenance, as in46.
            c,context,image,noise,rng=generate(256)
            assert sha_tensor(c)==bridge[-1]['latent_sha256']
            assert sha_tensor(image)==bridge[-1]['rgb_sha256']
            assert sha_tensor(rng)==bridge[-1]['rng_before']
            return p,c,context

        def raw_split(clean,ctx,capture=False):
            # Same compiled six-layer computations, without a pending version.
            x,cond,ctrl,rope=versioned.owned_copy(versioned.prepare(engine.model,clean,ctx))
            count=engine.model.config.tokens_per_frame
            pos=TensorDict({'f_pos':ctx['frame_idx'][0,0].expand(1,count),
                't_pos':ctx['frame_timestamp'][0,0].expand(1,count),
                'y_pos':engine.model._y_pos_1f[None],'x_pos':engine.model._x_pos_1f[None]},batch_size=[1,count])
            inputs={'ctrl_emb':ctrl,'prompt_emb':ctx.get('prompt_emb'),'prompt_pad_mask':ctx.get('prompt_pad_mask')}
            v=None;corrections={};frozen=engine.kv_cache._is_frozen
            try:
                for part in range(4):
                    x,v=versioned.segment(engine.model,engine.kv_cache,6*part,x,v,pos,cond,inputs,rope)
                    x,v=x.clone(),v.clone()
                    if capture:
                        for j in range(6*part,6*(part+1)):
                            l=engine.kv_cache.layers[j];corrections[j]=cpu(l.kv[:,:,:,l.L:])
            finally:engine.kv_cache.set_frozen(frozen)
            return corrections

        # One bounded warm cycle per executed code path; no timing in compilation.
        for arm in ['raw_split','native_P8','private_progressive_P8','progressive_P8']:
            save(status='warming_segmented47',arm=arm)
            pool,clean,ctx=start_case()
            if arm=='raw_split':raw_split(clean,ctx)
            else:
                for i in range(256,260):
                    if i>256:clean,ctx,rgb,noise,rng0=generate(i,True)
                    maintain32(engine,pool,arm,clean,ctx,i)
                assert pool.task is None
            torch.cuda.synchronize();del pool,clean,ctx;gc.collect()

        qualification={};raw_results={};guards=[]
        for arm in ['native_P8','raw_split','private_progressive_P8','progressive_P8']:
            save(status='qualifying_segmented47',arm=arm)
            pool,clean,ctx=start_case()
            corrections={};outputs=[];rows=[];isolations=[];retirements=[]
            graph0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
            if arm in ['private_progressive_P8','progressive_P8']:
                advance_original=pool.advance;retire_original=pool.retire_group
                def checked_advance(lease):
                    part=pool.task.next_part
                    if arm=='progressive_P8' and part==0:
                        reject(engine,pool,'unfinished47',lambda:retire_original(lease,256,0),guards)
                    before=physical(engine,pool)
                    advance_original(lease)
                    assert physical(engine,pool)==before,('private_segment_changed_canonical',arm,part)
                    isolations.append(dict(part=part,at=pool.latest,protected_sha256=digest(before)))
                    for j in range(6*part,6*(part+1)):corrections[j]=cpu(pool.task.corrections[j])
                def checked_retire(lease,frame,part):
                    if arm=='progressive_P8' and part==0:
                        j=5;slot=slot_for(pool.cache.layers[j],256);old_owner=pool.owners[j][slot]
                        pool.owners[j][slot]=272
                        reject(engine,pool,'superseded_owner47',lambda:retire_original(lease,frame,part),guards)
                        pool.owners[j][slot]=old_owner
                    group=list(range(6*part,6*(part+1)))
                    before=physical(engine,pool,exclude=(256,group))
                    retire_original(lease,frame,part)
                    assert physical(engine,pool,exclude=(256,group))==before,('publication_changed_unrelated_state',arm,part)
                    for j in group:
                        l=pool.cache.layers[j]
                        assert sha_tensor(slot_view(l,slot_for(l,256)))==sha_tensor(corrections[j])
                    retirements.append(dict(part=part,at=frame,protected_sha256=digest(before)))
                    if arm=='progressive_P8' and part==0:
                        reject(engine,pool,'duplicate47',lambda:retire_original(lease,frame,part),guards)
                pool.advance=checked_advance;pool.retire_group=checked_retire
            if arm=='raw_split':corrections=raw_split(clean,ctx,True)
            else:
                for i in range(256,260):
                    if i>256:
                        clean,ctx,rgb,noise,rng0=generate(i,True)
                        assert torch.isfinite(clean).all().item()
                        rows.append(dict(index=i,rgb_sha256=sha_tensor(rgb),latent_sha256=sha_tensor(clean),noise_sha256=sha_tensor(noise),rng_before=sha_tensor(rng0),rng_after=sha_tensor(torch.cuda.get_rng_state())))
                        outputs.append(dict(index=i,rgb=rgb,latent=cpu(clean)))
                    maintain32(engine,pool,arm,clean,ctx,i)
                    if arm=='native_P8' and i==256:
                        corrections={j:cpu(l.kv[:,:,:,l.L:]) for j,l in enumerate(pool.cache.layers)}
                assert pool.task is None and pool.latest==259 and int(engine.frame_ts.item())==260
            torch.cuda.synchronize()
            assert int(torch._dynamo.utils.counters['stats']['unique_graphs'])==graph0,('qualification_live_compile',arm)
            assert set(corrections)==set(range(24)) and all(torch.isfinite(v).all().item() for v in corrections.values())
            final=physical(engine,pool)
            result=dict(rows=rows,correction_hashes={j:sha_tensor(v) for j,v in corrections.items()},final=final,
                final_sha256=digest(final),events=pool.events,isolation=isolations,retirements=retirements,
                max_owned_bytes=pool.max_owned_bytes,max_scratch_bytes=pool.max_scratch_bytes,
                max_correction_bytes=pool.max_correction_bytes,max_old_slots=pool.max_old_slots,
                new_graphs=0,tasks_drained=pool.task is None)
            qualification[arm]=result;raw_results[arm]=dict(corrections=corrections,outputs=outputs)
            write(B/f'qualification_{arm}.json',result)
            del pool,clean,ctx;gc.collect()
        private,progressive=qualification['private_progressive_P8'],qualification['progressive_P8']
        same_visibility={k:private[k]==progressive[k] for k in ['rows','correction_hashes','final','events']}
        assert all(same_visibility.values()),('same_visibility_difference',same_visibility)
        comparisons={}
        native=raw_results['native_P8']['corrections']
        for arm in ['raw_split','private_progressive_P8','progressive_P8']:
            comparisons[arm]=[tensor_difference(native[j],raw_results[arm]['corrections'][j]) for j in range(24)]
        qpath=B/'qualification_raw.pt';torch.save(raw_results,qpath)
        write(B/'qualification_summary.json',dict(same_visibility=same_visibility,native_correction_differences=comparisons,
            guards=guards,raw=artifact(qpath),parent=artifact(parent_path),numeric_quality_claim=False,
            all_private_isolation_checks=8,all_scoped_publication_checks=8))
        del raw_results,corrections,outputs,qualification;gc.collect()

        costs=[];diagnostics=[]
        for rep,order in enumerate([
            ['native_P8','private_progressive_P8','progressive_P8'],
            ['progressive_P8','native_P8','private_progressive_P8'],
            ['private_progressive_P8','progressive_P8','native_P8']]):
            for arm in order+['raw_split']:
                save(status='measuring_segmented47',repeat=rep,arm=arm)
                pool,clean,ctx=start_case()
                graph0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
                rows=[];output_hashes=[]
                if arm=='raw_split':
                    torch.cuda.synchronize();begin=time.perf_counter_ns()
                    raw_split(clean,ctx);torch.cuda.synchronize();end=time.perf_counter_ns()
                    rows.append(dict(frame=256,parts=4,wall_ms=(end-begin)/1e6))
                else:
                    for i in range(256,260):
                        if i>256:
                            clean,ctx,rgb,noise,rng0=generate(i,True)
                            output_hashes.append(dict(index=i,rgb_sha256=sha_tensor(rgb),latent_sha256=sha_tensor(clean)))
                        torch.cuda.synchronize();begin=time.perf_counter_ns()
                        maintenance=maintain32(engine,pool,arm,clean,ctx,i)
                        torch.cuda.synchronize();end=time.perf_counter_ns()
                        rows.append(dict(frame=i,parts=maintenance['clean_units'],wall_ms=(end-begin)/1e6))
                    assert pool.task is None and pool.latest==259
                    ref=json.loads((B/f'qualification_{arm}.json').read_text())
                    assert output_hashes==[{k:r[k] for k in ['index','rgb_sha256','latent_sha256']} for r in ref['rows']],('timing_output_drift',rep,arm)
                assert int(torch._dynamo.utils.counters['stats']['unique_graphs'])==graph0,('timing_live_compile',rep,arm)
                assert sum(r['parts'] for r in rows)==4
                costs.append(dict(repeat=rep,arm=arm,rows=rows,total_ms=sum(r['wall_ms'] for r in rows),
                    max_owned_bytes=pool.max_owned_bytes,max_scratch_bytes=pool.max_scratch_bytes,
                    max_correction_bytes=pool.max_correction_bytes,max_old_slots=pool.max_old_slots,new_graphs=0))
                write(B/'costs.json',costs)
                del pool,clean,ctx;gc.collect()
        # Intrusive CUDA component instrumentation is separate from host cost trials.
        for arm in ['raw_split','progressive_P8']:
            pool,clean,ctx=start_case();meter.enabled=True;meter.records=[];meter.current_frame=256
            if arm=='raw_split':raw_split(clean,ctx)
            else:
                for i in range(256,260):
                    if i>256:clean,ctx,rgb,noise,rng0=generate(i,True)
                    meter.current_frame=i
                    meter.measure('maintenance',lambda:maintain32(engine,pool,arm,clean,ctx,i))
            torch.cuda.synchronize();meter.enabled=False
            diagnostics.append(dict(arm=arm,spans=meter.finalize(),scope='Nested GPU/host enqueue spans; do not add overlapping levels or call this live performance.'))
            del pool,clean,ctx;gc.collect()
        write(B/'component_spans.json',diagnostics)
        versioned.prepare,versioned.segment=original_prepare,original_segment
        adapter.select('four');assert conditioning(engine)==cond_reference
        save(status='completed_segmented47',same_visibility=same_visibility,
            canonical_isolation_passed=True,scoped_publication_passed=True,
            cost_trials=len(costs),raw_artifacts=[artifact(parent_path),artifact(qpath)],
            cached_conditioning_unchanged=True,fourstep_schedule_restored=True,
            qualification_passed=True,human_Q_received=False,new_continuous_runs=0)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc(),qualification_passed=False)
        raise
    finally:
        if sampler is not None:sampler.terminate();sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    with torch.inference_mode():main()
