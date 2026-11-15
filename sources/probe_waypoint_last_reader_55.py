"""One FP8 full-history parent: segmented math, version isolation and real costs."""
import datetime
import sys
import inspect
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
from waypoint_liveness_pool_48 import LivenessProgressivePool,maintain48
from waypoint_last_reader_pool_55 import LastReaderProgressivePool
from probe_waypoint_consumer_deferral_19 import cpu
from probe_waypoint_progressive_20 import physical, reject
from waypoint_euler_subset_23 import EulerSubset23
from waypoint_compact_history_41 import install_before_first_frame

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'
A=R/'resources/waypoint_local_realtime_01'
B=R/'runs/waypoint_last_reader_55'
PROTOCOL_SHA='cea9aca6e60d52939d8e40f4df509eca78af897a334a6dc9cd2d0690e7eb95c1'
CONFIG_SHA='5f335e4a0e12aa0c99691214ff509fac69449087ae12c5d2073272de96815feb'
SOURCES=[x['name'] for x in json.loads((D/'Waypoint_Last_Reader_55_preparation.json').read_text())['files']]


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


def durable(engine,pool):
    # Persistent state exactly protected; only explicitly dead selftail/mask omitted.
    result=physical(engine,pool)
    result.pop('epoch');result.pop('sequence')
    for j,l in enumerate(engine.kv_cache.layers):
        result['cache'].pop(f'layers.{j}._mask_written')
        result['cache'][f'layers.{j}.kv']=tree_signature(l.kv[:,:,:,:l.L])
    return result


class MemoryTrace:
    # Diagnostic callbacks after each correction allocation and accounting point.
    # No interpreter tracing or model hooks; never enabled in host cost trials.
    def __init__(self,pool):
        self.pool=pool;self.peak=0;self.peak_record=None;self.samples=0
        self.original_begin=pool.begin;self.original_account=pool.account
    def record(self,frame=None,scratch=()):
        t=self.pool.task
        owned=0 if t is None else sum(versioned.tensor_bytes(getattr(t,k)) for k in ['clean','inputs','written','x','v','cond','ctx','rope','old','corrections'])
        if frame is not None:scratch=frame.f_locals.get('scratch',scratch)
        scratch_bytes=versioned.tensor_bytes(scratch);amount=owned+scratch_bytes;self.samples+=1
        if amount>self.peak:
            self.peak=amount;self.peak_record=dict(task_owned_bytes=owned,scratch_bytes=scratch_bytes,
                combined_bytes=amount,latest=self.pool.latest,next_part=None if t is None else t.next_part,
                correction_bytes=0 if t is None else versioned.tensor_bytes(t.corrections),
                old_slot_bytes=0 if t is None else versioned.tensor_bytes(t.old),
                caller=None if frame is None else frame.f_code.co_name)
    def __enter__(self):
        owner=self
        class ObservedCorrections(dict):
            def __setitem__(self,key,value):
                super().__setitem__(key,value)
                frame=inspect.currentframe().f_back
                owner.record(frame);del frame
        def begin(*args,**kwargs):
            lease=self.original_begin(*args,**kwargs)
            self.pool.task.corrections=ObservedCorrections(self.pool.task.corrections)
            self.record();return lease
        def account(scratch=()):
            self.original_account(scratch)
            frame=inspect.currentframe().f_back
            self.record(frame,scratch);del frame
        self.pool.begin=begin;self.pool.account=account
        return self
    def __exit__(self,*args):
        self.pool.begin=self.original_begin;self.pool.account=self.original_account
    def result(self):return dict(peak_task_plus_scratch_bytes=self.peak,peak=self.peak_record,samples=self.samples,
        scope='Simultaneously live explicit task and scratch tensors after correction allocations and account calls; excludes globalmodel/canonicalKV/compiledkernelworkspace. Cost trials uninstrumented; allocator peaks separate.')


def main():
    assert sha(D/'Waypoint_Last_Reader_55_protocol.json')==PROTOCOL_SHA
    protocol=json.loads((D/'Waypoint_Last_Reader_55_protocol.json').read_text())
    assert sha(D/'Waypoint_Last_Reader_55_CPU_audit.json') == protocol['CPU_contract_sha256']
    preparation=json.loads((D/'Waypoint_Last_Reader_55_preparation.json').read_text())
    for item in preparation['files']:
        assert sha(D/item['name'])==item['sha256'],item['name']
    B.mkdir(exist_ok=False);(B/'sources').mkdir()
    state=dict(status='preflight',pid=os.getpid(),proc_start_ticks=Path('/proc/self/stat').read_text().split(') ',1)[1].split()[19],created_utc=utc(),runs=[],method='last_reader_old_KV_release_qualification')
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
        check=subprocess.run([os.sys.executable,str(B/'sources/check_waypoint_last_reader_55.py')],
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
        prior=R/'runs/waypoint_segmented_fp8_47_r1'
        old=json.loads((prior/'parent_derivation.json').read_text())
        parent_path=Path(old['artifact']['path']);assert sha(parent_path)==old['artifact']['sha256']
        saved=torch.load(parent_path,map_location='cpu',weights_only=True,mmap=True)
        before_parent=saved['before_generation'];before_signature=tree_signature(before_parent)
        assert before_signature==old['before_signature'];adapter.select('three')
        state['total_generated_blocks']=22
        arms=['baseline_P8','early_release_P8']

        def generate(index):
            torch.compiler.cudagraph_mark_step_begin()
            noise=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
            ctx=engine.prep_inputs(noise,CtrlInput(button=set() if index==256 else {87},mouse=(0. if index==256 else 1.,0.)))
            clean=engine._denoise_pass(noise,ctx,engine.kv_cache).clone()
            rgb=engine.vae.decode(clean.squeeze(1)).cpu()
            state['total_generated_blocks']+=1
            return clean,ctx,rgb

        def start(arm):
            pool=LastReaderProgressivePool(engine) if arm=='early_release_P8' else LivenessProgressivePool(engine)
            restore(engine,pool,before_parent)
            assert tree_signature(snapshot(engine,pool))==before_signature
            pool.events.clear();pool.max_owned_bytes=pool.max_scratch_bytes=pool.max_old_slots=0
            clean,ctx,rgb=generate(256)
            return pool,clean,ctx,rgb

        def maintenance(arm,pool,clean,ctx,i):
            return maintain48(engine,pool,clean,ctx,i)

        for arm in arms:
            save(status='warming_last_reader55',arm=arm)
            pool,clean,ctx,rgb=start(arm)
            for i in range(256,261):
                if i>256:clean,ctx,rgb=generate(i)
                maintenance(arm,pool,clean,ctx,i)
            assert pool.task is None;torch.cuda.synchronize();del pool,clean,ctx,rgb;gc.collect()

        records={};raw={}
        for arm in arms:
            save(status='qualifying_last_reader55',arm=arm)
            pool,clean,ctx,rgb=start(arm)
            graph0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
            memory=MemoryTrace(pool);rows=[];outputs=[]
            for i in range(256,261):
                if i>256:clean,ctx,rgb=generate(i)
                assert torch.isfinite(clean).all().item()
                before=physical(engine,pool)
                before.pop('sequence');before.pop('epoch')
                # Same whole canonical state before each next generation's maintenance:
                # previous dead scratch has now been overwritten by upsert.
                row=dict(index=i,rgb_sha256=sha_tensor(rgb),latent_sha256=sha_tensor(clean),before_maintenance_sha256=digest(before))
                outputs.append(dict(index=i,rgb=rgb,latent=cpu(clean)))
                with memory:
                    row['maintenance']=maintenance(arm,pool,clean,ctx,i)
                torch.cuda.synchronize()
                row['durable_after_sha256']=digest(durable(engine,pool))
                rows.append(row)
            final=physical(engine,pool);final.pop('sequence');final.pop('epoch')
            assert pool.task is None and pool.latest==260 and int(engine.frame_ts.item())==261
            assert int(torch._dynamo.utils.counters['stats']['unique_graphs'])==graph0
            record=dict(arm=arm,rows=rows,final_sha256=digest(final),events=pool.events,
                memory_trace=memory.result(),max_owned_bytes=pool.max_owned_bytes,max_scratch_bytes=pool.max_scratch_bytes,
                max_correction_bytes=pool.max_correction_bytes,dead_tail_advances=getattr(pool,'dead_tail_advances',0),
                elided_tail_scratch_bytes=getattr(pool,'elided_tail_scratch_bytes',0),
                elided_mask_scratch_bytes=getattr(pool,'elided_mask_scratch_bytes',0),new_graphs=0,last_reader_released_bytes=getattr(pool,'last_reader_released_bytes',0))
            records[arm]=record;raw[arm]=outputs
            write(B/f'qualification_{arm}.json',record)
            del pool,clean,ctx,rgb;gc.collect()
        # Work-placement metadata differs for upfront private reference; data does not.
        for arm in arms[1:]:
            for a,b in zip(records[arms[0]]['rows'],records[arm]['rows'],strict=True):
                for key in ['index','rgb_sha256','latent_sha256','before_maintenance_sha256','durable_after_sha256']:
                    assert a[key]==b[key],('visible_or_durable_difference',arm,a['index'],key)
            assert records[arms[0]]['final_sha256']==records[arm]['final_sha256']
            assert records[arms[0]]['events']==records[arm]['events']
        assert records['early_release_P8']['dead_tail_advances']==4
        assert records['early_release_P8']['last_reader_released_bytes']==52*2**20
        assert records['early_release_P8']['elided_tail_scratch_bytes']==48*2**20
        raw_path=B/'qualification_outputs.pt';torch.save(raw,raw_path)
        write(B/'qualification_summary.json',dict(same_visible_outputs_and_durable_states=True,full_state_reconverges_before_next_maintenance=True,
            parent_source=old['artifact'],raw=artifact(raw_path),records=list(records),first_parent_crossprocess_bridge=dict(
                current_rgb_sha256=records[arms[0]]['rows'][0]['rgb_sha256'],prior_rgb_sha256=old['bridge'][-1]['rgb_sha256'],
                exact=records[arms[0]]['rows'][0]['rgb_sha256']==old['bridge'][-1]['rgb_sha256']),
            new_quality_scores=0,new_continuous_runs=0))
        del raw,outputs;gc.collect()

        costs=[]
        for rep,order in enumerate([['baseline_P8','early_release_P8'],['early_release_P8','baseline_P8'],['baseline_P8','early_release_P8']]):
            for arm in order:
                save(status='measuring_last_reader55',repeat=rep,arm=arm)
                pool,clean,ctx,rgb=start(arm)
                graph0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
                torch.cuda.reset_peak_memory_stats();base_allocated=torch.cuda.memory_allocated()
                rows=[]
                for i in range(256,261):
                    if i>256:clean,ctx,rgb=generate(i)
                    assert sha_tensor(rgb)==records[arm]['rows'][i-256]['rgb_sha256']
                    torch.cuda.synchronize();begin=time.perf_counter_ns()
                    m=maintenance(arm,pool,clean,ctx,i)
                    torch.cuda.synchronize();end=time.perf_counter_ns()
                    rows.append(dict(frame=i,parts=m['clean_units'],wall_ms=(end-begin)/1e6))
                assert pool.task is None and sum(r['parts'] for r in rows)==4
                assert int(torch._dynamo.utils.counters['stats']['unique_graphs'])==graph0
                costs.append(dict(repeat=rep,arm=arm,rows=rows,maintenance256to259_ms=sum(r['wall_ms'] for r in rows[:4]),
                    active_allocator_baseline_bytes=base_allocated,allocator_peak_bytes=torch.cuda.max_memory_allocated(),
                    max_owned_bytes=pool.max_owned_bytes,max_scratch_bytes=pool.max_scratch_bytes,new_graphs=0,
                    elided_tail_scratch_bytes=getattr(pool,'elided_tail_scratch_bytes',0),elided_mask_scratch_bytes=getattr(pool,'elided_mask_scratch_bytes',0)))
                write(B/'costs.json',costs)
                del pool,clean,ctx,rgb;gc.collect()
        adapter.select('four');assert conditioning(engine)==cond_reference
        save(status='completed_last_reader55',qualification_passed=True,same_visible_outputs_and_durable_states=True,
            cost_trials=len(costs),raw_artifacts=[artifact(raw_path)],parent_source=old['artifact'],cached_conditioning_unchanged=True,
            fourstep_schedule_restored=True,new_continuous_runs=0,human_Q_pending=False)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc(),qualification_passed=False)
        if 'raw' in locals():torch.save(raw,B/'failed_partial_raw.pt')
        raise
    finally:
        if sampler is not None:sampler.terminate();sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    with torch.inference_mode():main()
