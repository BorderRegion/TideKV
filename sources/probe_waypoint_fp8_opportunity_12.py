"""Two ordinary P4 qualifications at FP8 native60 model time; no ROB comparison."""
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
from probe_waypoint_confirmation_08 import maintain, canonical, sha, write, utc
from probe_waypoint_official_g0_01 import sha_tensor

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'
A=R/'resources/waypoint_local_realtime_01'
B=R/'runs/waypoint_fp8_opportunity_12'
PROTOCOL_SHA='d411188203489312b4c4126f7aa164e950a154faae67effec3bedd84cd04f537'
CONFIG_SHA='5f335e4a0e12aa0c99691214ff509fac69449087ae12c5d2073272de96815feb'
SOURCES=['probe_waypoint_fp8_opportunity_12.py','analyze_waypoint_fp8_opportunity_12.py','check_waypoint_fp8_opportunity_12.py','Waypoint_FP8_Opportunity_12_protocol.json',
         'Waypoint_FP8_Opportunity_12_design.json','Waypoint_FP8_12_environment.json',
         'waypoint_process_inputs_10.py','waypoint_timed_inputs_08.py','Waypoint_Next_08_protocol.json',
         'waypoint_masked_pool_04.py','waypoint_versioned_pool_03.py','probe_waypoint_confirmation_08.py',
         'probe_waypoint_masked_live_04.py','probe_waypoint_official_g0_01.py','waypoint_timed_inputs_02.py',
         'analyze_lingbot_continuous_playout_01.py','analyze_lingbot_continuous_control_01.py','lingbot_continuous_control_01.py']


def main():
    assert sha(D/'Waypoint_FP8_Opportunity_12_protocol.json')==PROTOCOL_SHA
    B.mkdir(exist_ok=False);(B/'sources').mkdir()
    state=dict(status='preflight',pid=os.getpid(),created_utc=utc(),runs=[],method='native_P4')
    def save(**updates):
        state.update(updates,updated_utc=utc());write(B/'status.json',state)
    save();source=None;sampler=None;log=None;active_rows=None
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
        check=subprocess.run([os.sys.executable,str(B/'sources/check_waypoint_fp8_opportunity_12.py')],
                             check=True,capture_output=True,text=True)
        write(B/'CPU_preflight.json',json.loads(check.stdout))
        log=(B/'gpu.csv').open('x')
        sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem',
                                  '--format=csv','-l','1'],stdout=log,stderr=subprocess.DEVNULL,env=dict(os.environ,TZ='UTC'))
        save(status='loading',sampler_pid=sampler.pid)
        torch.manual_seed(464);torch.cuda.manual_seed_all(464)
        engine=WorldEngine(str(A/'dit'),quant='fp8w8a8',device='cuda',dtype=torch.bfloat16,
                           model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),'auto_aspect_ratio':False,'inference_fps':60})
        resolved=OmegaConf.to_container(engine.model_cfg,resolve=True)
        original=OmegaConf.to_container(OmegaConf.load(A/'dit/config.yaml'),resolve=True)
        for key,value in original.items():
            if key not in ['inference_fps','ae_uri','auto_aspect_ratio']:assert resolved[key]==value,key
        assert resolved['inference_fps']==60 and resolved['base_fps']==15 and resolved['temporal_compression']==4
        assert list(resolved['scheduler_sigmas'])==[1.,.9,.75,.3,0.] and engine.ts_mult==1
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
        assert len(kvs)==24 and all(l.kv.dtype==torch.bfloat16 for l in engine.kv_cache.layers)
        write(B/'quantization_inventory.json',dict(argument='fp8w8a8',modules=modules,KV=kvs,KV_bytes=sum(v['bytes'] for v in kvs)))

        save(torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),ts_mult=1,model_fps=60,playback_fps=60)
        im=Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512),Image.Resampling.BILINEAR)
        seed=torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4,1,1,1)
        pool=MaskedVersionedPool(engine);pool.reset()
        save(status='prewarming',action=0)
        torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);pool.note_native(0)
        for i in range(1,12):
            torch.compiler.cudagraph_mark_step_begin()
            x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
            ctx=engine.prep_inputs(x,CtrlInput(button={87} if i%2 else set(),mouse=(1. if i%2 else -1.,0.)))
            clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone();finite=torch.isfinite(clean).all()
            rgb=engine.vae.decode(clean.squeeze(1)).cpu()
            maintain(engine,pool,'native_P4',clean,ctx,i)
            assert finite.item(),'Nonfinite warmup latent'
        torch.cuda.synchronize();del x,ctx,clean,rgb,pool
        prefix_reference=None;prefix_KV_reference=None
        for ordinal in range(2):
            save(status='running_timebase_qualification',ordinal=ordinal,phase='prefill',action=0)
            pool=MaskedVersionedPool(engine);pool.reset()
            torch.manual_seed(466);torch.cuda.manual_seed_all(466)
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            tpre=time.perf_counter_ns()
            torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);pool.note_native(0)
            prefix=[]
            for i in range(1,137):
                torch.compiler.cudagraph_mark_step_begin();rng0=torch.cuda.get_rng_state()
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(mouse=(0.,0.)))
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone();finite=torch.isfinite(clean).all()
                rgb=engine.vae.decode(clean.squeeze(1)).cpu()
                assert finite.item(),'Nonfinite prefix latent' 
                engine._cache_pass(clean,ctx,engine.kv_cache);pool.note_native(i)
                assert int(ctx['frame_idx'].item())==i and int(ctx['frame_timestamp'].item())==i
                prefix.append(dict(index=i,rgb_sha256=sha_tensor(rgb),rng_before=sha_tensor(rng0),rng_after=sha_tensor(torch.cuda.get_rng_state())))
                if i%32==0:save(action=i)
            torch.cuda.synchronize()
            if prefix_reference is None:prefix_reference=prefix
            else:assert prefix==prefix_reference,'Native prefix or RNG differs'
            prefix_KV=canonical(engine.kv_cache)
            if prefix_KV_reference is None:prefix_KV_reference=prefix_KV
            else:assert prefix_KV==prefix_KV_reference,'Native prefix fullKV differs'
            assert all(torch.isfinite(l.kv).all().item() for l in engine.kv_cache.layers),'Nonfinite prefix KV'
            prefill_seconds=(time.perf_counter_ns()-tpre)/1e9
            del x,ctx,clean,rgb,rng0
            graph0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
            save(phase='paced60_independent_process_inputs')
            rows=[];captured=[];contexts=[];active_rows=rows
            anchor=dict(perf_ns=time.perf_counter_ns(),unix_ns=time.time_ns())
            source=ProcessControls(466)
            end_target=source.origin_ns+25*10**9
            while True:
                target=source.origin_ns+500_000+round(len(rows)*4/60*10**9)
                if target>=end_target and source.done.is_set() and not source.has_pending():break
                if source.error:raise RuntimeError(source.error)
                if len(rows)>=405 or time.perf_counter_ns()>source.origin_ns+90*10**9:
                    raise RuntimeError('Bounded qualification exceeded405blocks/90s; retain partial failure')
                before_wait=time.perf_counter_ns()
                delay=(target-before_wait)/1e9
                if delay>0:time.sleep(delay)
                wait_end=time.perf_counter_ns()
                torch.compiler.cudagraph_mark_step_begin();inp=source.admit();i=137+len(rows)
                rng0=torch.cuda.get_rng_state()
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(button=set(inp['buttons']),mouse=(float(inp['mouse_dx']),0.)))
                contexts.append({k:ctx[k].clone() for k in ['button','mouse','frame_idx','frame_timestamp']})
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone();finite=torch.isfinite(clean).all()
                rgb=engine.vae.decode(clean.squeeze(1)).cpu()
                host=time.perf_counter_ns();m=maintain(engine,pool,'native_P4',clean,ctx,i)
                torch.cuda.synchronize();end=time.perf_counter_ns()
                rows.append(dict(index=i,input=inp,frames=4,host_ns=host,end_ns=end,maintenance=m,
                                 scheduled_admission_ns=target,wait_start_ns=before_wait,wait_end_ns=wait_end,
                                 generation_host_ms=(host-inp['admitted_ns'])/1e6,maintenance_ms=(end-host)/1e6,
                                 active_cycle_ms=(end-inp['admitted_ns'])/1e6,
                                 scheduler_wait_ms=(wait_end-before_wait)/1e6,admission_lateness_ms=(inp['admitted_ns']-target)/1e6))
                captured.append((rgb,rng0,torch.cuda.get_rng_state(),finite))
            events=source.finish()
            peaks=dict(peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            new_graphs=int(torch._dynamo.utils.counters['stats']['unique_graphs'])-graph0
            save(phase='post_timing_audit',action=rows[-1]['index'])
            assert 375<=len(rows)<=405
            assert all(torch.isfinite(l.kv).all().item() for l in engine.kv_cache.layers),'Nonfinite final KV'
            input_audit=audit_admissions(events,rows)
            for row,cap,cc in zip(rows,captured,contexts,strict=True):
                assert cap[3].item(),'Nonfinite timed latent'
                assert tuple(cap[0].shape)==(4,512,1024,3) and cap[0].dtype==torch.uint8
                assert cc['button'].cpu().flatten().nonzero().flatten().tolist()==row['input']['buttons']
                assert cc['mouse'].cpu().flatten().tolist()==[row['input']['mouse_dx'],0.]
                assert int(cc['frame_idx'].item())==row['index'] and int(cc['frame_timestamp'].item())==row['index']
                assert all(events[j]['arrived_ns']<=events[j]['received_ns']<=row['input']['admitted_ns'] for j in row['input']['consumed_ids'])
                row.update(frame_idx=int(cc['frame_idx'].item()),frame_timestamp=int(cc['frame_timestamp'].item()),
                           rgb_sha256=sha_tensor(cap[0]),rng_before=sha_tensor(cap[1]),rng_after=sha_tensor(cap[2]))
            run=dict(ordinal=ordinal,arm='native_P4',protocol_sha256=PROTOCOL_SHA,model_fps=60,ts_mult=1,
                     source_pid=source.process.pid,consumer_pid=os.getpid(),source_metadata=source.source_metadata,
                     origin_ns=source.origin_ns,clock_anchor=anchor,prefix=prefix,prefix_KV=prefix_KV,rows=rows,events=events,
                     quant='fp8w8a8',finite_latent_checks=len(rows),final_KV_finite=True,
                     emission_intervals=source.emission_intervals,input_audit=input_audit,
                     new_live_graphs=new_graphs,tasks_drained=pool.task is None,private_tasks_created=pool.sequence,
                     prefill_seconds=prefill_seconds,measured_wall_seconds=(rows[-1]['end_ns']-source.origin_ns)/1e9,
                     drain_after_producer_ms=max(0,rows[-1]['end_ns']-end_target)/1e6,
                     final_KV=canonical(engine.kv_cache),final_frame_ts=int(engine.frame_ts.item()),**peaks)
            write(B/f'run{ordinal}.json',run)
            assert new_graphs==0,('Live compilation',ordinal,new_graphs)
            assert run['tasks_drained'] and run['private_tasks_created']==0 and run['source_pid']!=run['consumer_pid']
            state['runs'].append({k:v for k,v in run.items() if k not in ['rows','events','emission_intervals','prefix','prefix_KV','final_KV']});save()
            del rows,events,captured,contexts,row,cap,cc,run,rgb,clean,x,ctx,rng0,pool,source
            active_rows=None;source=None;gc.collect()
        save(status='completed_fp8_opportunity12',native_prefix_RGB_RNG_equal=True,native_prefix_fullKV_equal=True,measurement_qualification=True)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc(),measurement_qualification=False)
        if active_rows is not None:write(B/'failed_partial_rows.json',active_rows)
        if source is not None:
            try:write(B/'failed_partial_inputs.json',source.finish(abort=True))
            except BaseException:state['source_cleanup_error']=traceback.format_exc()
        raise
    finally:
        if sampler is not None:sampler.terminate();sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    with torch.inference_mode():main()
