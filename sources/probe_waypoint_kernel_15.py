"""One fixed FP8 cost diagnostic; three windows, no realtime/ROB claim."""
import gc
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
from probe_waypoint_confirmation_08 import maintain, canonical, sha, write, utc
from probe_waypoint_official_g0_01 import sha_tensor

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
A=R/'resources/waypoint_local_realtime_01';B=R/'runs/waypoint_kernel_15'
P=R/'runs/waypoint_fp8_opportunity_12'
PROTOCOL_SHA='808e8bfb816d1c7e4a4faa7e0e8100aa036d6351b292968e1ac8f948bf2d156e'
PARENT_SHA='0605e626f0b6e798531b2557ff95de99cf01b705b96f140faf12d06a99380edf'
STAGES=['prepare','denoise','finite','decode','host_copy','maintenance']
SOURCES=['probe_waypoint_kernel_15.py','analyze_waypoint_kernel_15.py','check_waypoint_cost_14.py','analyze_waypoint_cost_14.py',
         'Waypoint_Kernel_15_protocol.json','Waypoint_Cost_14_design.json',
         'waypoint_masked_pool_04.py','waypoint_versioned_pool_03.py','probe_waypoint_confirmation_08.py',
         'probe_waypoint_masked_live_04.py','probe_waypoint_official_g0_01.py','waypoint_timed_inputs_02.py',
         'waypoint_timed_inputs_08.py','analyze_lingbot_continuous_control_01.py','lingbot_continuous_control_01.py']


def main():
    assert sha(D/'Waypoint_Kernel_15_protocol.json')==PROTOCOL_SHA
    assert sha(P/'run0.json')==PARENT_SHA
    parent=json.loads((P/'run0.json').read_text());controls=parent['rows'][:16]
    assert [r['index'] for r in controls]==list(range(137,153))
    B.mkdir(exist_ok=False);(B/'sources').mkdir()
    state=dict(status='preflight',pid=os.getpid(),created_utc=utc(),runs=[])
    def save(**kw):state.update(kw,updated_utc=utc());write(B/'status.json',state)
    save();sampler=None;log=None;rows=None
    try:
        files=[]
        original=json.loads((P/'source_manifest.json').read_text())['files']
        for item in original:
            path=Path(item['path'])
            assert sha(path)==item['sha256'],path
            files.append(item)
        for name in SOURCES:
            src=D/name;shutil.copyfile(src,B/'sources'/name)
            files.append(dict(path=str(src),bytes=src.stat().st_size,sha256=sha(src)))
        files.append(dict(path=str(P/'run0.json'),bytes=(P/'run0.json').stat().st_size,sha256=PARENT_SHA))
        write(B/'source_manifest.json',dict(files=files,protocol_sha256=PROTOCOL_SHA))
        write(B/'controls.json',[dict(index=r['index'],input=r['input']) for r in controls])
        check=subprocess.run([os.sys.executable,str(B/'sources/check_waypoint_cost_14.py')],check=True,capture_output=True,text=True)
        write(B/'CPU_preflight.json',json.loads(check.stdout))
        log=(B/'gpu.csv').open('x')
        sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm',
            '--format=csv','-l','1'],stdout=log,stderr=subprocess.DEVNULL,env=dict(os.environ,TZ='UTC'))
        save(status='loading',sampler_pid=sampler.pid)
        torch.manual_seed(464);torch.cuda.manual_seed_all(464)
        engine=WorldEngine(str(A/'dit'),quant='fp8w8a8',device='cuda',dtype=torch.bfloat16,
            model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),'auto_aspect_ratio':False,'inference_fps':60})
        cfg=OmegaConf.to_container(engine.model_cfg,resolve=True)
        assert cfg==json.loads((P/'resolved_config.json').read_text())
        assert engine.ts_mult==1 and sum(isinstance(m,FP8W8A8Linear) for m in engine.model.modules())==120
        assert all(l.kv.dtype==torch.bfloat16 for l in engine.kv_cache.layers)
        write(B/'resolved_config.json',cfg)
        im=Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512),Image.Resampling.BILINEAR)
        seed=torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4,1,1,1)
        pool=MaskedVersionedPool(engine);pool.reset()
        save(status='prewarming')
        torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);pool.note_native(0)
        for i in range(1,12):
            torch.compiler.cudagraph_mark_step_begin()
            x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
            ctx=engine.prep_inputs(x,CtrlInput(button={87} if i%2 else set(),mouse=(1. if i%2 else -1.,0.)))
            clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone();flag=torch.isfinite(clean).all()
            rgb=engine.vae.decode(clean.squeeze(1)).cpu();maintain(engine,pool,'native_P4',clean,ctx,i)
            assert flag.item()
        torch.cuda.synchronize();del x,ctx,clean,flag,rgb,pool
        prefix_ref=None;prefix_KV_ref=None;output_ref=None;final_ref=None;RNG_ref=None
        order=[(1,m) for m in ['observed_before','profiled','observed_after']]
        for ordinal,(round_id,mode) in enumerate(order):
            save(status='running_diagnostic',ordinal=ordinal,round=round_id,mode=mode,phase='prefill')
            pool=MaskedVersionedPool(engine);pool.reset()
            torch.manual_seed(466);torch.cuda.manual_seed_all(466)
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);pool.note_native(0)
            prefix=[]
            for i in range(1,137):
                torch.compiler.cudagraph_mark_step_begin();rng0=torch.cuda.get_rng_state()
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(mouse=(0.,0.)))
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone();flag=torch.isfinite(clean).all()
                rgb=engine.vae.decode(clean.squeeze(1)).cpu();assert flag.item()
                engine._cache_pass(clean,ctx,engine.kv_cache);pool.note_native(i)
                prefix.append(dict(index=i,rgb_sha256=sha_tensor(rgb),rng_before=sha_tensor(rng0),rng_after=sha_tensor(torch.cuda.get_rng_state())))
            torch.cuda.synchronize();prefix_KV=canonical(engine.kv_cache)
            if prefix_ref is None:prefix_ref=prefix;prefix_KV_ref=prefix_KV
            else:assert prefix_ref==prefix and prefix_KV_ref==prefix_KV
            del x,ctx,clean,flag,rgb,rng0
            events=[[torch.cuda.Event(enable_timing=True) for _ in range(7)] for _ in range(16)] if mode=='staged' else None
            if events:
                for group in events:
                    for event in group:event.record()
                torch.cuda.synchronize()
            graph0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
            rows=[];captured=[];save(phase='fixed16_timed_window')
            prof=None
            if mode=='profiled':
                prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False,with_stack=False,profile_memory=False)
                prof.start()
            window_start=time.perf_counter_ns()
            for j,c in enumerate(controls):
                i=c['index'];inp=c['input'];observed=mode!='lean';ev=events[j] if events else None
                h=[];t0=time.perf_counter_ns()
                torch.compiler.cudagraph_mark_step_begin()
                if ev:ev[0].record();h.append(t0)
                rng0=torch.cuda.get_rng_state() if observed else None
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(button=set(inp['buttons']),mouse=(float(inp['mouse_dx']),0.)))
                context={k:ctx[k].clone() for k in ['button','mouse','frame_idx','frame_timestamp']} if observed else None
                if ev:ev[1].record();h.append(time.perf_counter_ns())
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone()
                if ev:ev[2].record();h.append(time.perf_counter_ns())
                flag=torch.isfinite(clean).all() if observed else None
                if ev:ev[3].record();h.append(time.perf_counter_ns())
                device_rgb=engine.vae.decode(clean.squeeze(1))
                if ev:ev[4].record();h.append(time.perf_counter_ns())
                rgb=device_rgb.cpu()
                if ev:ev[5].record()
                host=time.perf_counter_ns()
                if ev:h.append(host)
                maintenance=maintain(engine,pool,'native_P4',clean,ctx,i)
                if ev:ev[6].record();h.append(time.perf_counter_ns())
                torch.cuda.synchronize();sync_end=time.perf_counter_ns()
                rng1=torch.cuda.get_rng_state() if observed else None
                captured.append((rgb,flag,context,rng0,rng1));end=time.perf_counter_ns()
                if ev:h.extend([sync_end,end])
                rows.append(dict(index=i,start_ns=t0,host_ns=host,sync_end_ns=sync_end,end_ns=end,
                    maintenance=maintenance,host_boundaries_ns=h))
            window_end=time.perf_counter_ns();torch.cuda.synchronize()
            if prof is not None:
                prof.stop();prof.export_chrome_trace(str(B/'trace.json'))
            peaks=dict(allocated_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            new_graphs=int(torch._dynamo.utils.counters['stats']['unique_graphs'])-graph0
            save(phase='post_timing_audit')
            for j,(row,cap) in enumerate(zip(rows,captured,strict=True)):
                rgb,flag,cc,rng0,rng1=cap
                assert rgb.shape==(4,512,1024,3) and rgb.dtype==torch.uint8
                row['rgb_sha256']=sha_tensor(rgb)
                if mode!='lean':
                    assert flag.item()
                    assert cc['button'].cpu().flatten().nonzero().flatten().tolist()==controls[j]['input']['buttons']
                    assert cc['mouse'].cpu().flatten().tolist()==[controls[j]['input']['mouse_dx'],0.]
                    assert int(cc['frame_idx'].item())==row['index']==int(cc['frame_timestamp'].item())
                    row.update(rng_before=sha_tensor(rng0),rng_after=sha_tensor(rng1),finite=True)
                if events:
                    row['stream_stage_ms']={name:events[j][k].elapsed_time(events[j][k+1]) for k,name in enumerate(STAGES)}
                    row['stream_span_ms']=events[j][0].elapsed_time(events[j][6])
            final_rng=sha_tensor(torch.cuda.get_rng_state());final_KV=canonical(engine.kv_cache)
            assert all(torch.isfinite(l.kv).all().item() for l in engine.kv_cache.layers)
            hashes=[r['rgb_sha256'] for r in rows]
            if output_ref is None:output_ref=hashes;final_ref=final_KV;RNG_ref=final_rng
            else:assert hashes==output_ref and final_ref==final_KV and RNG_ref==final_rng
            run=dict(ordinal=ordinal,round=round_id,mode=mode,protocol_sha256=PROTOCOL_SHA,
                parent_run_sha256=PARENT_SHA,rows=rows,prefix=prefix,prefix_KV=prefix_KV,final_KV=final_KV,final_rng=final_rng,
                new_graphs=new_graphs,tasks_drained=pool.task is None,private_tasks_created=pool.sequence,
                final_frame_ts=int(engine.frame_ts.item()),window_start_ns=window_start,window_end_ns=window_end,
                all_finite_checked=mode!='lean',same_engine_reference_equal=True,
                cross_process_parent_prefix_equal=prefix==parent['prefix'],
                cross_process_parent_RGB_equal=hashes==[r['rgb_sha256'] for r in controls],**peaks)
            if prof is not None:
                run['trace']=dict(path=str(B/'trace.json'),sha256=sha(B/'trace.json'),bytes=(B/'trace.json').stat().st_size)
            write(B/f'run{ordinal}.json',run)
            assert new_graphs==0 and run['tasks_drained'] and pool.sequence==0 and run['final_frame_ts']==153
            state['runs'].append({k:v for k,v in run.items() if k not in ['rows','prefix','prefix_KV','final_KV']});save()
            del events,captured,rows,run,rgb,device_rgb,clean,x,ctx,flag,context,rng0,rng1,cc,cap,pool
            rows=None;gc.collect()
        save(status='completed_kernel15',same_engine_all_modes_exact=True)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc())
        if rows is not None:write(B/'failed_partial_rows.json',rows)
        raise
    finally:
        if sampler is not None:sampler.terminate();sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    with torch.inference_mode():main()
