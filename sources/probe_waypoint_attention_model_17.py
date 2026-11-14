"""Four fixed-input actualmodel windows, original/packed/packed/original."""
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
from torch.nn.attention import sdpa_kernel, SDPBackend
from omegaconf import OmegaConf
from PIL import Image
from world_engine import WorldEngine, CtrlInput
import world_engine.patch_model as patches
from world_engine.quantize import FP8W8A8Linear

from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_packed_attention_16 import PackedAttentionRoute
from probe_waypoint_confirmation_08 import maintain, canonical, sha, write, utc
from probe_waypoint_official_g0_01 import sha_tensor

R=Path('/home/ws/work/kv_video_exp');D=R/'research';A=R/'resources/waypoint_local_realtime_01'
B=R/'runs/waypoint_attention_model_17';P=R/'runs/waypoint_fp8_opportunity_12'
OP=R/'runs/waypoint_attention_operator_16'
PROTOCOL_SHA='f2404c05f00bb61350a9891513c0a6f3c3b0a7e914465e342ff16434a16c89b8'
PARENT_SHA='0605e626f0b6e798531b2557ff95de99cf01b705b96f140faf12d06a99380edf'
SOURCES=['probe_waypoint_attention_model_17.py','analyze_waypoint_attention_model_17.py',
    'launch_waypoint_attention_model_17.py','Waypoint_Attention_Model_17_protocol.json',
    'waypoint_packed_attention_16.py','waypoint_packed_attention_index_16.py',
    'waypoint_masked_pool_04.py','waypoint_versioned_pool_03.py','probe_waypoint_confirmation_08.py',
    'probe_waypoint_masked_live_04.py','probe_waypoint_official_g0_01.py','waypoint_timed_inputs_02.py',
    'waypoint_timed_inputs_08.py','analyze_lingbot_continuous_control_01.py','lingbot_continuous_control_01.py']


def graphs(): return int(torch._dynamo.utils.counters['stats']['unique_graphs'])


def metadata(buffers): return [v for v in buffers if not v['name'].endswith('.kv')]


def differences(a, b):
    delta=a.float()-b.float()
    return dict(relative_L2=(delta.norm()/b.float().norm().clamp_min(1e-12)).item(),
        mean_abs=delta.abs().mean().item(),max_abs=delta.abs().max().item(),
        mean_squared=delta.square().mean().item())


def main():
    assert sha(D/'Waypoint_Attention_Model_17_protocol.json')==PROTOCOL_SHA
    assert sha(P/'run0.json')==PARENT_SHA
    controls=json.loads((P/'run0.json').read_text())['rows'][:16]
    assert [c['index'] for c in controls]==list(range(137,153))
    op_report=R/'reports/Waypoint_Attention_Operator_16/summary.json'
    op=json.loads(op_report.read_text())
    assert op['status']=='completed_operator16_analysis' and op['source_state_unchanged_all_cases']
    assert op['candidate_repeats_exact_all_cases'] and op['actual_flash_forward_names']
    assert json.loads((OP/'status.json').read_text())['status']=='completed_operator16_qualification'
    for name in ['waypoint_packed_attention_16.py','waypoint_packed_attention_index_16.py']:
        assert sha(D/name)==sha(OP/'sources'/name)
    B.mkdir(exist_ok=False);(B/'sources').mkdir()
    state=dict(status='preflight',pid=os.getpid(),created_utc=utc(),runs=[])
    def save(**kwargs):state.update(kwargs,updated_utc=utc());write(B/'status.json',state)
    save();sampler=None;log=None;original=None;rows=None
    try:
        files=[]
        for item in json.loads((P/'source_manifest.json').read_text())['files']:
            path=Path(item['path']);assert sha(path)==item['sha256'],path;files.append(item)
        for name in SOURCES:
            src=D/name;shutil.copyfile(src,B/'sources'/name)
            files.append(dict(path=str(src),bytes=src.stat().st_size,sha256=sha(src)))
        for path in [P/'run0.json',op_report,OP/'source_manifest.json']:
            files.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
        write(B/'source_manifest.json',dict(files=files,protocol_sha256=PROTOCOL_SHA))
        write(B/'controls.json',[dict(index=c['index'],input=c['input']) for c in controls])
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
        original=patches.flex_attention;route=PackedAttentionRoute(original);patches.flex_attention=route
        im=Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512),Image.Resampling.BILINEAR)
        seed=torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4,1,1,1)

        def reset_prefix(audit):
            route.deactivate();pool=MaskedVersionedPool(engine);pool.reset()
            torch.manual_seed(466);torch.cuda.manual_seed_all(466)
            gc.collect();torch.cuda.empty_cache()
            torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);pool.note_native(0)
            prefix=[]
            for i in range(1,137):
                torch.compiler.cudagraph_mark_step_begin();rng0=torch.cuda.get_rng_state() if audit else None
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(mouse=(0.,0.)))
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone()
                flag=torch.isfinite(clean).all();rgb=engine.vae.decode(clean.squeeze(1)).cpu();assert flag.item()
                engine._cache_pass(clean,ctx,engine.kv_cache);pool.note_native(i)
                if audit:prefix.append(dict(index=i,rgb_sha256=sha_tensor(rgb),rng_before=sha_tensor(rng0),
                    rng_after=sha_tensor(torch.cuda.get_rng_state())))
            torch.cuda.synchronize()
            return pool,prefix,canonical(engine.kv_cache) if audit else None

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            flags=dict(flash=torch.backends.cuda.flash_sdp_enabled(),math=torch.backends.cuda.math_sdp_enabled(),
                efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),cudnn=torch.backends.cuda.cudnn_sdp_enabled())
            assert flags==dict(flash=True,math=False,efficient=False,cudnn=False)
            save(status='prewarming_native',backend_flags=flags)
            pool=MaskedVersionedPool(engine);pool.reset()
            torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);pool.note_native(0)
            for i in range(1,12):
                torch.compiler.cudagraph_mark_step_begin()
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(button={87} if i%2 else set(),mouse=(1. if i%2 else -1.,0.)))
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone()
                rgb=engine.vae.decode(clean.squeeze(1)).cpu();maintain(engine,pool,'native_P4',clean,ctx,i)
                assert torch.isfinite(clean).all().item()
            torch.cuda.synchronize();del x,ctx,clean,rgb,pool
            save(status='prewarming_packed',phase='native_prefix')
            pool,_,_=reset_prefix(False);route.activate(engine.kv_cache,137)
            for c in controls:
                i=c['index'];inp=c['input'];save(phase='packed_graph_capture',frame=i)
                route.select_frame(i);torch.compiler.cudagraph_mark_step_begin()
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(button=set(inp['buttons']),mouse=(float(inp['mouse_dx']),0.)))
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone()
                rgb=engine.vae.decode(clean.squeeze(1)).cpu();maintain(engine,pool,'native_P4',clean,ctx,i)
                assert torch.isfinite(clean).all().item()
            torch.cuda.synchronize();del x,ctx,clean,rgb,pool
            prefix_ref=None;prefix_KV_ref=None;refs={};images={};latents={};cross=[]
            for ordinal,mode in enumerate(['native','packed','packed','native']):
                save(status='running_model17',ordinal=ordinal,mode=mode,phase='native_prefix')
                pool,prefix,prefix_KV=reset_prefix(True)
                if prefix_ref is None:prefix_ref=prefix;prefix_KV_ref=prefix_KV
                else:assert prefix==prefix_ref and prefix_KV==prefix_KV_ref
                if mode=='packed':route.activate(engine.kv_cache,137)
                else:assert not route.enabled
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();graph0=graphs()
                rows=[];captured=[];save(phase='timed16blocks')
                window_start=time.perf_counter_ns()
                for c in controls:
                    i=c['index'];inp=c['input'];t0=time.perf_counter_ns()
                    route.select_frame(i);torch.compiler.cudagraph_mark_step_begin()
                    rng0=torch.cuda.get_rng_state()
                    x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                    ctx=engine.prep_inputs(x,CtrlInput(button=set(inp['buttons']),mouse=(float(inp['mouse_dx']),0.)))
                    context={k:ctx[k].clone() for k in ['button','mouse','frame_idx','frame_timestamp']}
                    clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone();flag=torch.isfinite(clean).all()
                    rgb=engine.vae.decode(clean.squeeze(1)).cpu();host=time.perf_counter_ns()
                    maintenance=maintain(engine,pool,'native_P4',clean,ctx,i)
                    torch.cuda.synchronize();sync_end=time.perf_counter_ns()
                    rng1=torch.cuda.get_rng_state()
                    captured.append((rgb,clean,flag,context,rng0,rng1));end=time.perf_counter_ns()
                    rows.append(dict(index=i,start_ns=t0,host_ns=host,sync_end_ns=sync_end,end_ns=end,
                        maintenance=maintenance,route_global_write_step=route.global_write_step))
                window_end=time.perf_counter_ns();torch.cuda.synchronize()
                peaks=dict(allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                    reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
                new_graphs=graphs()-graph0;save(phase='post_timing_audit')
                rgb_cpu=[];latent_cpu=[]
                for j,(row,cap) in enumerate(zip(rows,captured,strict=True)):
                    rgb,clean,flag,cc,rng0,rng1=cap
                    assert flag.item() and rgb.shape==(4,512,1024,3) and rgb.dtype==torch.uint8
                    assert cc['button'].cpu().flatten().nonzero().flatten().tolist()==controls[j]['input']['buttons']
                    assert cc['mouse'].cpu().flatten().tolist()==[controls[j]['input']['mouse_dx'],0.]
                    assert int(cc['frame_idx'].item())==row['index']==int(cc['frame_timestamp'].item())
                    assert row['route_global_write_step']==(row['index']%8==0)
                    rgb_cpu.append(rgb);latent_cpu.append(clean.cpu())
                    row.update(rgb_sha256=sha_tensor(rgb),latent_sha256=sha_tensor(clean),
                        rng_before=sha_tensor(rng0),rng_after=sha_tensor(rng1),finite=True)
                final_KV=canonical(engine.kv_cache);final_rng=sha_tensor(torch.cuda.get_rng_state())
                assert all(torch.isfinite(l.kv).all().item() for l in engine.kv_cache.layers)
                retained=sum(c[1].numel()*c[1].element_size() for c in captured)
                key=[[(r['rgb_sha256'],r['latent_sha256'],r['rng_before'],r['rng_after']) for r in rows],final_KV,final_rng,pool.owners]
                first=mode not in refs
                if first:
                    refs[mode]=key;images[mode]=rgb_cpu;latents[mode]=latent_cpu
                    path=B/f'{mode}_diagnostic_tensors.pt'
                    torch.save(dict(rgb=rgb_cpu,latent=latent_cpu,controls=[c['input'] for c in controls]),path)
                else:assert key==refs[mode], 'Same-arm repeat diverged'
                if mode=='packed':
                    assert [(r['rng_before'],r['rng_after']) for r in rows]==[(a[2],a[3]) for a in refs['native'][0]]
                    assert final_rng==refs['native'][2] and pool.owners==refs['native'][3]
                    assert metadata(final_KV)==metadata(refs['native'][1])
                    diffs=[dict(index=137+j,RGB=differences(rgb_cpu[j],images['native'][j]),
                        latent=differences(latent_cpu[j],latents['native'][j]),
                        RGB_exact=torch.equal(rgb_cpu[j],images['native'][j])) for j in range(16)]
                    cross.append(dict(ordinal=ordinal,rows=diffs))
                run=dict(ordinal=ordinal,mode=mode,protocol_sha256=PROTOCOL_SHA,parent_run_sha256=PARENT_SHA,
                    rows=rows,prefix=prefix,prefix_KV=prefix_KV,final_KV=final_KV,final_rng=final_rng,owners=pool.owners,
                    new_graphs=new_graphs,tasks_drained=pool.task is None,private_tasks_created=pool.sequence,
                    final_frame_ts=int(engine.frame_ts.item()),window_start_ns=window_start,window_end_ns=window_end,
                    same_arm_reference_equal=True,retained_diagnostic_latent_bytes=retained,**peaks)
                write(B/f'run{ordinal}.json',run)
                assert new_graphs==0 and run['tasks_drained'] and pool.sequence==0 and run['final_frame_ts']==153
                state['runs'].append({k:v for k,v in run.items() if k not in ['rows','prefix','prefix_KV','final_KV','owners']});save()
                del captured,rgb_cpu,latent_cpu,rows,run,rgb,clean,x,ctx,flag,context,rng0,rng1,cc,cap,pool
                rows=None;gc.collect()
            write(B/'cross_backend_differences.json',dict(scope='Descriptive trajectory differences; not a humanQpass',comparisons=cross))
            save(status='completed_attention_model17',same_prefix_all_windows=True,same_arm_repeats_exact=True)
    except BaseException:
        state.update(status='failed_model17',error=traceback.format_exc())
        if rows is not None:write(B/'failed_partial_rows.json',rows)
        raise
    finally:
        if original is not None:patches.flex_attention=original
        if sampler is not None:sampler.terminate();sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    with torch.inference_mode():main()
