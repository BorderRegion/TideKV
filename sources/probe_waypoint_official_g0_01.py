"""Official patched/compiled BF16 runtime using existing pinned local assets."""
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
from PIL import Image,ImageDraw
from world_engine import WorldEngine,CtrlInput

R=Path('/home/ws/work/kv_video_exp')
A=R/'resources/waypoint_local_realtime_01'
B=R/'runs/waypoint_official_g0_01'


def sha_tensor(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def control(i):
    return CtrlInput(button={87} if 137<=i<=148 else set(),mouse=(12 if 155<=i<=166 else -12 if 167<=i<=178 else 0,0))


def main():
    B.mkdir(exist_ok=False);(B/'sources').mkdir()
    for name in ['probe_waypoint_official_g0_01.py','Waypoint_Official_G0_01_protocol.json']:
        shutil.copyfile(R/'research'/name,B/'sources'/name)
    source=R/'research/Waypoint_Official_Source_01';manifest=json.loads((source/'manifest.json').read_text())
    for entry in manifest['files']:
        p=source/entry['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']
    shutil.copyfile(source/'manifest.json',B/'sources/official_manifest.json')
    state=dict(status='loading_official_engine',pid=os.getpid(),created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),trials=[])
    def save():
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();p=B/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(B/'status.json')
    save();log=(B/'gpu.csv').open('x')
    sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem','--format=csv','-l','1'],stdout=log,stderr=subprocess.DEVNULL,env=dict(os.environ,TZ='UTC'));state['sampler_pid']=sampler.pid
    try:
        engine=WorldEngine(str(A/'dit'),quant=None,device='cuda',dtype=torch.bfloat16,
            model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),'auto_aspect_ratio':False})
        img=Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512),Image.Resampling.BILINEAR)
        seed=torch.from_numpy(np.array(img)).unsqueeze(0).repeat(4,1,1,1)
        state.update(gpu=torch.cuda.get_device_name(),torch=torch.__version__,patched_model_parameter_elements=sum(p.numel() for p in engine.model.parameters()),status='running_official_native_g0');save()
        for trial in range(3):
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            engine.reset();torch.manual_seed(464);torch.cuda.manual_seed_all(464)
            g0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
            state.update(active_trial=trial,active_action=0,phase='seed_commit_initial_compile');save()
            torch.compiler.cudagraph_mark_step_begin()
            engine.append_frame(seed)
            torch.cuda.synchronize();anchor=dict(perf_ns=time.perf_counter_ns(),unix_ns=time.time_ns())
            rows=[];captured=[]
            for i in range(1,185):
                state['phase']='generate_controls'
                torch.compiler.cudagraph_mark_step_begin()
                rng0=torch.cuda.get_rng_state()
                t0=time.perf_counter_ns()
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                inputs=engine.prep_inputs(x,control(i))
                clean=engine._denoise_pass(x,inputs,engine.kv_cache).clone()
                rgb=engine.vae.decode(clean.squeeze(1))
                cpu=rgb.detach().cpu();th=time.perf_counter_ns()
                engine._cache_pass(clean,inputs,engine.kv_cache)
                torch.cuda.synchronize();te=time.perf_counter_ns()
                assert tuple(cpu.shape)==(4,512,1024,3) and cpu.dtype==torch.uint8,(cpu.shape,cpu.dtype)
                rows.append(dict(index=i,start_ns=t0,host_ns=th,end_ns=te,generation_host_ms=(th-t0)/1e6,maintenance_ms=(te-th)/1e6,cycle_ms=(te-t0)/1e6))
                captured.append((cpu,rng0,torch.cuda.get_rng_state()))
                if i%16==0:state.update(active_action=i,last_cycle_ms=rows[-1]['cycle_ms']);save()
            peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
            for row,(cpu,rng0,rng1) in zip(rows,captured):row.update(rgb_sha256=sha_tensor(cpu),rng_before=sha_tensor(rng0),rng_after=sha_tensor(rng1))
            kv=[dict(name=name,shape=list(buf.shape),dtype=str(buf.dtype),sha256=sha_tensor(buf),bytes=buf.numel()*buf.element_size()) for name,buf in engine.kv_cache.named_buffers()]
            tail=rows[136:]
            result=dict(trial=trial,clock_anchor=anchor,new_graphs=int(torch._dynamo.utils.counters['stats']['unique_graphs'])-g0,
                service_fps=float(4000/np.mean([r['cycle_ms'] for r in tail])),measured_loop_fps=len(tail)*4e9/(tail[-1]['end_ns']-tail[0]['start_ns']),
                generation_host_mean_ms=float(np.mean([r['generation_host_ms'] for r in tail])),generation_host_p95_ms=float(np.percentile([r['generation_host_ms'] for r in tail],95)),
                maintenance_mean_ms=float(np.mean([r['maintenance_ms'] for r in tail])),
                worst_host_gap_ms=max((b['host_ns']-a['host_ns'])/1e6 for a,b in zip(rows[135:],rows[136:])),
                peak_allocated_GiB=peak/2**30,peak_reserved_GiB=reserved/2**30,kv=kv,rows=rows)
            (B/f'trial{trial}.json').write_text(json.dumps(result,indent=2)+'\n');state['trials'].append({k:v for k,v in result.items() if k not in ['kv','rows']});save()
            if trial==2:
                picks=[136,140,144,148,154,158,162,166,170,174,178,184]
                board=Image.new('RGB',(1536,648),'#f1f1f1');draw=ImageDraw.Draw(board)
                for j,i in enumerate(picks):
                    rgb=captured[i-1][0][-1].numpy();x=(j%4)*384;y=(j//4)*216
                    board.paste(Image.fromarray(rgb).resize((384,192)),(x,y+24));draw.text((x+5,y+5),f'action {i}, W={137<=i<=148}, dx={control(i).mouse[0]}',fill='black')
                board.save(B/'inspection.jpg',quality=86)
                frames=torch.cat([c[0] for c in captured[135:]],dim=0).numpy()
                cmd=[str(R/'tools/flashdreams-ffmpeg-01/bin/ffmpeg'),'-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1024x512','-framerate','60','-i','pipe:0','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(B/'official_controls_60fps.mp4')]
                child=subprocess.Popen(cmd,stdin=subprocess.PIPE);child.communicate(frames.tobytes());assert child.returncode==0
            del captured,cpu,rgb,x,inputs,clean;gc.collect()
        a=json.loads((B/'trial1.json').read_text());b=json.loads((B/'trial2.json').read_text())
        state['warm_equal']={k:all(x[k]==y[k] for x,y in zip(a['rows'],b['rows'])) for k in ['rgb_sha256','rng_before','rng_after']};state['warm_equal']['final_KV_buffers']=a['kv']==b['kv']
        state['status']='completed_official_native_g0'
    except BaseException:
        state.update(status='failed',error=traceback.format_exc());raise
    finally:
        sampler.terminate();sampler.wait(timeout=10);log.close();state['sampler_pid']=None;save()


if __name__=='__main__':
    with torch.inference_mode():main()
