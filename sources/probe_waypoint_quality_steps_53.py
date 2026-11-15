"""One-variable quality diagnosis: ordinary FP8 three versus four Euler steps.

Replay actual ordinary49 controls from the same frozen four-step prefix.
This is an offline quality experiment, not a live performance replication.
"""
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
from world_engine import WorldEngine, CtrlInput
from waypoint_masked_pool_04 import MaskedVersionedPool
from waypoint_euler_subset_23 import EulerSubset23
from waypoint_compact_history_41 import install_before_first_frame
from probe_waypoint_consumer_deferral_19 import snapshot, restore, tree_signature
from probe_waypoint_official_g0_01 import sha_tensor
from probe_waypoint_confirmation_08 import canonical, sha, write, utc
from probe_waypoint_freshness_calendar_49 import maintain, conditioning

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
A=R/'resources/waypoint_local_realtime_01';B=R/'runs/waypoint_quality_steps_53'
PP=D/'Waypoint_Quality_Steps_53_protocol.json'


def artifact(p):return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))


def preflight():
    p=json.loads(PP.read_text())
    for name,h in p['sources'].items():assert sha(D/name)==h,name
    for x in p['external_sources']:assert sha(Path(x['path']))==x['sha256'],x['path']
    labels=json.loads((D/'Waypoint_Review_50_Resolved_01_summary.json').read_text())
    assert labels['status']=='resolved_all_four_unacceptable'
    assert p['order']==[[466,'three'],[466,'four'],[467,'four'],[467,'three']]
    assert p['frames']==[137,511] and p['capture_frames']==[271,495]
    for episode,spec in p['episodes'].items():
        old=json.loads(Path(spec['ordinary49']['path']).read_text())
        assert old['episode']==int(episode) and old['policy']=='ordinary'
        assert [x['index'] for x in old['rows']]==list(range(137,512))
        assert old['denoise_model_calls_per_block']==3
        assert old['prefix_state']==spec['prefix_state']
        assert all(x['input']['mouse_dx']==float(x['input']['mouse_dx']) for x in old['rows'])
    assert not (R/'runs/waypoint_freshness_repeat_52.launch.json').exists()
    return p


def main():
    p=preflight();B.mkdir(exist_ok=False);(B/'sources').mkdir()
    for n in [PP.name,*p['sources']]:shutil.copy2(D/n,B/'sources'/n)
    state=dict(status='loading',pid=os.getpid(),created_utc=utc(),protocol_sha256=sha(PP),runs=[],total_generated_blocks=0,live_performance_trial=False)
    def save(**kw):state.update(kw,updated_utc=utc());write(B/'status.json',state)
    save();sampler=log=None;rows=[];frames=[]
    try:
        log=(B/'gpu.csv').open('x');sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv','-l','1'],stdout=log,stderr=subprocess.DEVNULL)
        save(sampler_pid=sampler.pid)
        torch.manual_seed(464);torch.cuda.manual_seed_all(464)
        engine=WorldEngine(str(A/'dit'),quant='fp8w8a8',device='cuda',dtype=torch.bfloat16,
            model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),'auto_aspect_ratio':False,'inference_fps':60,'global_window':256})
        changes=install_before_first_frame(engine)
        assert len(changes)==6 and all(x['num_buckets']==32 for x in changes)
        resolved=OmegaConf.to_container(engine.model_cfg,resolve=True)
        original=json.loads((R/'runs/waypoint_freshness_calendar_49/resolved_config.json').read_text())
        assert resolved==original and engine.ts_mult==1
        assert sum(l.kv.numel()*l.kv.element_size() for l in engine.kv_cache.layers)==1008*2**20
        write(B/'resolved_config.json',resolved)
        adapter=EulerSubset23(engine);cond=conditioning(engine)
        oldruntime=json.loads((R/'runs/waypoint_freshness_calendar_49/runtime.json').read_text())
        write(B/'runtime.json',dict(torch_version=str(torch.__version__),conditioning=cond,conditioning_matches49=cond==oldruntime['conditioning'],compaction=changes))
        im=Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512),Image.Resampling.BILINEAR)
        seed=torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4,1,1,1)
        for mode in ['four','three']:
            adapter.select(mode);pool=MaskedVersionedPool(engine);pool.reset()
            torch.manual_seed(464);torch.cuda.manual_seed_all(464)
            save(status='warming',mode=mode)
            torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);pool.note_native(0)
            for i in range(1,12):
                torch.compiler.cudagraph_mark_step_begin()
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
                ctx=engine.prep_inputs(x,CtrlInput(button={87} if i%2 else set(),mouse=(1. if i%2 else -1.,0.)))
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone();rgb=engine.vae.decode(clean.squeeze(1)).cpu()
                maintain(engine,pool,'native_P8',clean,ctx,i)
                assert torch.isfinite(clean).all().item();state['total_generated_blocks']+=1
            torch.cuda.synchronize();del x,ctx,clean,rgb,pool
            assert conditioning(engine)==cond
        pairs={}
        for ordinal,(episode,mode) in enumerate(p['order']):
            spec=p['episodes'][str(episode)];prior=json.loads(Path(spec['ordinary49']['path']).read_text())
            old43=json.loads(Path(spec['source43']['path']).read_text())
            adapter.select('four');pool=MaskedVersionedPool(engine);pool.reset()
            savedfile=torch.load(spec['prefix_state']['path'],map_location='cpu',weights_only=True,mmap=True)
            saved=savedfile['snapshot'];sig=tree_signature(saved)
            assert sig==old43['prefix_state_signature'] and int(saved['frame_ts'].item())==137
            restore(engine,pool,saved);assert tree_signature(snapshot(engine,pool))==sig
            assert canonical(engine.kv_cache)==old43['prefix_KV']
            del saved,savedfile;gc.collect();torch.cuda.empty_cache()
            adapter.select(mode);assert conditioning(engine)==cond
            rows=[];frames=[];graph0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
            save(status='running_quality53',ordinal=ordinal,episode=episode,mode=mode,frame=136)
            for old in prior['rows']:
                i=old['index'];inp=old['input'];torch.compiler.cudagraph_mark_step_begin()
                rng0=sha_tensor(torch.cuda.get_rng_state())
                x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype);noise_hash=sha_tensor(x)
                ctx=engine.prep_inputs(x,CtrlInput(button=set(inp['buttons']),mouse=(float(inp['mouse_dx']),0.)))
                clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone()
                rgb=engine.vae.decode(clean.squeeze(1)).cpu()
                m=maintain(engine,pool,'native_P8',clean,ctx,i)
                assert torch.isfinite(clean).all().item()
                assert tuple(rgb.shape)==(4,512,1024,3) and rgb.dtype==torch.uint8
                assert int(ctx['frame_idx'].item())==int(ctx['frame_timestamp'].item())==i
                assert ctx['button'].cpu().flatten().nonzero().flatten().tolist()==inp['buttons']
                assert ctx['mouse'].cpu().flatten().tolist()==[inp['mouse_dx'],0.]
                row=dict(index=i,input={k:inp[k] for k in ['buttons','mouse_dx']},noise_sha256=noise_hash,rng_before=rng0,
                    rng_after=sha_tensor(torch.cuda.get_rng_state()),rgb_sha256=sha_tensor(rgb),latent_sha256=sha_tensor(clean),clean_groups=m['parts'])
                rows.append(row)
                if p['capture_frames'][0]<=i<=p['capture_frames'][1]:frames.append(rgb)
                state['total_generated_blocks']+=1
                if i%32==0:save(frame=i)
            assert len(rows)==375 and len(frames)==225 and sum(x['clean_groups'] for x in rows)==184
            assert pool.task is None and pool.sequence==0 and conditioning(engine)==cond
            assert all(torch.isfinite(l.kv).all().item() for l in engine.kv_cache.layers)
            noise_rows=[{k:r[k] for k in ['index','input','noise_sha256','rng_before','rng_after']} for r in rows]
            if episode in pairs:assert noise_rows==pairs[episode],('Paired inputs/noise differ',episode)
            else:pairs[episode]=noise_rows
            new_graphs=int(torch._dynamo.utils.counters['stats']['unique_graphs'])-graph0
            raw=B/f'run{ordinal}_episode{episode}_{mode}_frames.pt';torch.save(frames,raw)
            comparison=dict(rgb_equal=sum(x['rgb_sha256']==y['rgb_sha256'] for x,y in zip(rows,prior['rows'],strict=True)),
                rng_equal=sum(x['rng_before']==y['rng_before'] and x['rng_after']==y['rng_after'] for x,y in zip(rows,prior['rows'],strict=True)),total=375)
            run=dict(ordinal=ordinal,episode=episode,mode=mode,rows=rows,raw_frames=artifact(raw),protocol_sha256=sha(PP),
                prefix_state=spec['prefix_state'],prefix_signature=sig,effective_sigmas=engine.scheduler_sigmas.float().tolist(),
                new_graphs=new_graphs,capture_frames=p['capture_frames'],complete_groups=184,private_tasks_created=0,
                matched_pair_inputs_noise=True,comparison49= comparison,comparison49_scope='Cross-process output match reported; not a human quality gate',
                live_performance_trial=False,final_KV=canonical(engine.kv_cache),final_KV_finite=True)
            write(B/f'run{ordinal}.json',run)
            state['runs'].append({k:v for k,v in run.items() if k not in ['rows','prefix_signature','final_KV']});save(frame=511)
            del run,rows,frames,row,rgb,clean,x,ctx,pool;rows=[];frames=[];gc.collect()
        adapter.select('four');save(status='completed_quality53',paired_controls_and_noise_verified=True,sampler_pid=None)
    except BaseException:
        save(status='failed',error=traceback.format_exc())
        if rows:write(B/'failed_partial_rows.json',rows)
        raise
    finally:
        if sampler is not None:sampler.terminate();sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    if '--preflight' in sys.argv:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
        p=preflight();print(json.dumps(dict(status='passed_quality53_CPU_preflight',protocol_sha256=sha(PP),source_count=len(p['sources']),CUDA_initialized=torch.cuda.is_initialized())))
    else:
        with torch.inference_mode():main()
