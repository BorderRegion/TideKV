"""Balanced ordinary calendar versus liveness ROB; complete P8 work and fixed clocks."""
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
from waypoint_freshness_calendar_49 import target_ns, release_ns, OneBatchPublisher, expected_parts
from waypoint_liveness_pool_48 import LivenessProgressivePool, maintain48
from waypoint_review50_gate_52 import read_review50
from waypoint_euler_subset_23 import EulerSubset23
from waypoint_compact_history_41 import install_before_first_frame

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'
A=R/'resources/waypoint_local_realtime_01'
B=R/'runs/waypoint_freshness_repeat_52'
PROTOCOL_SHA='74e266713d1c05cd884999077f8f19e7415d9d548a7e3dc7a6bded17f11ebe1b'
CONFIG_SHA='5f335e4a0e12aa0c99691214ff509fac69449087ae12c5d2073272de96815feb'
SOURCES=[x['name'] for x in json.loads((D/'Waypoint_Freshness_Repeat_52_preparation.json').read_text())['files']]


def maintain(engine, pool, arm, clean, ctx, i):
    if arm == 'liveness_P8':
        m=maintain48(engine,pool,clean,ctx,i)
        return dict(kind='liveness',parts=m['clean_units'],started=m['started'],completed=m['completed'])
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


def main():
    assert sha(D/'Waypoint_Freshness_Repeat_52_protocol.json')==PROTOCOL_SHA
    protocol=json.loads((D/'Waypoint_Freshness_Repeat_52_protocol.json').read_text())
    assert sha(D/'Waypoint_Freshness_Repeat_52_CPU_audit.json') == protocol['CPU_contract_sha256']
    assert sha(D/'waypoint_freshness_calendar_49.py') == protocol['scheduler_sha256']
    preparation=json.loads((D/'Waypoint_Freshness_Repeat_52_preparation.json').read_text())
    for item in preparation['files']:
        assert sha(D/item['name'])==item['sha256'],item['name']
    review=read_review50(D)
    launch=json.loads((R/'runs/waypoint_freshness_repeat_52.launch.json').read_text())
    assert review['acceptance_sha256']==launch['review50_acceptance_sha256']
    B.mkdir(exist_ok=False);(B/'sources').mkdir()
    write(B/'review50_acceptance_at_launch.json',review)
    state=dict(status='preflight',pid=os.getpid(),proc_start_ticks=Path('/proc/self/stat').read_text().split(') ',1)[1].split()[19],created_utc=utc(),runs=[],method='ordinary_calendar_vs_liveness_ROB')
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
        check=subprocess.run([os.sys.executable,str(B/'sources/check_waypoint_freshness_repeat_52.py')],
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
        qualified=protocol['qualification_parent']
        assert sha(Path(qualified['path']))==qualified['sha256']
        saved47=torch.load(qualified['path'],map_location='cpu',weights_only=True,mmap=True)
        adapter.select('three');pool=LivenessProgressivePool(engine)
        restore(engine,pool,saved47['before_generation'])
        for i in range(256,261):
            torch.compiler.cudagraph_mark_step_begin()
            x=torch.randn(engine.frm_shape,device=engine.device,dtype=engine.dtype)
            ctx=engine.prep_inputs(x,CtrlInput(button=set() if i==256 else {87},mouse=(0. if i==256 else 1.,0.)))
            clean=engine._denoise_pass(x,ctx,engine.kv_cache).clone()
            rgb=engine.vae.decode(clean.squeeze(1)).cpu()
            maintain(engine,pool,'liveness_P8',clean,ctx,i)
        torch.cuda.synchronize();assert pool.task is None
        del saved47,pool,x,ctx,clean,rgb;gc.collect()
        oldroot=R/'runs/waypoint_compact_history_43'
        oldruns={episode:json.loads((oldroot/f'run{ordinal}.json').read_text()) for ordinal,episode in enumerate((466,467))}
        for ordinal,(episode,policy) in enumerate(protocol['order']):
            adapter.select('four')
            save(status='running_repeat52',ordinal=ordinal,episode=episode,policy=policy,phase='restore_prefix',action=0)
            arm='native_P8' if policy=='ordinary' else 'liveness_P8'
            pool=MaskedVersionedPool(engine) if policy=='ordinary' else LivenessProgressivePool(engine)
            pool.reset()
            old=oldruns[episode]
            prefix_artifact=old['prefix_state']
            prefix_path=Path(prefix_artifact['path'])
            assert sha(prefix_path)==prefix_artifact['sha256']
            saved_file=torch.load(prefix_path,map_location='cpu',weights_only=True,mmap=True)
            saved=saved_file['snapshot']
            saved_signature=tree_signature(saved)
            assert saved_signature==old['prefix_state_signature']
            assert int(saved['frame_ts'].item())==137 and saved['pool']['latest']==136
            tpre=time.perf_counter_ns()
            restore(engine,pool,saved)
            # Exact same-process restore before each policy, outside timing.
            restored=snapshot(engine,pool)
            assert tree_signature(restored)==saved_signature
            del restored
            prefix_KV=canonical(engine.kv_cache)
            assert prefix_KV==old['prefix_KV']
            prefix=old['prefix']
            prefill_seconds=(time.perf_counter_ns()-tpre)/1e9
            del saved,saved_file;gc.collect();torch.cuda.empty_cache()
            adapter.select('three')
            assert conditioning(engine)==cond_reference and engine.ts_mult==1
            effective_sigmas=engine.scheduler_sigmas.float().tolist()
            assert effective_sigmas==[1.,.75,.30078125,0.]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            graph0=int(torch._dynamo.utils.counters['stats']['unique_graphs'])
            save(phase='ordinary_repeat52_independent_inputs')
            publisher=OneBatchPublisher()
            rows=[];captured=[];contexts=[];history_checks=[];active_rows=rows;active_frames=captured
            anchor=dict(perf_ns=time.perf_counter_ns(),unix_ns=time.time_ns())
            source=ProcessControls(episode)
            end_target=source.origin_ns+25*10**9
            while True:
                target=target_ns(source.origin_ns,len(rows),policy)
                if len(rows)>=375 and source.done.is_set() and not source.has_pending():break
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
                decoded=engine.vae.decode(clean.squeeze(1))
                output_wait_start=time.perf_counter_ns()
                publisher.wait_empty()
                output_wait_end=time.perf_counter_ns()
                rgb=decoded.cpu()
                del decoded
                host=time.perf_counter_ns()
                publication=publisher.submit(i,rgb,host,release_ns(source.origin_ns,len(rows)))
                submitted=time.perf_counter_ns()
                m=maintain(engine,pool,arm,clean,ctx,i)
                torch.cuda.synchronize();maintenance_end=time.perf_counter_ns()
                captured.append((rgb,rng0,torch.cuda.get_rng_state(),finite))
                row=dict(index=i,input=inp,frames=4,host_ns=host,publication=publication,
                    publisher_submit_end_ns=submitted,output_wait_start_ns=output_wait_start,output_wait_end_ns=output_wait_end,maintenance_end_ns=maintenance_end,maintenance=m,
                    scheduled_admission_ns=target,wait_start_ns=before_wait,wait_end_ns=wait_end,
                    generation_host_ms=(host-inp['admitted_ns'])/1e6,
                    generation_total_host_ms=(host-wait_end)/1e6,maintenance_ms=(maintenance_end-host)/1e6,
                    scheduler_wait_ms=(wait_end-before_wait)/1e6,admission_lateness_ms=(inp['admitted_ns']-target)/1e6)
                rows.append(row)
                end=time.perf_counter_ns()
                row.update(end_ns=end,active_cycle_ms=(end-wait_end)/1e6,bookkeeping_ms=(end-maintenance_end)/1e6)
                if i==256:history_checks.append(history_audit(engine,i))
            publication_records=publisher.finish()
            assert len(publication_records)==len(rows)
            measured_end=time.perf_counter_ns()
            events=source.finish()
            peaks=dict(peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            new_graphs=int(torch._dynamo.utils.counters['stats']['unique_graphs'])-graph0
            save(phase='post_timing_audit',action=rows[-1]['index'])
            assert 375<=len(rows)<=405
            assert len(history_checks)==1 and history_checks[0]['frame']==256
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
            adapter.verify()
            assert conditioning(engine)==cond_reference
            raw_path=B/f'run{ordinal}_episode{episode}_{policy}_frames.pt'
            torch.save([cap[0] for cap in captured],raw_path)
            run=dict(ordinal=ordinal,episode=episode,policy=policy,publisher_peak_pending=publisher.peak_pending,
                     publication_count=len(publication_records),publication_trace_endpoint=True,effective_sigmas=effective_sigmas,
                     denoise_model_calls_per_block=3,cached_conditioning_unchanged=True,
                     conditioning_sha256=digest(conditioning(engine)),
                     raw_frames=artifact(raw_path),prefix_state=prefix_artifact,
                     prefix_state_signature=saved_signature,prefix_state_sha256=digest(saved_signature),
                     arm=arm,history_checks=history_checks,global_window=256,protocol_sha256=PROTOCOL_SHA,model_fps=60,ts_mult=1,
                     source_pid=source.process.pid,consumer_pid=os.getpid(),source_metadata=source.source_metadata,
                     origin_ns=source.origin_ns,clock_anchor=anchor,prefix=prefix,prefix_KV=prefix_KV,rows=rows,events=events,
                     quant='fp8w8a8',finite_latent_checks=len(rows),final_KV_finite=True,
                     emission_intervals=source.emission_intervals,input_audit=input_audit,
                     new_live_graphs=new_graphs,tasks_drained=pool.task is None,private_tasks_created=pool.sequence,
                     pool_events=list(pool.events),max_owned_bytes=pool.max_owned_bytes,max_scratch_bytes=pool.max_scratch_bytes,
                     elided_tail_scratch_bytes=getattr(pool,'elided_tail_scratch_bytes',0),
                     dead_tail_advances=getattr(pool,'dead_tail_advances',0),
                     prefill_seconds=prefill_seconds,measured_wall_seconds=(measured_end-source.origin_ns)/1e9,measured_end_ns=measured_end,
                     drain_after_producer_ms=max(0,measured_end-end_target)/1e6,
                     final_KV=canonical(engine.kv_cache),final_frame_ts=int(engine.frame_ts.item()),**peaks)
            write(B/f'run{ordinal}.json',run)
            assert new_graphs==0,('Live compilation',ordinal,new_graphs)
            assert run['tasks_drained'] and run['source_pid']!=run['consumer_pid']
            parents=sum(r['index']%8==0 for r in rows)
            assert sum(r['maintenance']['parts'] for r in rows)==parents*4
            assert run['private_tasks_created']==(0 if policy=='ordinary' else parents)
            if policy=='rob':
                assert run['dead_tail_advances']==parents*4
                assert run['elided_tail_scratch_bytes']==parents*48*2**20
                assert [(e['parent'],e['at'],e['part']) for e in pool.events]==[(p,p+k,k) for p in range(144,rows[-1]['index']+1,8) for k in range(4)]
            state['runs'].append({k:v for k,v in run.items() if k not in ['rows','events','emission_intervals','prefix','prefix_KV','final_KV','prefix_state_signature']});save()
            del rows,events,captured,contexts,row,cap,cc,run,rgb,clean,x,ctx,rng0,pool,source
            active_rows=None;active_frames=None;source=None;publisher=None;gc.collect()
        adapter.select('four')
        assert conditioning(engine)==cond_reference
        save(status='completed_repeat52',cached_conditioning_unchanged=True,fourstep_schedule_restored=True,measurement_qualification=True)
    except BaseException:
        state.update(status='failed',error=traceback.format_exc(),measurement_qualification=False)
        if active_rows is not None:write(B/'failed_partial_rows.json',active_rows)
        if active_frames is not None:torch.save([cap[0] for cap in active_frames],B/'failed_partial_frames.pt')
        if source is not None:
            try:write(B/'failed_partial_inputs.json',source.finish(abort=True))
            except BaseException:state['source_cleanup_error']=traceback.format_exc()
        raise
    finally:
        if publisher is not None:
            try:publisher.finish()
            except BaseException:state['publisher_cleanup_error']=traceback.format_exc()
        if sampler is not None:sampler.terminate();sampler.wait(timeout=10)
        if log is not None:log.close()
        save(sampler_pid=None)


if __name__=='__main__':
    with torch.inference_mode():main()
