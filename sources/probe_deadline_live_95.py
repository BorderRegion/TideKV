"""Finite early-publication and shared deadline-gate comparison.

Default, TF, optimized row undo and retry-readset protection are explicit.
Only delivered inputs may cause cancellation; at most one retry per chunk.
All controls publish accepted CPU RGB before clean enqueue. Deadline costs are
heuristics from observed computation, not user-input predictions or guarantees.
Common input sampling occurs after previous clean work or recovery completes.
"""
import argparse
import contextlib
import dataclasses
import faulthandler
import gc
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time
import traceback
import numpy as np
import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from triton import knobs
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_bucketed_forcing_95 import BucketedForcing
from lingbot_frozen_attention_95 import install as install_frozen_attention
from lingbot_fresh_row_control_95 import FreshRowCheckpoint
from lingbot_retry_position_95 import NativePositionRetryCheckpoint,RetainedRollRegistry
from lingbot_kv_journal_01 import JournalRegistry
from lingbot_deadline_policy_95 import choose, PublicationFence
from lingbot_timed_input_01 import TimedPoseInputs,readiness_responses
import probe_lingbot_short_chunk_01 as base


def percentiles(values):
    return {name:float(np.percentile(values,p)) if len(values) else None
            for name,p in [('p50',50),('p95',95),('max',100)]}


class Live(base.ShortChunk):
    def rollout(self,trial,kind,text,conditioning,image):
        if trial:return base.state['runs'][0]
        torch.set_num_threads(1)
        assert self._pipeline.diffusion_model.transformer.config.reference_noise_steps==192
        network=self._pipeline.diffusion_model.transformer.network
        network=getattr(network,'_orig_mod',network)
        assert all(b.self_attn.attention_backend=='sage' and b.self_attn.use_tma for b in network.blocks)
        assert len(self._pipeline.diffusion_model.scheduler.denoising_step_list)==4
        self.warm_reference=None
        for rnd,order in enumerate(PROTOCOL['round_orders']):
            for arm in order:
                base.state.update(active_round=rnd,active_arm=arm);base.save()
                row=self.one(rnd,arm,text,conditioning,image)
                base.state['runs'].append(row);base.save()
                gc.collect();torch.cuda.empty_cache()
            if rnd==0:
                protected=[r for r in base.state['runs'] if PROTOCOL['arm_config'][r['arm']]['protection']!='none']
                assert all(r.get('warmup_exact_to_TF') and len(r['warmup_rejections'])==6 for r in protected)
                base.state['protected_warmup_qualification_passed']=True
                self.warm_reference_rgb=self.warm_reference_latents=None
                base.save()
        return base.state['runs'][0]

    def one(self,rnd,arm,text,conditioning,image):
        pipe=self._pipeline;model=pipe.diffusion_model;spec=PROTOCOL['arm_config'][arm]
        torch.manual_seed(20261108);model._rng=None
        pipe.text_encoder=base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
        cache=pipe.initialize_cache(text=[conditioning.prompt],image=image)
        method=None
        if spec['sampler']=='TF':
            method=BucketedForcing(model.transformer,model.scheduler,mode='paper')
            method.threshold_red=THRESHOLDS['red']['threshold']
            method.threshold_stability=THRESHOLDS['stability']['threshold']
            method.collect_score_summary=False
        row=dict(round=rnd,arm=arm,chunks=[],attempts=[],warmup_rejections=[],
                 quality_accepted=False,actual_display_measured=False,
                 rng_before=base.tensor_sha(model.rng.get_state()),
                 endpoint='Accepted CPU RGB callback before P1clean enqueue; irrevocable publication fence; final clean drained separately.')
        videos=[];warm_latents=[];event_records=[];source=None;previous_clean=None
        graph_before=counters['stats']['unique_graphs'];jit_before=JIT['count']
        attention_before=[d.counters() for d in DISPATCHES]
        timeline=tuple(tuple(v) for v in PROTOCOL['timeline'])
        clean_samples=[]
        previous_clean_started_ns=None
        calibration=PROTOCOL['cost_calibration'][spec['protection']]
        def publish_accepted(cpu,chunk):
            # The callback owns the accepted CPU buffer before maintenance is enqueued.
            chunk['released_ns']=time.monotonic_ns()
            row['chunks'].append(chunk)
            videos.append(cpu)
            return chunk['released_ns']
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        registry=None
        def checkpoint(index):
            if spec['protection']=='none' or index<18:return None
            if spec['protection']=='evicted_row_undo':return FreshRowCheckpoint(pipe,cache,method,index,registry)
            return NativePositionRetryCheckpoint(pipe,cache,method,index)
        def camera(index,yaw):
            count=pipe.get_num_output_frames(index)
            pose=torch.eye(4,device='cuda').repeat(count,1,1)
            pose[...,0,0]=math.cos(yaw);pose[...,0,2]=math.sin(yaw)
            pose[...,2,0]=-math.sin(yaw);pose[...,2,2]=math.cos(yaw)
            return base.CamCtrlInput(poses=pose,world_scale=1.,
                intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))
        def policy():
            return dict(method.rows[-1]) if method else dict(active_tokens=[1560]*4,
                executed_tokens=[1560]*4,mean_steps=4.,mean_executed_steps=4.)
        def owned(cp):
            return dict(private_KV_copy_bytes=cp.private_KV_copy_bytes,
                auxiliary_snapshot_bytes=cp.auxiliary_snapshot_bytes,
                rng_snapshot_CPU_bytes=cp.rng_snapshot_bytes) if cp else dict(
                    private_KV_copy_bytes=0,auxiliary_snapshot_bytes=0,rng_snapshot_CPU_bytes=0)
        try:
            with contextlib.ExitStack() as stack:
                if method:stack.enter_context(method.install())
                if spec['protection']=='evicted_row_undo':registry=stack.enter_context(JournalRegistry())
                elif spec['protection']=='retry_readset':stack.enter_context(RetainedRollRegistry())
                for index in range(PROTOCOL['max_blocks']):
                    assert index==len(row['chunks'])
                    if previous_clean is not None:
                        previous_clean.synchronize()
                        clean_observed_ns=time.monotonic_ns()
                        row['chunks'][-1]['clean_wait_observed_ns']=clean_observed_ns
                        if previous_clean_started_ns is not None and index>=50:
                            clean_samples.append((clean_observed_ns-previous_clean_started_ns)/1e6)
                            clean_samples=clean_samples[-16:]
                    if index<PROTOCOL['warmup_chunks'] and index%8==0:
                        base.state['warmup_index']=index;base.save()
                    if rnd==0 and spec['protection']!='none' and index in {18,19,23}:
                        for rejection in range(2):
                            cp=checkpoint(index)
                            rejected=pipe.generate(index,cache,input=camera(index,.1+.03*rejection))
                            rejected_cpu=rejected.cpu()
                            cp.abort(poison_dead_tail=True)
                            row['warmup_rejections'].append(dict(index=index,**owned(cp)))
                            del rejected,rejected_cpu,cp
                        torch.cuda.synchronize()
                    if index==PROTOCOL['warmup_chunks']:
                        if rnd==0 and method:
                            warm=[dict(RGB=base.tensor_sha(v),latent=base.tensor_sha(l),policy=c['policy'])
                                  for c,v,l in zip(row['chunks'],videos,warm_latents,strict=True)]
                            if arm=='external_tf':
                                self.warm_reference=warm
                                self.warm_reference_rgb=list(videos)
                                self.warm_reference_latents=list(warm_latents)
                            else:
                                assert self.warm_reference is not None
                                row['warmup_exact_to_TF']=warm==self.warm_reference
                                if not row['warmup_exact_to_TF']:
                                    base.state['failed_warmup_arm']=arm
                                    base.state['failed_warmup_comparison']=[i for i,(a,b) in enumerate(zip(warm,self.warm_reference)) if a!=b]
                                    first=base.state['failed_warmup_comparison'][0]
                                    path=base.OUT/(arm+'_warmup_mismatch_remote_only.pt')
                                    torch.save(dict(index=first,reference_RGB=self.warm_reference_rgb[first],
                                        observed_RGB=videos[first],reference_latent=self.warm_reference_latents[first],
                                        observed_latent=warm_latents[first],reference= self.warm_reference[first],
                                        observed=warm[first]),path)
                                    base.state['failed_warmup_artifact_remote_only']=str(path)
                                    base.save();raise RuntimeError('Protected warmup differs from same-processTF: '+arm)
                        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                        row['allocated_at_window_start']=torch.cuda.memory_allocated()
                        window_graph=counters['stats']['unique_graphs'];window_jit=JIT['count']
                        window_jit_event=len(JIT['events_ns'])
                        window_attention=[d.counters() for d in DISPATCHES]
                        source=TimedPoseInputs(timeline).start();row['input_origin_ns']=source.started_ns
                    held=source.sample() if source else None
                    started=time.monotonic_ns();attempt=0
                    while True:
                        attempt_started_ns=time.monotonic_ns()
                        ev={}
                        def stamp(name):
                            if source:
                                event=torch.cuda.Event(enable_timing=True);event.record();ev[name]=event
                        stamp('begin')
                        current_camera=camera(index,held['yaw_radians'] if held else 0.)
                        stamp('input_ready')
                        snapshot_start=time.monotonic_ns();cp=checkpoint(index)
                        snapshot_end=time.monotonic_ns();stamp('protected')
                        fence=PublicationFence(cp)
                        video=pipe.generate(index,cache,input=current_camera);stamp('generated')
                        cpu=video.cpu();cpu_ready=time.monotonic_ns();stamp('copied')
                        draft_policy=policy()
                        latest=source.sample() if source else None
                        decision_now_ns=time.monotonic_ns()
                        decision=(choose(mode=spec['policy'],attempt=attempt,
                            current_input_id=held['input_id'],latest_input_id=latest['input_id'],
                            arrived_ns=latest['arrived_ns'],now_ns=decision_now_ns,
                            deadline_ms=PROTOCOL['response_budget_ms'],
                            current_attempt_ms=(cpu_ready-attempt_started_ns)/1e6,
                            clean_ms=statistics.median(clean_samples) if clean_samples else calibration['initial_clean_ms'],
                            recovery_ms=calibration['recovery_ms'],
                            retained_roll_saving_ms=calibration['retained_roll_saving_ms'])
                            if source else dict(reject=False,reason='warmup'))
                        reject=decision['reject']
                        entry=dict(index=index,attempt=attempt,input=held,cpu_ready_ns=cpu_ready,
                            rejected=reject,policy=draft_policy,decision=decision,decision_observed_ns=decision_now_ns,observed_latest_input=latest,attempt_started_ns=attempt_started_ns,**owned(cp),
                            snapshot_enqueue_host_ms=(snapshot_end-snapshot_start)/1e6)
                        if reject:
                            assert cp is not None
                            fence.abort();stamp('recovered')
                            ev['recovered'].synchronize()
                            entry.update(observed_new_input=latest,recovery_finished_ns=time.monotonic_ns(),
                                recovery_KV_copy_payload_bytes=getattr(cp,'recovery_KV_copy_bytes',0))
                            row['attempts'].append(entry);event_records.append((entry,ev))
                            del video,cpu,cp,current_camera,fence
                            held=source.sample();attempt+=1
                            continue
                        chunk=dict(index=index,frames=pipe.get_num_output_frames(index),started_ns=started,
                            cpu_ready_ns=cpu_ready,input=held,policy=draft_policy,
                            attempts=attempt+1,newer_input_present_at_accept=(latest['input_id']!=held['input_id']) if latest else False)
                        fence.publish()
                        released=publish_accepted(cpu,chunk)
                        previous_clean_started_ns=time.monotonic_ns()
                        chunk['clean_enqueue_started_ns']=previous_clean_started_ns
                        pipe.finalize(index,cache)
                        fence.retire_after_clean_enqueue()
                        chunk['clean_enqueue_finished_ns']=time.monotonic_ns()
                        chunk['publication_fence_retired']=fence.state=='retired'
                        previous_clean=torch.cuda.Event();previous_clean.record();stamp('clean_done')
                        if rnd==0 and index<PROTOCOL['warmup_chunks'] and method:
                            warm_latents.append(method.last_clean.detach().cpu())
                        if source:
                            row['attempts'].append(entry);event_records.append((entry,ev))
                        del video,cpu,cp,current_camera,fence
                        break
                    if source and released-source.started_ns>=int(PROTOCOL['window_seconds']*1e9):break
                else:raise RuntimeError('Exhausted actual reference noise bank before fixed-window boundary')
                torch.cuda.synchronize();row['drained_ns']=time.monotonic_ns()
                row['window_new_torch_graphs']=counters['stats']['unique_graphs']-window_graph
                row['window_new_triton_kernels']=JIT['count']-window_jit
                row['window_jit_load_ms']=[(n-source.started_ns)/1e6 for n in JIT['events_ns'][window_jit_event:]]
                row['window_attention_delta']=[{k:d.counters()[k]-before[k] for k in before}
                    for d,before in zip(DISPATCHES,window_attention)]
                for entry,ev in event_records:
                    intervals={}
                    for name,left,right in [('input','begin','input_ready'),('snapshot','input_ready','protected'),
                        ('generation','protected','generated'),('copy_wait','generated','copied'),
                        ('recovery','copied','recovered'),('maintenance','copied','clean_done')]:
                        if left in ev and right in ev:intervals[name]=ev[left].elapsed_time(ev[right])
                    entry['stream_interval_ms']=intervals
        except BaseException:
            base.state['partial_failed_run']=row
            raise
        finally:
            if source:row['input_events']=source.close()
        assert len(row['input_events'])==len(timeline)
        row.update(rng_after=base.tensor_sha(model.rng.get_state()),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            total_new_torch_graphs=counters['stats']['unique_graphs']-graph_before,
            total_new_triton_kernels=JIT['count']-jit_before,
            attention_dispatch_delta=[{k:d.counters()[k]-before[k] for k in before}
                for d,before in zip(DISPATCHES,attention_before)])
        row['timing_eligible']=(rnd>0 and row['window_new_torch_graphs']==0 and
            row['window_new_triton_kernels']==0 and all(d['forbidden_bench_calls']==0 for d in row['window_attention_delta']))
        start=row['input_origin_ns'];end=start+int(PROTOCOL['window_seconds']*1e9)
        window=[c for c in row['chunks'] if c['input'] is not None and c['released_ns']<=end]
        all_live=[c for c in row['chunks'] if c['input'] is not None]
        row['service_fps']=sum(c['frames'] for c in window)/PROTOCOL['window_seconds']
        row['complete_cycle_fps']=sum(c['frames'] for c in all_live)/((row['drained_ns']-start)/1e9)
        row['release_gap_ms']=percentiles(np.diff([c['released_ns'] for c in window])/1e6)
        row['responses']=readiness_responses(row['input_events'],all_live,PROTOCOL['response_budget_ms'])
        row['response_misses']=sum(r['arrival_budget_exceeded'] for r in row['responses'])
        row['observed_cancellations']=sum(a['rejected'] for a in row['attempts'])
        row['model_calls_per_accepted_chunk']=sum(sum(n>0 for n in a['policy']['active_tokens'])
            for a in row['attempts'])/len(all_live)
        row['peak_private_snapshot_bytes']=max(a['private_KV_copy_bytes']+a['auxiliary_snapshot_bytes'] for a in row['attempts'])
        row['snapshot_KV_payload_bytes']=sum(a['private_KV_copy_bytes'] for a in row['attempts'])
        row['undo_KV_payload_bytes']=sum(a.get('recovery_KV_copy_payload_bytes',0) for a in row['attempts'])
        row['component_scope']='CUDA stream intervals include host enqueue gaps; not pure kernel time. Peak allocator begins after warmup. Rejected work and final clean drain included.'
        row['mean_carried_input_age_ms']=float(np.mean([(c['released_ns']-c['input']['arrived_ns'])/1e6 for c in window])) if window else None
        row['input_dispatch_lag_ms']=[(e['arrived_ns']-e['scheduled_ns'])/1e6 for e in row['input_events']]
        for chunk,cpu in zip(row['chunks'],videos,strict=True):
            assert torch.isfinite(cpu).all();chunk['sha256']=base.tensor_sha(cpu)
        if rnd==1:
            chosen=[v for c,v in zip(row['chunks'],videos,strict=True) if c['input'] is not None and c['released_ns']<=end]
            if chosen:
                folder=base.OUT/f'quality_{arm}';folder.mkdir()
                path=folder/'generated_order_30fps.mp4'
                base.write_video_tensor(torch.cat(chosen),path,fps=30,layout='tchw')
                row.update(quality_video=str(path),quality_video_presentation='Generated-frame order at30FPS, not wallclock playback or physical display.')
        return row


if __name__=='__main__':
    faulthandler.register(signal.SIGUSR1)
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--thresholds',type=Path,required=True)
    p.add_argument('--attention-profiles',type=Path,required=True);args=p.parse_args()
    PROTOCOL=json.loads(args.protocol.read_text());THRESHOLDS=json.loads(args.thresholds.read_text())
    assert PROTOCOL['max_blocks']==192 and THRESHOLDS['scene']=='00' and THRESHOLDS['held_out_scene']=='01'
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    DISPATCHES=install_frozen_attention(args.attention_profiles,query_bucket=128)
    JIT=dict(count=0,events_ns=[]);old_hook=knobs.runtime.jit_post_compile_hook
    def hook(*a,**kw):
        JIT['count']+=1;JIT['events_ns'].append(time.monotonic_ns())
        if old_hook:return old_hook(*a,**kw)
    knobs.runtime.jit_post_compile_hook=hook
    base.ARGS=argparse.Namespace(length=1,decoder='compiled',scene='01',blocks=192,
                                 warmup=PROTOCOL['warmup_chunks'],compare_native=False)
    original=base.config
    def config(a):return dataclasses.replace(original(a),decoder=TaehvVAEDecoderConfig(
        checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output;assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='running_deadline_live',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
        protocol=PROTOCOL,thresholds=THRESHOLDS,original_commit=base.COMMIT,quality_accepted=False,
        external_author_implementation=False,protocol_sha256=base.file_sha(args.protocol),
        attention_profiles_sha256=base.file_sha(args.attention_profiles),
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in [
            'probe_deadline_live_95.py','lingbot_deadline_policy_95.py','lingbot_fresh_retry_95.py','lingbot_fresh_row_control_95.py',
            'lingbot_retry_position_95.py','lingbot_candidate_checkpoint_01.py','lingbot_kv_journal_01.py',
            'lingbot_bucketed_forcing_95.py','lingbot_speculative_forcing_95.py','lingbot_frozen_attention_95.py',
            'lingbot_timed_input_01.py','probe_lingbot_short_chunk_01.py']})
    base.save();app=Live()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','192','--warmup-blocks',str(PROTOCOL['warmup_chunks']),'--no-ui','--seed','20261108'])
        base.state.update(status='completed_deadline_live',active_arm=None,active_round=None,rollouts=[],comparisons=[])
    except BaseException:base.state.update(status='failed',error=traceback.format_exc());raise
    finally:app.close();base.save()
