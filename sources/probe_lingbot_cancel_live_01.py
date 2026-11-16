"""Actual-arrival predecode cancellation versus ordinary and snapshot controls."""
import argparse
import contextlib
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import traceback
import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from archive_research_sources_01 import archive_loaded_sources
from lingbot_cancellable_control_01 import CancellableControl, CancelCandidate
from lingbot_closed_loop_control_01 import ClosedLoopControl
from lingbot_kv_restore_kernel_01 import optimized_restoration
from lingbot_timed_input_01 import TimedPoseInputs, DEFAULT_TIMELINE, readiness_responses
from lingbot_irregular_inputs_01 import timeline as irregular_timeline
import probe_lingbot_short_chunk_01 as base

OPTIONS=dict(recompile_limit=32,fail_on_recompile_limit_hit=True,suppress_errors=False)
MODES=['ordinary','snapshot_only','cancel_stale']
INPUT_SCHEDULE='periodic'


def arms(rnd):
    phases=([0.0] if rnd==0 else [0.0,.125,.25,.375]) if INPUT_SCHEDULE=='periodic' else ([0] if rnd==0 else [0,1,2,3])
    result=[(p,m,ph) for p in ['one_retain_p4','one_retain_p8'] for m in MODES for ph in phases]
    if rnd:random.Random(20261115+rnd).shuffle(result)
    return result


class Probe(base.ShortChunk):
    def rollout(self,trial,kind,text,conditioning,image):
        answers={}
        for ordinal,(policy,mode,phase) in enumerate(arms(trial)):
            base.state.update(active_round=trial,active_policy=policy,active_mode=mode,active_phase=phase);base.save()
            graphs=counters['stats']['unique_graphs']
            result=self.live_rollout(trial*100+ordinal,kind,text,conditioning,image,policy,mode,phase)
            result.update(round=trial,policy=policy,mode=mode,
                phase_offset_seconds=phase if INPUT_SCHEDULE=='periodic' else None,
                input_schedule=INPUT_SCHEDULE,trace_id=int(phase) if INPUT_SCHEDULE=='irregular' else None,
                newly_compiled_graphs=counters['stats']['unique_graphs']-graphs,timing_eligible=trial>0)
            if trial:assert result['newly_compiled_graphs']==0
            if base.state['policy_runs']:
                ref=base.state['policy_runs'][0]
                assert result['rng_before']==ref['rng_before'] and result['rng_after']==ref['rng_after']
                assert [c['sha256'] for c in result['chunks'][:18]]==[c['sha256'] for c in ref['chunks'][:18]]
            base.state['policy_runs'].append(result);base.save()
            answers[(policy,mode,phase)]=result
            gc.collect();torch.cuda.empty_cache()
        return answers[('one_retain_p4','ordinary',0.0)]

    def live_rollout(self,trial,kind,text,conditioning,image,policy,mode,phase):
        pipeline=self._pipeline;model=pipeline.diffusion_model
        torch.manual_seed(20261108);model._rng=None
        pipeline.text_encoder=base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
        torch.cuda.synchronize();cache_start=time.monotonic_ns()
        cache=pipeline.initialize_cache(text=[conditioning.prompt],image=image)
        torch.cuda.synchronize();cache_seconds=(time.monotonic_ns()-cache_start)/1e9
        kvs=[b.self_attn for b in cache.transformer_cache.network_cache.block_caches]
        addresses=[(k._k.data_ptr(),k._v.data_ptr()) for k in kvs]
        source=None;active_attempt=None;videos=[];attempts=[];checks=[];chunks=[]

        def hook(index,current_cache):
            # A host callback immediately after enqueuing GPU work could miss
            # inputs arriving during that work. Charge an explicit completion
            # fence in BOTH snapshot controls before sampling actual arrivals.
            torch.cuda.synchronize()
            observed=source.sample()
            assert active_attempt['index']==index
            stale=observed['input_id']!=active_attempt['input']['input_id']
            cancel=mode=='cancel_stale' and stale and active_attempt['attempt']==0
            record=dict(index=index,attempt=active_attempt['attempt'],observed=observed,
                original_input_id=active_attempt['input']['input_id'],stale=stale,cancel=cancel)
            checks.append(record)
            if cancel:raise CancelCandidate()

        controller=ClosedLoopControl(policy) if mode=='ordinary' else CancellableControl(policy,snapshots=True,hook=hook)
        context=controller.install() if mode=='ordinary' else controller.install(pipeline)
        result=dict(trial=trial,encoder=kind,cache_initialization_seconds=cache_seconds,
                    rng_before=base.tensor_sha(model.rng.get_state()))
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        start=time.monotonic_ns();previous=start
        try:
            with optimized_restoration(),context:
                for index in range(48):
                    if index==18:
                        timeline=(tuple((t+(phase if i else 0),yaw) for i,(t,yaw) in enumerate(DEFAULT_TIMELINE))
                                  if INPUT_SCHEDULE=='periodic' else irregular_timeline(int(phase)))
                        source=TimedPoseInputs(timeline).start()
                    count=pipeline.get_num_output_frames(index)
                    for attempt in range(2):
                        pose=torch.eye(4,device='cuda').repeat(count,1,1)
                        intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda')
                        observed=source.sample() if source else None
                        yaw=observed['yaw_radians'] if observed else 0.0
                        pose[...,0,0]=math.cos(yaw);pose[...,0,2]=math.sin(yaw)
                        pose[...,2,0]=-math.sin(yaw);pose[...,2,2]=math.cos(yaw)
                        camera=base.CamCtrlInput(intrinsics=intrinsics,poses=pose,world_scale=1.0)
                        active_attempt=dict(index=index,attempt=attempt,input=observed,started_ns=time.monotonic_ns())
                        try:video=pipeline.generate(index,cache,input=camera)
                        except CancelCandidate:
                            assert mode=='cancel_stale' and attempt==0
                            torch.cuda.synchronize()
                            active_attempt.update(cancelled=True,recovery_done_ns=time.monotonic_ns())
                            attempts.append(active_attempt)
                            del camera,pose,intrinsics
                            continue
                        active_attempt.update(cancelled=False,generate_returned_ns=time.monotonic_ns())
                        attempts.append(active_attempt)
                        break
                    else:raise AssertionError('Cancellation budget failed to guarantee a committed attempt')
                    cpu=video.cpu();released=time.monotonic_ns()
                    pipeline.finalize(index,cache);torch.cuda.synchronize();finalized=time.monotonic_ns()
                    assert video.shape==(count,3,480,832)
                    assert [(k._k.data_ptr(),k._v.data_ptr()) for k in kvs]==addresses
                    assert all(k.size==min(index+1,18)*1560 for k in kvs)
                    row=dict(index=index,frames=count,released_ns=released,finalized_ns=finalized,
                        release_seconds=(released-start)/1e9,gap_seconds=(released-previous)/1e9,
                        accepted_attempt=attempt)
                    if observed:row['input']=observed
                    chunks.append(row);videos.append(cpu);previous=released
                    del video,cpu,camera,pose,intrinsics
        finally:
            if source:
                result['input_events']=source.close();result['input_clock_origin_ns']=source.started_ns
        assert len(result['input_events'])==len(DEFAULT_TIMELINE)
        assert previous-source.started_ns>=3_000_000_000
        assert sum(a['cancelled'] for a in attempts)==len(getattr(controller,'aborts',[]))
        result.update(chunks=chunks,attempts=attempts,predecode_checks=checks,policy_rows=controller.rows,
            input_timeline_seconds_yaw=timeline,
            abort_rows=getattr(controller,'aborts',[]),rng_after=base.tensor_sha(model.rng.get_state()),
            run_origin_ns=start,wall_seconds=(previous-start)/1e9,final_work_done_ns=finalized,
            interactive_request_window_seconds=3.0,interactive_observation_seconds=(previous-source.started_ns)/1e9,
            host_copy_before_finalize=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            input_responses=readiness_responses(result['input_events'],chunks),
            host_frames_ready_in_request_window=sum(c['frames'] for c in chunks[18:]
                if c['released_ns']<=source.started_ns+3_000_000_000),
            actual_display_measured=False,independent_quality_accepted=False)
        folder=base.OUT/f'trial{trial}';folder.mkdir()
        for c,cpu in zip(chunks,videos,strict=True):
            assert torch.isfinite(cpu).all().item();c['sha256']=base.tensor_sha(cpu)
        preview=folder/'preview_30fps_offline.mp4'
        base.write_video_tensor(torch.cat(videos),preview,fps=30,layout='tchw')
        result['offline_preview']=str(preview)
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',choices=['00','01'],required=True)
    p.add_argument('--output',type=Path);p.add_argument('--cpu-check',action='store_true')
    p.add_argument('--correctness-root',type=Path,default=base.R/'runs/lingbot_predecode_cancel_01')
    p.add_argument('--correctness-proof',type=Path,default=base.R/'research/Lingbot_Predecode_Cancel_Audit_01.json')
    p.add_argument('--input-schedule',choices=['periodic','irregular'],default='periodic');a=p.parse_args()
    INPUT_SCHEDULE=a.input_schedule
    base.ARGS=argparse.Namespace(length=1,decoder='compiled',scene=a.scene,blocks=48,warmup=24,compare_native=False)
    original=base.config
    def config(args):
        return dataclasses.replace(original(args),decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config
    if a.cpu_check:
        assert config(base.ARGS).diffusion_model.transformer.len_t==1
        assert [len(arms(i)) for i in range(3)]==[6,24,24]
        assert len(set(arms(1)))==24
        for trace_id in range(4):TimedPoseInputs(irregular_timeline(trace_id))
        assert not torch.cuda.is_initialized()
        print('CPU live cancellation matrix/configuration passed without CUDA');raise SystemExit
    proof=json.loads(a.correctness_proof.read_text())
    assert proof['status']=='passed_independent_predecode_cancellation_audit'
    assert a.correctness_root.is_relative_to(base.R/'runs')
    assert base.file_sha(a.correctness_root/'status.json')==proof['batch_status_sha256']
    for scene in ['00','01']:
        path=a.correctness_root/f'scene{scene}'/'status.json'
        d=json.loads(path.read_text())
        for name in ['lingbot_cancellable_control_01.py','lingbot_candidate_checkpoint_01.py','lingbot_kv_journal_01.py','lingbot_kv_restore_kernel_01.py']:
            assert base.file_sha(base.R/'research'/name)==d['source_sha256'][name]
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    base.OUT=a.output;assert base.OUT is not None and base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='starting',pid=os.getpid(),scene=a.scene,input_schedule=INPUT_SCHEDULE,rollouts=[],comparisons=[],policy_runs=[],
        source_sha256=archive_loaded_sources(base.OUT/'sources'),compiler_options=OPTIONS,
        scope='Two policies x ordinary/snapshot-only/actual-arrival cancellation; early host release and optimized restore in all arms.',
        limits=['Single-slot cancellation is an ordinary realtime scheduling control, not multi-slot ROB novelty.',
                'Host readiness of conditioned output is not independently certified visual response, quality or display.',
                'At most one cancellation per output position to bound replay; newer inputs on a second attempt remain logged.',
                'All checkpoint, completion-fence, rejection, recovery and finalization work is included.',
                'Two scenes and two warm repetitions of four fixed phases or four irregular traces are development evidence, not a stable-tail guarantee.'])
    base.save();app=Probe()
    try:
        with dynamo_config.patch(**OPTIONS),base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','24','--no-ui','--seed','20261108'])
        base.state.update(status='completed_actual_arrival_cancellation_screen',active_policy=None,active_mode=None)
    except BaseException:base.state.update(status='failed',error=traceback.format_exc());raise
    finally:app.close();base.save()
