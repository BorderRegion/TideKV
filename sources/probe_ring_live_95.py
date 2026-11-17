"""Four-arm live comparison of native/TF with identical logical circularVstorage.

Independent paper adaptation, not author code. All new quality is unassessed.
"""
import argparse
import contextlib
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback
import numpy as np
import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_bucketed_forcing_95 import BucketedForcing as SpeculativeForcing
from lingbot_bucketed_forcing_95 import BucketedVersionBankForcing as VersionBankForcing
from lingbot_frozen_attention_95 import install as install_frozen_attention
from triton import knobs
from lingbot_shared_prefix_01 import SharedPrefixControl
from lingbot_sliced_clean_01 import SlicedClean
from lingbot_ring_value_95 import install_attention, install_cache, RingForcing
from lingbot_timed_input_01 import TimedPoseInputs, readiness_responses
import probe_lingbot_short_chunk_01 as base


class Live(base.ShortChunk):
    def rollout(self, trial, kind, text, conditioning, image):
        if trial:
            return base.state['runs'][0]
        install_attention(self._pipeline.diffusion_model.transformer)
        assert self._pipeline.diffusion_model.transformer.config.reference_noise_steps==192
        base.state['actual_reference_noise_steps']=192
        network=getattr(self._pipeline.diffusion_model.transformer.network,'_orig_mod',self._pipeline.diffusion_model.transformer.network)
        assert all(b.self_attn.attention_backend=='sage' and b.self_attn.use_tma for b in network.blocks)
        self.sliced = SlicedClean(self._pipeline.diffusion_model.transformer,[0,8,16,23,30])
        for round_index, order in enumerate(PROTOCOL['round_orders']):
            for arm in order:
                base.state.update(active_round=round_index,active_arm=arm)
                base.save()
                graph_before = counters['stats']['unique_graphs']
                jit_before = JIT_STATS['count']
                attention_before = [d.counters() for d in ATTENTION_DISPATCHES]
                row = self.live(round_index,arm,text,conditioning,image)
                row['newly_compiled_graphs'] = counters['stats']['unique_graphs']-graph_before
                row['newly_compiled_triton_kernels'] = JIT_STATS['count']-jit_before
                row['attention_dispatch_delta'] = [{k:d.counters()[k]-before[k] for k in before} for d,before in zip(ATTENTION_DISPATCHES,attention_before)]
                row['timing_eligible'] = (round_index>0 and row['window_new_torch_graphs']==0 and row['window_new_triton_kernels']==0 and all(d['forbidden_bench_calls']==0 for d in row['attention_dispatch_delta']))
                base.state['runs'].append(row)
                base.save()
                gc.collect(); torch.cuda.empty_cache()
            if round_index==0:
                checks=[]
                for native,ring in [('native_four','native_four_ring'),('external_tf','external_tf_ring')]:
                    a=next(r for r in base.state['runs'] if r['round']==0 and r['arm']==native)
                    b=next(r for r in base.state['runs'] if r['round']==0 and r['arm']==ring)
                    n=PROTOCOL['warmup_chunks']
                    checks.append(dict(native=native,ring=ring,static_chunks=n,
                        RGB_exact=all(x['sha256']==y['sha256'] for x,y in zip(a['chunks'][:n],b['chunks'][:n],strict=True)),
                        policy_exact=all(x['policy']==y['policy'] for x,y in zip(a['chunks'][:n],b['chunks'][:n],strict=True))))
                base.state['ring_static_qualification']=dict(checks=checks,passed=all(c['RGB_exact'] and c['policy_exact'] for c in checks))
                base.save()
                assert base.state['ring_static_qualification']['passed'],base.state['ring_static_qualification']
        return base.state['runs'][0]

    def live(self, round_index, arm, text, conditioning, image):
        pipe = self._pipeline
        model = pipe.diffusion_model
        torch.manual_seed(20261108); model._rng = None
        pipe.text_encoder = base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
        cache = pipe.initialize_cache(text=[conditioning.prompt],image=image)
        spec = PROTOCOL['arm_config'][arm]
        metadata=install_cache(cache.transformer_cache) if spec['cache_layout']=='circular_V' else None
        controller = SharedPrefixControl(self.sliced,spec['maintenance']) if spec['maintenance'] else None
        verifier = None
        if not arm.startswith('native_four'):
            committed_only = controller is not None and spec['verifier_history']=='committed_KV'
            cls = VersionBankForcing if committed_only else SpeculativeForcing
            if spec['cache_layout']=='circular_V':
                assert controller is None
                cls=RingForcing
            extra = dict(controller=controller) if committed_only else {}
            verifier = cls(model.transformer,model.scheduler,mode='paper',**extra)
            verifier.threshold_red = THRESHOLDS['red']['threshold']
            verifier.threshold_stability = THRESHOLDS['stability']['threshold']
            verifier.collect_score_summary = False  # No diagnostic GPU-to-host reductions in timed work.
        row = dict(round=round_index,arm=arm,chunks=[],rng_before=base.tensor_sha(model.rng.get_state()),
            quality_accepted=False,actual_display_measured=False,performance_scope='8s actual input arrivals to CPU RGB readiness')
        row['started_wallclock'] = time.time()
        row['verifier_history_source'] = spec['verifier_history']
        row['cache_layout']=spec['cache_layout']
        row['circular_v_metadata_bytes']=sum(t.numel()*t.element_size() for t in (metadata.arange,metadata.positions,metadata.offset)) if metadata else 0
        source = None
        videos = []
        component_events = []
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timeline = tuple((tick*.5,.02*math.sin(tick*.5/.5333333333)) for tick in range(16))
        try:
            with contextlib.ExitStack() as stack:
                if controller: stack.enter_context(controller.install())
                if verifier: stack.enter_context(verifier.install())
                for index in range(PROTOCOL['max_blocks']):
                    assert index==len(row['chunks'])  # All prior outputs reached CPU before the next draft.
                    if index<PROTOCOL['warmup_chunks'] and index%8==0:
                        base.state['warmup_index']=index; base.save()
                    if index==PROTOCOL['warmup_chunks'] and controller:
                        assert len(controller.positions)==18 and min(controller.positions[6:])>=18
                    if index == PROTOCOL['warmup_chunks']:
                        torch.cuda.synchronize()  # Drain the complete per-chunk clean work.
                        window_graph_before = counters['stats']['unique_graphs']
                        window_jit_before = JIT_STATS['count']
                        window_jit_event_before = len(JIT_STATS['events_ns'])
                        source = TimedPoseInputs(timeline).start()
                        row['input_origin_ns'] = source.started_ns
                    held = source.sample() if source else None
                    yaw = held['yaw_radians'] if held else 0.
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if source else None
                    if events: events[0].record()
                    count = pipe.get_num_output_frames(index)
                    pose = torch.eye(4,device='cuda').repeat(count,1,1)
                    pose[...,0,0] = math.cos(yaw); pose[...,0,2] = math.sin(yaw)
                    pose[...,2,0] = -math.sin(yaw); pose[...,2,2] = math.cos(yaw)
                    camera = base.CamCtrlInput(poses=pose,world_scale=1.,
                        intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))
                    started = time.monotonic_ns()
                    if events: events[1].record()
                    video = pipe.generate(index,cache,input=camera)
                    if events: events[2].record()
                    cpu = video.cpu()
                    released = time.monotonic_ns()
                    if events: events[3].record()
                    pipe.finalize(index,cache)
                    if events:
                        events[4].record()
                        component_events.append((index,events))
                    row['chunks'].append(dict(index=index,frames=count,started_ns=started,
                        released_ns=released,finalize_enqueued_ns=time.monotonic_ns(),input=held,
                        policy=verifier.rows[-1] if verifier else dict(mean_steps=4.,active_tokens=[1560]*4)))
                    videos.append(cpu)
                    del video,cpu,camera,pose
                    if source and released-source.started_ns >= int(PROTOCOL['window_seconds']*1e9):
                        break
                else:
                    raise RuntimeError('max_blocks reached before fixed window/drain boundary')
                torch.cuda.synchronize()
                row['drained_ns'] = time.monotonic_ns()
                row['window_new_torch_graphs'] = counters['stats']['unique_graphs']-window_graph_before
                row['window_new_triton_kernels'] = JIT_STATS['count']-window_jit_before
                row['window_jit_load_ms'] = [(ns-source.started_ns)/1e6
                    for ns in JIT_STATS['events_ns'][window_jit_event_before:]]
                row['runtime_counter_scope'] = 'Input source start through final P1 clean drain; whole-arm startup counts separate.'
                for index,events in component_events:
                    row['chunks'][index]['stream_interval_ms'] = {name:events[k].elapsed_time(events[k+1])
                        for k,name in enumerate(('input_preparation','generation','host_copy_interval','maintenance'))}
                row['component_scope'] = 'CUDA stream intervals include intervening host gaps and waits; not pure kernel execution time.'
        finally:
            if source: row['input_events'] = source.close()
        assert len(row['input_events']) == len(timeline)
        row.update(rng_after=base.tensor_sha(model.rng.get_state()),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if controller:
            row.update(committed_positions=list(controller.positions),
                history_rescue_bytes=controller.prefix.saved_bytes,
                version_bank_bytes=controller.pool.bank_bytes if controller.pool else 0,
                version_snapshot_bytes=controller.pool.snapshot_buffer_bytes if controller.pool else 0,
                maintenance_events=controller.pool.events if controller.pool else [],
                maintenance_scheduler=controller.scheduler_rows,
                old_controller_steps_counter_used=False)
            # Effective denoising counts come from verifier rows. The reused
            # historical controller's class-level one-step sampler is shadowed
            # by the instance TF sampler and must never be used as a work count.
        start = row['input_origin_ns']; end = start+int(PROTOCOL['window_seconds']*1e9)
        measured = [c for c in row['chunks'] if c['input'] is not None and c['released_ns']<=end]
        gaps = np.diff([c['released_ns'] for c in measured])/1e6
        row['service_fps'] = sum(c['frames'] for c in measured)/PROTOCOL['window_seconds']
        row['window_output_chunks'] = len(measured)
        row['release_gap_ms'] = {q:float(np.percentile(gaps,p)) if len(gaps) else None
            for q,p in [('p50',50),('p95',95),('max',100)]}
        measured_after = [c for c in row['chunks'] if c['input'] is not None]
        row['responses'] = readiness_responses(row['input_events'],measured_after,PROTOCOL['response_budget_ms'])
        row['response_misses'] = sum(x['arrival_budget_exceeded'] for x in row['responses'])
        row['mean_steps'] = float(np.mean([c['policy']['mean_steps'] for c in measured])) if measured else None
        row['mean_executed_steps'] = float(np.mean([c['policy'].get('mean_executed_steps',c['policy']['mean_steps']) for c in measured])) if measured else None
        row['component_mean_ms'] = {key:float(np.mean([c['stream_interval_ms'][key] for c in measured]))
            for key in ('input_preparation','generation','host_copy_interval','maintenance')} if measured else {}
        row['mean_carried_input_age_ms'] = float(np.mean([
            (c['released_ns']-c['input']['arrived_ns'])/1e6 for c in measured])) if measured else None
        row['input_dispatch_lag_ms'] = [
            (e['arrived_ns']-e['scheduled_ns'])/1e6 for e in row['input_events']]
        for chunk,cpu in zip(row['chunks'],videos,strict=True):
            assert torch.isfinite(cpu).all()
            chunk['sha256'] = base.tensor_sha(cpu)
        if round_index == 1:
            folder = base.OUT/f'quality_{arm}'
            folder.mkdir()
            chosen = [cpu for c,cpu in zip(row['chunks'],videos,strict=True)
                      if c['input'] is not None and c['released_ns']<=end]
            if chosen:
                path = folder/'generated_order_30fps.mp4'
                base.write_video_tensor(torch.cat(chosen),path,fps=30,layout='tchw')
                row['quality_video'] = str(path)
                row['quality_video_presentation'] = 'Generated-frame order at30FPS; not wallclock playback or physical display.'
        return row


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--thresholds',type=Path,required=True)
    p.add_argument('--attention-profiles',type=Path,required=True)
    args=p.parse_args()
    PROTOCOL=json.loads(args.protocol.read_text())
    THRESHOLDS=json.loads(args.thresholds.read_text())
    assert THRESHOLDS['scene']=='00' and THRESHOLDS['held_out_scene']=='01'
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    assert PROTOCOL['backend']=='native_Sage_FP8_bucket128_frozen_tiles'
    ATTENTION_DISPATCHES=install_frozen_attention(args.attention_profiles,query_bucket=128)
    JIT_STATS={'count':0,'events_ns':[]}
    old_jit_hook=knobs.runtime.jit_post_compile_hook
    def jit_hook(*a,**kw):
        JIT_STATS['count']+=1
        JIT_STATS['events_ns'].append(time.monotonic_ns())
        if old_jit_hook: return old_jit_hook(*a,**kw)
    knobs.runtime.jit_post_compile_hook=jit_hook
    base.ARGS=argparse.Namespace(length=1,decoder='compiled',scene='01',
        blocks=PROTOCOL['max_blocks'],warmup=PROTOCOL['warmup_chunks'],compare_native=False)
    original=base.config
    def config(a):
        return dataclasses.replace(original(a),decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config
    base.OUT=args.output
    assert base.OUT.is_relative_to(base.R/'runs')
    base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='running_live_pilot',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
        scene='01',protocol=PROTOCOL,thresholds=THRESHOLDS,
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in
            ['probe_ring_live_95.py','lingbot_ring_value_95.py','lingbot_bucketed_forcing_95.py','lingbot_speculative_forcing_95.py','lingbot_tf_version_bank_95.py',
             'lingbot_shared_prefix_01.py','lingbot_sliced_clean_01.py','lingbot_timed_input_01.py','lingbot_frozen_attention_95.py']},
        protocol_sha256=base.file_sha(args.protocol),original_commit=base.COMMIT,
        attention_profiles_sha256=base.file_sha(args.attention_profiles),
        common_attention='Original Sage FP8/TMA with common frozen tile lookup and query-only padding to128 multiples; dummy rows never enter KV',common_linears='rowwiseFP8',quality_accepted=False,
        author_external_implementation=False,
        numerical_equivalence_to_dense_sparse=False,
        quantization_shape_effect='Known shape-dependent quantization; earlier1%diagnostic failed and remains failed. Quality assessed separately.')
    base.save();app=Live()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks',str(PROTOCOL['max_blocks']),'--warmup-blocks',str(PROTOCOL['warmup_chunks']),
                      '--no-ui','--seed','20261108'])
        base.state.update(status='completed_live_pilot',active_arm=None,active_round=None,
                          rollouts=[],comparisons=[])
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        app.close();base.save()
