"""Scene-matched live pilot; external TF, shared ordinary policy, TideKV.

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
from lingbot_speculative_forcing_95 import SpeculativeForcing
from lingbot_tf_version_bank_95 import VersionBankForcing
from lingbot_shared_prefix_01 import SharedPrefixControl
from lingbot_sliced_clean_01 import SlicedClean
from lingbot_timed_input_01 import TimedPoseInputs, readiness_responses
import probe_lingbot_short_chunk_01 as base


class Live(base.ShortChunk):
    def rollout(self, trial, kind, text, conditioning, image):
        if trial:
            return base.state['runs'][0]
        self.sliced = SlicedClean(self._pipeline.diffusion_model.transformer,[0,8,16,23,30])
        for round_index, order in enumerate(PROTOCOL['round_orders']):
            for arm in order:
                base.state.update(active_round=round_index,active_arm=arm)
                base.save()
                graph_before = counters['stats']['unique_graphs']
                row = self.live(round_index,arm,text,conditioning,image)
                row['newly_compiled_graphs'] = counters['stats']['unique_graphs']-graph_before
                row['timing_eligible'] = round_index>0 and row['newly_compiled_graphs']==0
                base.state['runs'].append(row)
                base.save()
                gc.collect(); torch.cuda.empty_cache()
        return base.state['runs'][0]

    def live(self, round_index, arm, text, conditioning, image):
        pipe = self._pipeline
        model = pipe.diffusion_model
        torch.manual_seed(20261108); model._rng = None
        pipe.text_encoder = base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
        cache = pipe.initialize_cache(text=[conditioning.prompt],image=image)
        controller = None
        if arm.endswith('_ordinary'):
            controller = SharedPrefixControl(self.sliced,'immediate')
        elif arm.endswith('_tide'):
            controller = SharedPrefixControl(self.sliced,'interleaved')
        verifier = None
        if arm != 'native_four':
            cls = VersionBankForcing if controller else SpeculativeForcing
            extra = dict(controller=controller) if controller else {}
            verifier = cls(model.transformer,model.scheduler,mode='paper',**extra)
            verifier.threshold_red = THRESHOLDS['red']['threshold']
            verifier.threshold_stability = THRESHOLDS['stability']['threshold']
            verifier.collect_score_summary = False  # No diagnostic GPU-to-host reductions in timed work.
        row = dict(round=round_index,arm=arm,chunks=[],rng_before=base.tensor_sha(model.rng.get_state()),
            quality_accepted=False,actual_display_measured=False,performance_scope='8s actual input arrivals to CPU RGB readiness')
        row['started_wallclock'] = time.time()
        source = None
        videos = []
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timeline = tuple((tick*.5,.02*math.sin(tick*.5/.5333333333)) for tick in range(16))
        try:
            with contextlib.ExitStack() as stack:
                if controller: stack.enter_context(controller.install())
                if verifier: stack.enter_context(verifier.install())
                for index in range(PROTOCOL['max_blocks']):
                    if index == PROTOCOL['warmup_chunks']:
                        source = TimedPoseInputs(timeline).start()
                        row['input_origin_ns'] = source.started_ns
                    held = source.sample() if source else None
                    yaw = held['yaw_radians'] if held else 0.
                    count = pipe.get_num_output_frames(index)
                    pose = torch.eye(4,device='cuda').repeat(count,1,1)
                    pose[...,0,0] = math.cos(yaw); pose[...,0,2] = math.sin(yaw)
                    pose[...,2,0] = -math.sin(yaw); pose[...,2,2] = math.cos(yaw)
                    camera = base.CamCtrlInput(poses=pose,world_scale=1.,
                        intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))
                    started = time.monotonic_ns()
                    video = pipe.generate(index,cache,input=camera)
                    cpu = video.cpu()
                    released = time.monotonic_ns()
                    pipe.finalize(index,cache)
                    row['chunks'].append(dict(index=index,frames=count,started_ns=started,
                        released_ns=released,finalize_enqueued_ns=time.monotonic_ns(),input=held,
                        policy=verifier.rows[-1] if verifier else dict(mean_steps=4.,active_tokens=[1560]*4)))
                    videos.append(cpu)
                    del video,cpu,camera,pose
                    if source and released-source.started_ns >= int(PROTOCOL['window_seconds']*1e9) and (index-18)%4==3:
                        break
                else:
                    raise RuntimeError('max_blocks reached before fixed window/drain boundary')
                torch.cuda.synchronize()
                row['drained_ns'] = time.monotonic_ns()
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
    args=p.parse_args()
    PROTOCOL=json.loads(args.protocol.read_text())
    THRESHOLDS=json.loads(args.thresholds.read_text())
    assert THRESHOLDS['scene']=='00' and THRESHOLDS['held_out_scene']=='01'
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    import lingbot.impl.transformer.impl.modules as attention_module
    def bf16_attention(query,key,value,use_tma=True,key_mean=None):
        return torch.nn.functional.scaled_dot_product_attention(query.transpose(1,2),
            key.transpose(1,2),value.transpose(1,2),dropout_p=0.,is_causal=False).transpose(1,2)
    attention_module._call_sage_attention=bf16_attention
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
            ['probe_external_realtime_95.py','lingbot_speculative_forcing_95.py','lingbot_tf_version_bank_95.py',
             'lingbot_shared_prefix_01.py','lingbot_sliced_clean_01.py','lingbot_timed_input_01.py']},
        protocol_sha256=base.file_sha(args.protocol),original_commit=base.COMMIT,
        common_attention='BF16SDPA',common_linears='rowwiseFP8',quality_accepted=False,
        author_external_implementation=False)
    base.save();app=Live()
    try:
        with dynamo_config.patch(recompile_limit=64,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks',str(PROTOCOL['max_blocks']),'--warmup-blocks',str(PROTOCOL['warmup_chunks']),
                      '--no-ui','--seed','20261108'])
        base.state.update(status='completed_live_pilot',active_arm=None,active_round=None,
                          rollouts=[],comparisons=[])
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        app.close();base.save()
