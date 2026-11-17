"""Replay all distinct observed cancellation traces for equal-work attribution.

R44 aligns startup with the original live harness after R43 failed source parity.
This is an offline execution-cost comparison, not a new online response result.
Both implementations receive the same recorded current inputs and rejection
decisions. No policy/threshold/backend selection is performed here.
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
import subprocess
import time
import traceback
import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from triton import knobs
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_bucketed_forcing_95 import BucketedForcing
from lingbot_frozen_attention_95 import install as install_frozen_attention
from lingbot_fresh_row_control_95 import FreshRowCheckpoint
from lingbot_retry_position_95 import NativePositionRetryCheckpoint, RetainedRollRegistry
from lingbot_kv_journal_01 import JournalRegistry
from probe_fresh_controls_model_95 import final_hashes
import probe_lingbot_short_chunk_01 as base
import probe_fresh_live_95 as live


class Replay(base.ShortChunk):
    def rollout(self, trial, kind, text, conditioning, image):
        if trial:
            return base.state['runs'][0]
        torch.set_num_threads(1)
        model = self._pipeline.diffusion_model
        assert model.transformer.config.reference_noise_steps == 192
        network = getattr(model.transformer.network, '_orig_mod', model.transformer.network)
        assert all(b.self_attn.attention_backend == 'sage' and b.self_attn.use_tma for b in network.blocks)
        assert len(model.scheduler.denoising_step_list) == 4 and model.config.context_noise == 0
        # Match the original live harness's unprotected first compilation.
        live.PROTOCOL = LIVE_REFERENCE['protocol']
        live.THRESHOLDS = THRESHOLDS
        live.DISPATCHES = DISPATCHES
        live.JIT = JIT
        self.warm_reference = None
        base.state.update(active_arm='original_live_primer',active_round=0,active_trace=None)
        base.save()
        primer = live.Live.one(self, 0, 'external_tf', text, conditioning, image)
        source_prefix = next(r for r in LIVE_REFERENCE['runs'] if r['round'] == 0 and r['arm'] == 'external_tf')['chunks'][:66]
        actual_prefix = primer['chunks'][:66]
        differences = [a['index'] for a,b in zip(actual_prefix,source_prefix,strict=True)
                       if a['sha256'] != b['sha256'] or a['policy'] != b['policy']]
        base.state['runtime_primer'] = dict(prefix_RGB_and_policies_exact=not differences,
            mismatch_indices=differences, scope='Original R42 Live.one unprotected startup; no replay performance credit.')
        base.save()
        assert not differences, 'Original live startup did not reproduce source prefix'
        del primer
        self.warm_reference_rgb = self.warm_reference_latents = self.warm_reference = None
        self.reference = {}
        self.reference_outputs = {}
        trace_by_id = {t['id']: t for t in TRACES['traces']}
        for rnd, order in enumerate(PROTOCOL['round_orders']):
            for task in order:
                trace = trace_by_id[task['trace']]
                arm = task['arm']
                base.state.update(active_round=rnd, active_arm=arm, active_trace=trace['id'])
                base.save()
                row = self.one(rnd, arm, trace, text, conditioning, image)
                base.state['runs'].append(row)
                base.save()
                gc.collect()
                torch.cuda.empty_cache()
            if rnd == 0:
                assert len(base.state['runs']) == 2 * len(trace_by_id)
                assert all(r['qualification_passed'] for r in base.state['runs'])
                base.state['warmup_qualification_passed'] = True
                base.save()
        return base.state['runs'][0]

    def one(self, rnd, arm, trace, text, conditioning, image):
        pipe = self._pipeline
        model = pipe.diffusion_model
        torch.manual_seed(TRACES['seed'])
        model._rng = None
        pipe.text_encoder = base.PreparedPromptEncoder(text['prompt'], text['embedding']).to('cuda')
        cache = pipe.initialize_cache(text=[conditioning.prompt], image=image)
        method = BucketedForcing(model.transformer, model.scheduler, mode='paper')
        method.threshold_red = THRESHOLDS['red']['threshold']
        method.threshold_stability = THRESHOLDS['stability']['threshold']
        method.collect_score_summary = False
        row = dict(round=rnd, arm=arm, trace=trace['id'], logical_sha256=trace['logical_sha256'],
                   attempts=[], source_origins=trace['origins'], quality_accepted=False,
                   actual_arrival_policy_executed=False, actual_display_measured=False)
        row['rng_before'] = base.tensor_sha(model.rng.get_state())
        outputs = []
        warm_outputs = []
        events = []
        previous_clean = None
        registry = None

        def checkpoint(index):
            if index < 18:
                return None
            if arm == 'row':
                return FreshRowCheckpoint(pipe, cache, method, index, registry)
            return NativePositionRetryCheckpoint(pipe, cache, method, index)

        def camera(index, yaw):
            n = pipe.get_num_output_frames(index)
            pose = torch.eye(4, device='cuda').repeat(n, 1, 1)
            pose[..., 0, 0] = math.cos(yaw)
            pose[..., 0, 2] = math.sin(yaw)
            pose[..., 2, 0] = -math.sin(yaw)
            pose[..., 2, 2] = math.cos(yaw)
            return base.CamCtrlInput(poses=pose, world_scale=1.,
                                    intrinsics=conditioning.base_intrinsics.repeat(n, 1).to('cuda'))

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(method.install())
                if arm == 'row':
                    registry = stack.enter_context(JournalRegistry())
                else:
                    stack.enter_context(RetainedRollRegistry())
                for index in range(TRACES['warmup_chunks']):
                    if previous_clean is not None:
                        previous_clean.synchronize()
                    if index % 8 == 0:
                        base.state['warmup_index'] = index
                        base.save()
                    current_camera = camera(index, 0.)
                    cp = checkpoint(index)
                    v = pipe.generate(index, cache, input=current_camera)
                    cpu = v.cpu()
                    pipe.finalize(index, cache)
                    if cp is not None:
                        cp.commit()
                    previous_clean = torch.cuda.Event()
                    previous_clean.record()
                    warm_outputs.append(cpu)
                    del v, cpu, cp, current_camera
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                graphs_before = counters['stats']['unique_graphs']
                jit_before = JIT['count']
                attention_before = [d.counters() for d in DISPATCHES]
                row['start_ns'] = time.monotonic_ns()
                expected_index = TRACES['warmup_chunks']
                expected_attempt = 0
                for item in trace['attempts']:
                    index = item['index']
                    assert index == expected_index and item['attempt'] == expected_attempt
                    if previous_clean is not None:
                        previous_clean.synchronize()
                        previous_clean = None
                    ev = {}

                    def stamp(name):
                        event = torch.cuda.Event(enable_timing=True)
                        event.record()
                        ev[name] = event

                    stamp('begin')
                    cam = camera(index, item['yaw_radians'])
                    stamp('input_ready')
                    snapshot_start = time.monotonic_ns()
                    cp = checkpoint(index)
                    snapshot_end = time.monotonic_ns()
                    stamp('protected')
                    video = pipe.generate(index, cache, input=cam)
                    stamp('generated')
                    cpu = video.cpu()
                    cpu_ready = time.monotonic_ns()
                    stamp('copied')
                    policy = dict(method.rows[-1])
                    entry = dict(item, policy=policy, cpu_ready_ns=cpu_ready,
                                 private_KV_copy_bytes=cp.private_KV_copy_bytes,
                                 auxiliary_snapshot_bytes=cp.auxiliary_snapshot_bytes,
                                 snapshot_host_enqueue_ms=(snapshot_end-snapshot_start)/1e6)
                    if item['rejected']:
                        assert item['attempt'] == 0
                        cp.abort()
                        stamp('recovered')
                        ev['recovered'].synchronize()
                        entry['recovery_finished_ns'] = time.monotonic_ns()
                        entry['recovery_KV_copy_payload_bytes'] = getattr(cp, 'recovery_KV_copy_bytes', 0)
                        expected_attempt += 1
                    else:
                        pipe.finalize(index, cache)
                        cp.commit()
                        previous_clean = torch.cuda.Event()
                        previous_clean.record()
                        stamp('clean_done')
                        entry['released_ns'] = time.monotonic_ns()
                        entry['frames'] = pipe.get_num_output_frames(index)
                        expected_index += 1
                        expected_attempt = 0
                    outputs.append(cpu)
                    row['attempts'].append(entry)
                    events.append(ev)
                    del video, cpu, cam, cp
                assert expected_attempt == 0
                torch.cuda.synchronize()
                row['drained_ns'] = time.monotonic_ns()
                row.update(window_new_torch_graphs=counters['stats']['unique_graphs']-graphs_before,
                           window_new_triton_kernels=JIT['count']-jit_before,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                           window_attention_delta=[{k:d.counters()[k]-before[k] for k in before}
                                                   for d,before in zip(DISPATCHES,attention_before)])
                for entry, ev, cpu in zip(row['attempts'], events, outputs, strict=True):
                    entry['sha256'] = base.tensor_sha(cpu)
                    assert torch.isfinite(cpu).all()
                    entry['stream_interval_ms'] = {}
                    for name, left, right in [('input','begin','input_ready'),('snapshot','input_ready','protected'),
                                             ('generation','protected','generated'),('copy_wait','generated','copied'),
                                             ('recovery','copied','recovered'),('maintenance','copied','clean_done')]:
                        if left in ev and right in ev:
                            entry['stream_interval_ms'][name] = ev[left].elapsed_time(ev[right])
                row.update(rng_after=base.tensor_sha(model.rng.get_state()), state_hashes=final_hashes(cache, method),
                           accepted_TF_rows=len(method.rows))
        except BaseException:
            base.state['partial_failed_run'] = row
            raise
        accepted = [a for a in row['attempts'] if not a['rejected']]
        row['chunks'] = accepted
        row['source_RGB_exact'] = all(a['sha256'] == ref['sha256'] and a['index'] == ref['index']
                                      for a,ref in zip(accepted,trace['expected_accepted'],strict=True))
        row['source_policies_exact'] = [a['policy'] for a in row['attempts']] == trace['expected_attempt_policies']
        row['source_RNG_exact'] = row['rng_after'] == trace['rng_after']
        signature = dict(outputs_and_policies=[dict(sha256=a['sha256'],policy=a['policy']) for a in row['attempts']],
                         state_hashes=row['state_hashes'],rng_after=row['rng_after'],accepted_TF_rows=row['accepted_TF_rows'])
        if trace['id'] not in self.reference:
            assert rnd == 0 and arm == 'row'
            self.reference[trace['id']] = signature
            self.reference_outputs[trace['id']] = outputs
        row['same_trace_reference_exact'] = signature == self.reference[trace['id']]
        row['qualification_passed'] = all(row[k] for k in ['source_RGB_exact','source_policies_exact','source_RNG_exact','same_trace_reference_exact'])
        if not row['qualification_passed']:
            path = base.OUT / (f'{trace["id"]}_{arm}_r{rnd}_mismatch_remote_only.pt')
            torch.save(dict(observed=outputs,reference=self.reference_outputs[trace['id']],row=row),path)
            base.state.update(partial_failed_run=row, first_mismatch_remote_only=str(path))
            raise RuntimeError('Matched recorded-work qualification failed')
        row['timing_eligible'] = rnd > 0 and row['window_new_torch_graphs'] == 0 and row['window_new_triton_kernels'] == 0 and all(d['forbidden_bench_calls'] == 0 for d in row['window_attention_delta'])
        row['accepted_frames'] = sum(a['frames'] for a in accepted)
        row['accepted_chunks'] = len(accepted)
        row['rejected_attempts'] = sum(a['rejected'] for a in row['attempts'])
        row['complete_cost_ms'] = (row['drained_ns']-row['start_ns'])/1e6
        row['fixed_work_service_fps'] = row['accepted_frames']/(row['complete_cost_ms']/1000.)
        row['scope'] = 'Recorded-work replay; complete generation/recovery/maintenance cost, no independent new arrivals or online response claim. CUDA intervals include host enqueue gaps.'
        return row


if __name__ == '__main__':
    faulthandler.register(signal.SIGUSR1)
    p = argparse.ArgumentParser()
    for name in ['output','traces','protocol','thresholds','attention-profiles','reference-live']:
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    TRACES = json.loads(args.traces.read_text())
    LIVE_REFERENCE = json.loads(args.reference_live.read_text())
    assert base.file_sha(args.reference_live) == TRACES['source_sha256']
    PROTOCOL = json.loads(args.protocol.read_text())
    THRESHOLDS = json.loads(args.thresholds.read_text())
    assert len(TRACES['traces']) == 3 and TRACES['warmup_chunks'] == 66 and TRACES['noise_bank'] == 192
    assert base.file_sha(args.traces) == PROTOCOL['trace_file_sha256']
    assert THRESHOLDS['scene'] == '00' and THRESHOLDS['held_out_scene'] == '01'
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip() == base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    DISPATCHES = install_frozen_attention(args.attention_profiles,query_bucket=128)
    JIT = dict(count=0,events_ns=[])
    old_hook = knobs.runtime.jit_post_compile_hook
    def hook(*a,**kw):
        JIT['count'] += 1
        JIT['events_ns'].append(time.monotonic_ns())
        if old_hook:
            return old_hook(*a,**kw)
    knobs.runtime.jit_post_compile_hook = hook
    base.ARGS = argparse.Namespace(length=1,decoder='compiled',scene='01',blocks=192,warmup=66,compare_native=False)
    original = base.config
    def config(a):
        return dataclasses.replace(original(a),decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config = config
    base.OUT = args.output
    assert base.OUT.is_relative_to(base.R/'runs')
    base.OUT.mkdir(exist_ok=False)
    base.state = dict(status='running_fresh_replay',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
                      protocol=PROTOCOL,protocol_sha256=base.file_sha(args.protocol),traces_sha256=base.file_sha(args.traces),
                      original_commit=base.COMMIT,quality_accepted=False,actual_arrival_policy_executed=False,
                      source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in [
                          'probe_fresh_replay_aligned_95.py','probe_fresh_live_95.py','probe_fresh_controls_model_95.py','probe_lingbot_short_chunk_01.py',
                          'lingbot_fresh_retry_95.py','lingbot_fresh_row_control_95.py','lingbot_retry_position_95.py',
                          'lingbot_candidate_checkpoint_01.py','lingbot_kv_journal_01.py',
                          'lingbot_bucketed_forcing_95.py','lingbot_speculative_forcing_95.py','lingbot_frozen_attention_95.py']})
    base.save()
    app = Replay()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','192','--warmup-blocks','66','--no-ui','--seed',str(TRACES['seed'])])
        base.state.update(status='completed_fresh_replay',active_arm=None,active_trace=None,active_round=None,rollouts=[],comparisons=[])
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        app.close()
        base.save()
