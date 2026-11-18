"""Finite correct-grouping full-pipeline capacity and protection-cost check.

Five shared-runtime arms, one warm round and three fixed measured rounds.
Static current camera; no injected cancellations or independently timed input.
CPU RGB publication and final clean work are included, display is not measured.
This measures capacity before deciding which real-time cancellation experiment
has a feasible generation cost. No diagnostic host parent copies run here.
"""
import argparse
import contextlib
import dataclasses
import gc
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from triton import knobs
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_chunk_bucketed_95 import ChunkBucketedForcing
from lingbot_chunk_frozen_attention_95 import install as install_frozen_attention
from lingbot_chunk_retry_95 import FreshRowCheckpoint, NativePositionRetryCheckpoint, RetainedRollRegistry
from lingbot_kv_journal_01 import JournalRegistry
import probe_lingbot_short_chunk_01 as base


def stats(values):
    return {n:float(np.percentile(values, p)) for n,p in [('median',50),('p95',95),('max',100)]}


class Probe(base.ShortChunk):
    def rollout(self, trial, kind, text, conditioning, image):
        if trial:
            return base.state['runs'][0]
        torch.set_num_threads(1)
        cfg = self._pipeline.diffusion_model.transformer.config
        assert (cfg.len_t, cfg.sink_size_t, cfg.window_size_t, cfg.reference_noise_steps) == (4,6,12,48)
        assert cfg.compile_dynamic is True
        assert self._pipeline.diffusion_model.config.context_noise == 0
        for rnd, order in enumerate(PROTOCOL['round_orders']):
            for arm in order:
                base.state.update(active_round=rnd, active_arm=arm, active_chunk=None)
                base.save()
                self.one(rnd, arm, text, conditioning, image)
                gc.collect()
                torch.cuda.empty_cache()
        return base.state['runs'][0]

    def one(self, rnd, arm, text, conditioning, image):
        pipe = self._pipeline
        model = pipe.diffusion_model
        torch.manual_seed(20261108)
        model._rng = None
        pipe.text_encoder = base.PreparedPromptEncoder(text['prompt'], text['embedding']).to('cuda')
        cache = pipe.initialize_cache(text=[conditioning.prompt], image=image)
        method = None if arm == 'native4' else ChunkBucketedForcing(
            model.transformer, model.scheduler, mode='prefix' if arm == 'prefix1' else 'paper',
            frames=4, prefix_steps=1)
        if method:
            method.collect_score_summary = False
        row = dict(round=rnd, arm=arm, chunks=[], rng_before=base.tensor_sha(model.rng.get_state()),
                   performance_scope='Full pipeline static producer capacity, including CPU RGB copy and P1 clean; not actual display/input latency.',
                   human_quality_accepted=False, independent_input_arrivals=False)
        base.state['runs'].append(row)
        base.save()
        outputs, events = [], []
        previous_release = None
        with contextlib.ExitStack() as stack:
            if method:
                stack.enter_context(method.install())
            registry = stack.enter_context(JournalRegistry()) if arm == 'row_tf' else None
            if arm == 'tide_tf':
                stack.enter_context(RetainedRollRegistry())
            for index in range(PROTOCOL['chunks_per_run']):
                if index == PROTOCOL['warmup_chunks']:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    graph_before = counters['stats']['unique_graphs']
                    jit_before = JIT['count']
                    attention_before = [d.counters() for d in DISPATCHES]
                    start_ns = time.monotonic_ns()
                tick = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                cycle_start_ns = time.monotonic_ns()
                tick[0].record()
                cp = None
                if index >= 5 and arm == 'row_tf':
                    cp = FreshRowCheckpoint(pipe, cache, method, index, registry)
                elif index >= 5 and arm == 'tide_tf':
                    cp = NativePositionRetryCheckpoint(pipe, cache, method, index)
                tick[1].record()
                count = pipe.get_num_output_frames(index)
                camera = base.CamCtrlInput(poses=torch.eye(4, device='cuda').repeat(count,1,1),
                    intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'), world_scale=1.)
                video = pipe.generate(index, cache, input=camera)
                tick[2].record()
                cpu = video.cpu()
                released_ns = time.monotonic_ns()
                outputs.append(cpu)
                tick[3].record()
                policy = dict(method.rows[-1]) if method else dict(active_tokens=[6240]*4,
                    executed_tokens=[6240]*4, mean_steps=4., mean_executed_steps=4.)
                pipe.finalize(index, cache)
                if cp:
                    cp.commit()
                tick[4].record()
                tick[4].synchronize()
                drained_ns = time.monotonic_ns()
                item = dict(index=index, frames=count, released_ns=released_ns, drained_ns=drained_ns,
                            cycle_ms=(drained_ns-cycle_start_ns)/1e6,
                            generation_to_CPU_ms=(released_ns-cycle_start_ns)/1e6, policy=policy,
                            release_gap_ms=(released_ns-previous_release)/1e6 if previous_release else None,
                            private_KV_copy_bytes=cp.private_KV_copy_bytes if cp else 0,
                            auxiliary_snapshot_bytes=cp.auxiliary_snapshot_bytes if cp else 0)
                previous_release = released_ns
                row['chunks'].append(item)
                events.append(tick)
                if index == 0:
                    bank = cache.transformer_cache.reference_noise_bank
                    assert list(bank.shape) == [192,16,60,104]
                    row['initial_noise_sha256'] = base.tensor_sha(bank)
                    row['image_sha256'] = base.tensor_sha(image)
                    assert row['initial_noise_sha256'] == PROTOCOL['initial_noise_sha256']
                    assert row['image_sha256'] == PROTOCOL['image_sha256']
                # Status serialization stays outside the measured window.
                if index < PROTOCOL['warmup_chunks']:
                    base.state['active_chunk'] = index
                    base.save()
                del video, cpu, camera, cp
            end_ns = drained_ns
            row.update(window_start_ns=start_ns, window_end_ns=end_ns,
                window_new_torch_graphs=counters['stats']['unique_graphs']-graph_before,
                window_new_triton_kernels=JIT['count']-jit_before,
                window_attention_delta=[{k:d.counters()[k]-before[k] for k in before}
                    for d,before in zip(DISPATCHES, attention_before)],
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())
        measured = row['chunks'][PROTOCOL['warmup_chunks']:]
        row['timing_eligible'] = (rnd > 0 and row['window_new_torch_graphs'] == 0 and
            row['window_new_triton_kernels'] == 0 and
            all(d['forbidden_bench_calls'] == 0 for d in row['window_attention_delta']))
        row['complete_cycle_fps'] = sum(c['frames'] for c in measured)/((end_ns-start_ns)/1e9)
        row['cycle_ms'] = stats([c['cycle_ms'] for c in measured])
        row['generation_to_CPU_ms'] = stats([c['generation_to_CPU_ms'] for c in measured])
        row['release_gap_ms'] = stats(np.diff([c['released_ns'] for c in measured])/1e6)
        row['peak_private_snapshot_bytes'] = max(c['private_KV_copy_bytes']+c['auxiliary_snapshot_bytes'] for c in measured)
        row['mean_token_steps'] = float(np.mean([c['policy']['mean_steps'] for c in measured]))
        row['mean_executed_token_steps'] = float(np.mean([c['policy']['mean_executed_steps'] for c in measured]))
        for record, ticks, output in zip(row['chunks'], events, outputs):
            record['CUDA_intervals_ms'] = dict(snapshot=ticks[0].elapsed_time(ticks[1]),
                generate=ticks[1].elapsed_time(ticks[2]), copy=ticks[2].elapsed_time(ticks[3]),
                clean=ticks[3].elapsed_time(ticks[4]))
            assert torch.isfinite(output).all()
            record['sha256'] = base.tensor_sha(output)
        row['component_scope'] = 'Stream intervals include host enqueue gaps; not pure kernel times. No host oracle, injected rejects or video encoding in timing.'
        row['rng_after'] = base.tensor_sha(model.rng.get_state())
        if rnd == 1 and arm in ['native4','prefix1','tf']:
            path = base.OUT / f'{arm}_last_chunk_remote_only.pt'
            torch.save(outputs[-1], path)
            row['last_RGB_chunk'] = str(path)
            row['last_RGB_file_sha256'] = base.file_sha(path)
        base.state['active_chunk'] = PROTOCOL['chunks_per_run']-1
        base.save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--attention-profiles', type=Path, required=True)
    args = parser.parse_args()
    PROTOCOL = json.loads(args.protocol.read_text())
    assert PROTOCOL['warmup_chunks'] == 8 and PROTOCOL['chunks_per_run'] == 16
    assert all(sorted(x) == ['native4','prefix1','row_tf','tf','tide_tf'] for x in PROTOCOL['round_orders'])
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'], text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'], cwd=base.SOURCE, text=True).strip() == base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'], cwd=base.SOURCE, text=True).strip()
    DISPATCHES = install_frozen_attention(args.attention_profiles, query_bucket=128)
    JIT = dict(count=0)
    old_hook = knobs.runtime.jit_post_compile_hook
    def hook(*a, **kw):
        JIT['count'] += 1
        if old_hook:
            return old_hook(*a, **kw)
    knobs.runtime.jit_post_compile_hook = hook
    base.ARGS = argparse.Namespace(length=4, decoder='compiled', scene='01', blocks=48, warmup=8, compare_native=False)
    original = base.config
    def config(a):
        return dataclasses.replace(original(a), decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'), use_compile=True, use_cuda_graph=False))
    base.config = config
    base.OUT = args.output
    assert base.OUT.is_relative_to(base.R/'runs')
    base.OUT.mkdir(exist_ok=False)
    base.state = dict(status='starting_fourframe_capacity', pid=os.getpid(), runs=[], rollouts=[], comparisons=[],
        protocol=PROTOCOL, protocol_sha256=base.file_sha(args.protocol),
        human_quality_accepted=False, external_author_implementation=False,
        no_independent_arrival_or_display_claim=True,
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in [
            'probe_chunk_capacity_95.py','lingbot_chunk_bucketed_95.py','lingbot_chunk_frozen_attention_95.py',
            'lingbot_chunk_retry_95.py','lingbot_chunk_forcing_v2_95.py']})
    base.save()
    app = Probe()
    try:
        with dynamo_config.patch(recompile_limit=96, fail_on_recompile_limit_hit=True, suppress_errors=False), base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','8','--no-ui','--seed','20261108'])
        base.state.update(status='completed_fourframe_capacity', rollouts=[], comparisons=[], active_arm=None)
    except BaseException:
        base.state.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        app.close()
        base.save()
