"""Finite X-Cache adaptation qualification; no performance or human-Q claim."""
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

import torch
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_shared_prefix_01 import SharedPrefixControl
from lingbot_sliced_clean_01 import SlicedClean
from lingbot_xcache_95 import XCache
import probe_lingbot_short_chunk_01 as base


class Probe(base.ShortChunk):
    def rollout(self, trial, kind, text, conditioning, image):
        if trial:
            return base.state['runs'][0]
        pipe = self._pipeline
        model = pipe.diffusion_model
        torch.manual_seed(20261108)
        model._rng = None
        pipe.text_encoder = base.PreparedPromptEncoder(text['prompt'], text['embedding']).to('cuda')
        cache = pipe.initialize_cache(text=[conditioning.prompt], image=image)
        sliced = SlicedClean(model.transformer, [0,8,16,23,30])
        if not args.compiled:
            sliced.parts = [getattr(part, '_orig_mod', part) for part in sliced.parts]
        ordinary = SharedPrefixControl(sliced, 'immediate')
        method = XCache(model.transformer, model.scheduler, period=4,
                       mode=args.mode, compiled=args.compiled,
                       shadow=args.mode == 'all_compute', diagnostics=True)
        row = dict(mode=args.mode, chunks=[], status='running',
                   performance_eligible=False, quality_accepted=False,
                   rng_before=base.tensor_sha(model.rng.get_state()))
        base.state['runs'].append(row)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        last_committed_digests = None
        history_checks = []
        with ordinary.install(), method.install():
            for index in range(args.blocks):
                count = pipe.get_num_output_frames(index)
                yaw = 0. if index < 18 else .02 * math.sin((index-18)/2)
                pose = torch.eye(4, device='cuda').repeat(count,1,1)
                pose[...,0,0] = math.cos(yaw); pose[...,0,2] = math.sin(yaw)
                pose[...,2,0] = -math.sin(yaw); pose[...,2,2] = math.cos(yaw)
                camera = base.CamCtrlInput(poses=pose, world_scale=1.,
                    intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))
                before_positions = list(ordinary.positions)
                output = pipe.generate(index, cache, input=camera).cpu()
                pipe.finalize(index, cache)
                torch.cuda.synchronize()
                assert torch.isfinite(output).all()
                policy = method.rows[-1]
                if index >= 18:
                    # Reconstruct the logical committed view on the remote CPU.
                    # Physical tail writes and one-time rolling are disposable;
                    # unchanged position IDs alone would not prove data integrity.
                    digests = [base.tensor_sha(t) for block in ordinary.prefix.cache.network_cache.block_caches
                               for t in ordinary.prefix.canonical_cpu(block.self_attn)]
                    if policy['protected']:
                        assert ordinary.positions[-1] == index
                    else:
                        assert ordinary.positions == before_positions
                        assert last_committed_digests is not None
                        unchanged = digests == last_committed_digests
                        history_checks.append(dict(index=index,unchanged=unchanged,tensors=len(digests)))
                        assert unchanged, 'Unprotected generation changed committed KV contents'
                    last_committed_digests = digests
                row['chunks'].append(dict(index=index, frames=count, yaw=yaw,
                    sha256=base.tensor_sha(output), policy=policy,
                    clean_latent_sha256=base.tensor_sha(method.last_clean),
                    committed_positions=list(ordinary.positions)))
                base.state['active_chunk'] = index
                base.save()
                del output, camera, pose
        assert len(method.rows) == args.blocks
        row.update(status='completed', elapsed_including_audits_seconds=time.monotonic()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            external_residual_and_fingerprint_owned_bytes=method.owned_bytes(),
            ordinary_rescue_bytes=ordinary.prefix.saved_bytes,
            same_parent_all_compute_checks=method.direct_errors,
            logical_committed_history_checks=history_checks,
            logical_committed_history_unchanged=all(x['unchanged'] for x in history_checks),
            protected_chunks_never_skipped=all(not x['protected'] or
                all(p['skipped']==0 for p in x['passes']) for x in method.rows),
            rng_after=base.tensor_sha(model.rng.get_state()))
        if args.mode == 'all_compute':
            assert len(method.direct_errors) == args.blocks*4
            row['qualification_passed'] = all(x['output_exact'] and x['current_tail_exact']
                                              for x in method.direct_errors)
            row['max_direct_relative_rms'] = max(x['relative_rms'] for x in method.direct_errors)
            # Record every difference before deciding whether to proceed.
            base.save()
        else:
            row['qualification_passed'] = row['protected_chunks_never_skipped']
            row['skip_counts'] = {str(i):sum(p['skipped'] for p in x['passes'])
                                  for i,x in enumerate(method.rows)}
        base.save()
        del method, cache, ordinary, sliced
        gc.collect(); torch.cuda.empty_cache()
        return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['all_compute','adaptive','forced_skip'], required=True)
    parser.add_argument('--compiled', action='store_true')
    parser.add_argument('--blocks', type=int, default=26)
    parser.add_argument('--scene', choices=['00','01'], default='00')
    args = parser.parse_args()
    assert args.blocks >= 22 and (args.blocks-18)%4 == 0
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    base.ARGS = argparse.Namespace(length=1,decoder='compiled',scene=args.scene,
        blocks=args.blocks,warmup=18,compare_native=False)
    original = base.config
    def config(a):
        cfg = base.derive_config(original(a),diffusion_model=dict(transformer=dict(compile_network=args.compiled)))
        return dataclasses.replace(cfg,decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=args.compiled,use_cuda_graph=False))
    base.config = config
    base.OUT = args.output
    assert base.OUT.is_relative_to(base.R/'runs')
    base.OUT.mkdir(exist_ok=False)
    base.state = dict(status='running_xcache_qualification',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
        original_commit=base.COMMIT,mode=args.mode,compiled=args.compiled,
        author_implementation=False,quality_accepted=False,performance_eligible=False,
        scene=args.scene,blocks=args.blocks,period=4,full_denoising_steps=4,
        condition_adaptation='Current patchified Plucker grid32 and global mean, no future input.',
        sources={n:base.file_sha(Path(__file__).with_name(n)) for n in
            ['probe_xcache_95.py','lingbot_xcache_95.py','lingbot_shared_prefix_01.py','lingbot_sliced_clean_01.py']})
    base.save()
    app = Probe()
    try:
        with base.continued_image_encoding():
            app.init(['--total-blocks',str(args.blocks),'--warmup-blocks','18','--no-ui','--seed','20261108'])
        base.state.update(status='completed_xcache_qualification',rollouts=[],comparisons=[])
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        app.close(); base.save()
