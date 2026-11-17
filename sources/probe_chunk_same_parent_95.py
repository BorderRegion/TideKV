"""Finite same-parent GPU recovery check with common bounded TF execution.

R52 diverged across rollouts before any checkpoint/rejection. Here each
reference and recovery starts at the very same full cache state; a CPU-only
diagnostic backup preserves GPU capacity and all original addresses. A warm
unprotected repetition must pass before either recovery controller is judged.
All diagnostic copies and injected rejections are excluded from performance.
"""
import argparse
import copy
import dataclasses
import os
from pathlib import Path
import subprocess
import traceback

import torch
import torch._dynamo.config as dynamo_config
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_chunk_bucketed_95 import ChunkBucketedForcing
from lingbot_chunk_frozen_attention_95 import install as install_frozen_attention
from lingbot_chunk_retry_95 import FreshRowCheckpoint, NativePositionRetryCheckpoint, RetainedRollRegistry
from lingbot_host_reference_95 import HostParentReference
from lingbot_kv_journal_01 import JournalRegistry
from probe_chunk_recovery_model_95 import final_hashes
import probe_lingbot_short_chunk_01 as base


class Probe(base.ShortChunk):
    def rollout(self, trial, kind, text, conditioning, image):
        if trial:
            return base.state['runs'][0]
        import math
        torch.set_num_threads(1)
        pipe = self._pipeline
        model = pipe.diffusion_model
        cfg = model.transformer.config
        assert (cfg.len_t, cfg.sink_size_t, cfg.window_size_t, cfg.reference_noise_steps) == (4, 6, 12, 48)
        assert model.config.context_noise == 0
        torch.manual_seed(20261108)
        model._rng = None
        pipe.text_encoder = base.PreparedPromptEncoder(text['prompt'], text['embedding']).to('cuda')
        cache = pipe.initialize_cache(text=[conditioning.prompt], image=image)
        method = ChunkBucketedForcing(model.transformer, model.scheduler, mode='paper', frames=4)
        method.collect_score_summary = False
        row = dict(arm='same_parent_recovery', chunks=[], cases=[],
                   rng_before=base.tensor_sha(model.rng.get_state()))
        base.state['runs'].append(row)

        def camera(index, angle=0.):
            count = pipe.get_num_output_frames(index)
            poses = torch.eye(4, device='cuda').repeat(count, 1, 1)
            poses[..., 0, 0] = math.cos(angle)
            poses[..., 0, 2] = math.sin(angle)
            poses[..., 2, 0] = -math.sin(angle)
            poses[..., 2, 2] = math.cos(angle)
            return base.CamCtrlInput(poses=poses, world_scale=1.,
                                    intrinsics=conditioning.base_intrinsics.repeat(count, 1).to('cuda'))

        def finish(index, checkpoint=None):
            video = pipe.generate(index, cache, input=camera(index))
            rgb, latent = video.cpu(), method.last_clean.cpu()
            assert rgb.shape == (13 if index == 0 else 16, 3, 480, 832)
            assert torch.isfinite(rgb).all() and torch.isfinite(latent).all()
            pipe.finalize(index, cache)
            if checkpoint is not None:
                checkpoint.commit()
            record = dict(index=index, sha256=base.tensor_sha(rgb),
                          latent_sha256=base.tensor_sha(latent), policy=copy.deepcopy(method.rows[-1]),
                          RNG_sha256=base.tensor_sha(model.rng.get_state()))
            return record, (rgb, latent)

        def check_match(label, observed, expected, tensors, reference):
            equality = {key: observed[key] == expected[key] for key in expected}
            if not all(equality.values()):
                path = base.OUT / f'{label}_index{expected["index"]}_mismatch_remote_only.pt'
                torch.save(dict(reference=reference, observed=tensors), path)
                base.state['mismatch'] = dict(label=label, equality=equality, artifact=str(path))
                base.save()
                raise RuntimeError('Same-parent comparison failed: '+label)
            return equality

        with method.install():
            for index in range(8):
                base.state.update(active_chunk=index, active_phase='bootstrap' if index < 5 else 'same_parent')
                base.save()
                if index < 5:
                    item, tensors = finish(index)
                    row['chunks'].append(item)
                    del tensors
                    if index == 0:
                        bank = cache.transformer_cache.reference_noise_bank
                        assert list(bank.shape) == [192, 16, 60, 104]
                        row['initial_noise_sha256'] = base.tensor_sha(bank)
                        row['image_sha256'] = base.tensor_sha(image)
                        assert row['initial_noise_sha256'] == '9fa61cf6729ac3ec8c51d46c72b7f32d3603d0accba9b4431569c88480784db1'
                    base.save()
                    continue
                parent = HostParentReference(pipe, cache, method)
                case = dict(index=index, diagnostic_host_backup_bytes=parent.host_bytes, tests=[])
                row['cases'].append(case)
                try:
                    # One discarded warm call is followed by two measured
                    # semantic references. There is no repeated-until-pass loop.
                    finish(index)
                    parent.restore()
                    reference, reference_tensors = finish(index)
                    reference['state_hashes'] = final_hashes(cache, method)
                    parent.restore()
                    repeat, repeat_tensors = finish(index)
                    repeat['state_hashes'] = final_hashes(cache, method)
                    case['unprotected_same_parent_equal'] = check_match(
                        'unprotected_repeat', repeat, reference, repeat_tensors, reference_tensors)
                    del repeat_tensors
                    base.save()
                    for arm in ['row_undo', 'tide_retry']:
                        parent.restore()
                        base.state.update(active_phase=arm)
                        result = dict(arm=arm, rejected=[])
                        case['tests'].append(result)
                        with JournalRegistry() as registry, RetainedRollRegistry():
                            def checkpoint():
                                if arm == 'row_undo':
                                    return FreshRowCheckpoint(pipe, cache, method, index, registry)
                                return NativePositionRetryCheckpoint(pipe, cache, method, index)
                            for attempt in range(2):
                                cp = checkpoint()
                                rejected = pipe.generate(index, cache, input=camera(index, .1+.03*attempt))
                                rejected_policy = copy.deepcopy(method.rows[-1])
                                cp.abort(poison_dead_tail=True)
                                result['rejected'].append(dict(attempt=attempt, poison_dead_tail=True,
                                    private_KV_copy_bytes=cp.private_KV_copy_bytes,
                                    auxiliary_snapshot_bytes=cp.auxiliary_snapshot_bytes,
                                    recovery_KV_copy_payload_bytes=getattr(cp, 'recovery_KV_copy_bytes', 0),
                                    policy_before_rejection=rejected_policy))
                                del rejected, cp
                            cp = checkpoint()
                            observed, observed_tensors = finish(index, cp)
                            observed['state_hashes'] = final_hashes(cache, method)
                            result['same_parent_equal'] = check_match(
                                arm, observed, reference, observed_tensors, reference_tensors)
                            result['accepted'] = observed
                            del observed_tensors, cp
                        base.save()
                    # The last accepted Tide candidate is the next true parent.
                    row['chunks'].append({k:v for k,v in reference.items() if k != 'state_hashes'})
                    del reference_tensors
                finally:
                    parent.release()
                base.save()
        row.update(rng_after=base.tensor_sha(model.rng.get_state()),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
        assert len(row['cases']) == 3 and len(row['chunks']) == 8
        assert all(len(c['tests']) == 2 and len(t['rejected']) == 2 for c in row['cases'] for t in c['tests'])
        base.state.update(qualification_passed=True,
                          attention_dispatch=[d.counters() for d in DISPATCHES])
        return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--attention-profiles', type=Path, required=True)
    args = parser.parse_args()
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=base.SOURCE, text=True).strip() == base.COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=base.SOURCE, text=True).strip()
    DISPATCHES = install_frozen_attention(args.attention_profiles, query_bucket=128)
    base.ARGS = argparse.Namespace(length=4, decoder='compiled', scene='01', blocks=48,
                                   warmup=0, compare_native=False)
    original = base.config
    def config(a):
        return dataclasses.replace(original(a), decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'), use_compile=True, use_cuda_graph=False))
    base.config = config
    base.OUT = args.output
    assert base.OUT.is_relative_to(base.R/'runs')
    base.OUT.mkdir(exist_ok=False)
    base.state = dict(status='starting_same_parent_qualification', pid=os.getpid(),
                      runs=[], rollouts=[], comparisons=[], performance_eligible=False,
                      human_quality_accepted=False,
                      scope='Actual model with full host snapshot as diagnostic oracle only. Shared bounded-query and frozen-attention infrastructure. No FPS, offload optimization, or human quality claim.',
                      source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in [
                          'probe_chunk_same_parent_95.py', 'lingbot_host_reference_95.py',
                          'lingbot_chunk_bucketed_95.py', 'lingbot_chunk_frozen_attention_95.py',
                          'lingbot_chunk_retry_95.py', 'lingbot_chunk_forcing_v2_95.py',
                          'probe_chunk_recovery_model_95.py']},
                      attention_profiles_sha256=base.file_sha(args.attention_profiles))
    base.save()
    app = Probe()
    try:
        with dynamo_config.patch(recompile_limit=96, fail_on_recompile_limit_hit=True, suppress_errors=False), base.continued_image_encoding():
            app.init(['--total-blocks', '48', '--warmup-blocks', '0', '--no-ui', '--seed', '20261108'])
        base.state.update(status='completed_same_parent_qualification', rollouts=[], comparisons=[])
    except BaseException:
        base.state.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        app.close()
        base.save()
