"""Finite same-parent unpadded-vs-bucketed TF qualification; not performance."""
import argparse
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback
import torch
import torch._dynamo.config as dynamo_config
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_speculative_forcing_95 import SpeculativeForcing as UnpaddedForcing
from lingbot_bucketed_forcing_95 import BucketedForcing as SpeculativeForcing
from lingbot_frozen_attention_95 import install as install_frozen_attention
from lingbot_tf_calibration_95 import Calibration
import probe_lingbot_short_chunk_01 as base


class ShadowSparse(SpeculativeForcing):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.direct_errors = []

    def predict(self, **kwargs):
        active = self.active
        if active is None or active.numel() == kwargs['network_input'].shape[-2]:
            return super().predict(**kwargs)
        self.dense = False
        reference = UnpaddedForcing.predict(self, **kwargs)
        observed = super().predict(**kwargs)
        a = reference.index_select(-2, active).float()
        b = observed.index_select(-2, active).float()
        self.direct_errors.append(dict(chunk=kwargs['autoregressive_index'],
            timestep=float(kwargs['timestep']), active_tokens=active.numel(),
            max_abs=float((a-b).abs().max()), relative_rms=float(
                (a-b).square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-8))))
        return observed


def digest_cache(cache):
    h = hashlib.sha256()
    for b in cache.network_cache.block_caches:
        assert b.self_attn._curr_chunk_idx is None
        count = b.self_attn._n_cached
        h.update(str((count, b.self_attn._prev_chunk_idx)).encode())
        for t in (b.self_attn._k[:, :count], b.self_attn._v[:, :count]):
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Probe(base.ShortChunk):
    def rollout(self, trial, kind, text, conditioning, image):
        if ONLY is not None:
            if trial == 0:
                return self.run_one(ONLY, text, conditioning, image)
            return base.state['runs'][0]
        if trial == 0:
            if REFERENCE is not None:
                record = json.loads(REFERENCE.read_text())
                assert record['scene'] == base.ARGS.scene and record['blocks'] == base.ARGS.blocks
                row = next(r for r in record['runs'] if r['arm'] == 'native')
                assert row['status'] == 'completed' and len(row['chunks']) == base.ARGS.blocks
                row = dict(row, reused_from=str(REFERENCE), source_record_sha256=base.file_sha(REFERENCE))
                base.state['runs'].append(row)
                base.save()
                return row
            return self.run_one('native', text, conditioning, image)
        if trial == 1:
            row = self.run_one('all_active', text, conditioning, image)
            proof = dict(same_parent_output_equal=all(x['policy']['same_parent_native_output_equal'] for x in row['chunks']),
                         same_parent_cache_equal=all(x['policy']['same_parent_native_kv_equal'] for x in row['chunks']),
                         same_parent_rng_equal=all(x['policy']['same_parent_native_rng_equal'] for x in row['chunks']))
            base.state['all_active_proof'] = proof
            base.save()
            assert all(proof.values()), proof
            return row
        dense = self.run_one('forced_dense', text, conditioning, image)
        sparse = self.run_one('forced_sparse', text, conditioning, image)
        errors = []
        for i in range(base.ARGS.blocks):
            a = torch.load(base.OUT / 'forced_dense' / f'latent{i}.pt', weights_only=True).float()
            b = torch.load(base.OUT / 'forced_sparse' / f'latent{i}.pt', weights_only=True).float()
            errors.append(dict(index=i, max_abs=float((a-b).abs().max()),
                relative_rms=float((a-b).square().mean().sqrt() / a.square().mean().sqrt().clamp_min(1e-8))))
        base.state['sparse_dense_numerics'] = errors
        base.state['sparse_dense_rng_equal'] = dense['rng_after'] == sparse['rng_after']
        base.save()
        assert base.state['sparse_dense_rng_equal']
        # Record measured differences before deciding performance qualification.
        # Do not silently loosen numerical tolerance to pass the audit.
        if max(x['relative_rms'] for x in errors) > 0.01:
            base.state['sparse_gate'] = 'numerical_difference_requires_review'
            base.save()
        return self.run_one('paper', text, conditioning, image)

    def run_one(self, arm, text, conditioning, image):
        pipeline = self._pipeline
        model = pipeline.diffusion_model
        if args.attention == 'bf16_flash':
            from lingbot_bf16_attention_95 import configure_storage
            configure_storage(model.transformer)
        torch.manual_seed(20261108)
        model._rng = None
        pipeline.text_encoder = base.PreparedPromptEncoder(text['prompt'], text['embedding']).to('cuda')
        cache = pipeline.initialize_cache(text=[conditioning.prompt], image=image)
        folder = base.OUT / arm
        folder.mkdir(exist_ok=False)
        method_class = Calibration if arm == 'calibration' else (ShadowSparse if SHADOW else SpeculativeForcing)
        control = None if arm == 'native' else method_class(
            model.transformer, model.scheduler,
            mode='forced' if arm.startswith('forced') else arm,
            dense=arm == 'forced_dense')
        if control is not None and THRESHOLDS is not None:
            assert arm == 'paper'
            control.threshold_red = THRESHOLDS['red']['threshold']
            control.threshold_stability = THRESHOLDS['stability']['threshold']
            control.audit_teacher = TEACHER_AUDIT
        row = dict(arm=arm, rng_before=base.tensor_sha(model.rng.get_state()), chunks=[],
            status='running', performance_eligible=False)
        base.state['runs'].append(row)
        base.state['active_arm'] = arm
        base.save()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = time.monotonic()
        with control.install() if control else contextlib.nullcontext():
            for index in range(base.ARGS.blocks):
                count = pipeline.get_num_output_frames(index)
                # Fixed current-input path for semantic qualification only.
                # Performance follow-up must use real independent arrivals.
                yaw = 0.0 if index < 8 else 0.02 * math.sin((index-8) / 4)
                pose = torch.eye(4, device='cuda').repeat(count, 1, 1)
                pose[..., 0, 0] = math.cos(yaw); pose[..., 0, 2] = math.sin(yaw)
                pose[..., 2, 0] = -math.sin(yaw); pose[..., 2, 2] = math.cos(yaw)
                camera = base.CamCtrlInput(poses=pose, world_scale=1.,
                    intrinsics=conditioning.base_intrinsics.repeat(count, 1).to('cuda'))
                video = pipeline.generate(index, cache, input=camera)
                cpu = video.cpu()
                pipeline.finalize(index, cache)
                torch.cuda.synchronize()
                assert torch.isfinite(cpu).all()
                chunk = dict(index=index, frames=count, sha256=base.tensor_sha(cpu),
                    finished_seconds=time.monotonic()-before)
                if control:
                    chunk['policy'] = control.rows[-1]
                    if SHADOW:
                        chunk['same_parent_sparse_errors'] = [r for r in control.direct_errors if r['chunk'] == index]
                    if arm.startswith('forced'):
                        torch.save(control.last_clean.cpu(), folder / f'latent{index}.pt')
                row['chunks'].append(chunk)
                if index % 4 == 0:
                    base.save()
                del video, cpu, camera, pose
        row.update(status='completed', elapsed_including_audit_seconds=time.monotonic()-before,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            rng_after=base.tensor_sha(model.rng.get_state()),
            cache_sha256=digest_cache(cache.transformer_cache))
        if control:
            row['mean_steps'] = sum(x['mean_steps'] for x in control.rows) / len(control.rows)
            if arm == 'calibration':
                row['calibration'] = control.export(folder)
        base.save()
        del cache, control
        gc.collect(); torch.cuda.empty_cache()
        return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--blocks', type=int, default=24)
    parser.add_argument('--scene', default='00', choices=['00', '01'])
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--only', choices=['paper','forced_sparse','native','all_active','calibration'])
    parser.add_argument('--shadow', action='store_true')
    parser.add_argument('--attention', choices=['sage','bf16_sdpa','bf16_flash'], default='sage')
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--thresholds', type=Path)
    parser.add_argument('--teacher-audit', action='store_true')
    parser.add_argument('--attention-profiles',type=Path,required=True)
    args = parser.parse_args()
    assert args.only == 'forced_sparse' and args.shadow and args.eager and args.attention == 'sage'
    frozen_dispatches = install_frozen_attention(args.attention_profiles,query_bucket=128)
    REFERENCE = args.reference
    ONLY, SHADOW = args.only, args.shadow
    THRESHOLDS = json.loads(args.thresholds.read_text()) if args.thresholds else None
    TEACHER_AUDIT = args.teacher_audit
    assert not TEACHER_AUDIT or (ONLY == 'paper' and THRESHOLDS is not None)
    assert THRESHOLDS is None or (args.scene == '01' and THRESHOLDS['scene'] == '00')
    assert not SHADOW or ONLY == 'forced_sparse'
    assert ONLY != 'calibration' or (args.scene == '00' and args.blocks == 36)
    if args.attention == 'bf16_sdpa':
        import lingbot.impl.transformer.impl.modules as attention_module
        def bf16_attention(query, key, value, use_tma=True, key_mean=None):
            return torch.nn.functional.scaled_dot_product_attention(
                query.transpose(1,2), key.transpose(1,2), value.transpose(1,2),
                dropout_p=0., is_causal=False).transpose(1,2)
        attention_module._call_sage_attention = bf16_attention
    elif args.attention == 'bf16_flash':
        from lingbot_bf16_attention_95 import install_attention
        install_attention()
    base.ARGS = argparse.Namespace(length=1, decoder='compiled', scene=args.scene,
        blocks=args.blocks, warmup=18, compare_native=False)
    original_config = base.config
    def config(a):
        cfg = base.derive_config(original_config(a), diffusion_model=dict(
            transformer=dict(compile_network=not args.eager)))
        return dataclasses.replace(cfg, decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'), use_compile=not args.eager, use_cuda_graph=False))
    base.config = config
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=base.SOURCE, text=True).strip() == base.COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=base.SOURCE, text=True).strip()
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    base.OUT = args.output
    assert base.OUT.is_relative_to(base.R/'runs')
    base.OUT.mkdir(exist_ok=False)
    base.state = dict(status='running_qualification', pid=os.getpid(), runs=[], rollouts=[],
        comparisons=[], scene=args.scene, blocks=args.blocks,
        purpose='Same-parent unpadded vs bucketed sparse forwards under common frozen Sage tiles; synthetic masks, no performance/quality claim.',
        sources={n:base.file_sha(Path(__file__).with_name(n)) for n in
            ['probe_bucketed_forcing_95.py','lingbot_speculative_forcing_95.py','lingbot_bucketed_forcing_95.py','lingbot_frozen_attention_95.py']},
        original_commit=base.COMMIT, local_latent_chunk=1, local_history_total=18,
        paper_latent_chunk=4, performance_eligible=False, quality_accepted=False)
    base.state.update(attention_profile_sha256=base.file_sha(args.attention_profiles),
                      single_arm=ONLY, same_parent_sparse_shadow=SHADOW,
                      attention=args.attention, eager=args.eager,
                      thresholds=THRESHOLDS,teacher_audit=TEACHER_AUDIT)
    base.save()
    app = Probe()
    try:
        with dynamo_config.patch(recompile_limit=64, fail_on_recompile_limit_hit=True,
                                 suppress_errors=False), base.continued_image_encoding():
            app.init(['--total-blocks',str(args.blocks),'--warmup-blocks','18',
                      '--no-ui','--seed','20261108'])
        base.state['status'] = 'completed_qualification_records'
        errors=base.state['runs'][0]['chunks']
        all_errors=[e['relative_rms'] for c in errors for e in c.get('same_parent_sparse_errors',[])]
        base.state['bucketed_qualification']=dict(max_relative_rms=max(all_errors),checks=len(all_errors),passed=max(all_errors)<.01,attention=[d.counters() for d in frozen_dispatches])
        base.state['active_arm'] = None
        if ONLY is not None:
            base.state['rollouts'] = base.state['rollouts'][:1]
            base.state['comparisons'] = []  # No independent repeats in single-arm diagnostic.
    except BaseException:
        base.state.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        app.close(); base.save()
