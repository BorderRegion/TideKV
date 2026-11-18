"""One published-history configuration, without a threshold or backend search.

Keep the local released sampler and precision unchanged. Qualify deferred
execution at 24 latent frames, then freeze hardware-only attention profiles
before three continuous screens. This is neither a timed trial nor a claim
to reproduce the author's H100 runtime or benchmark distribution.
"""
import argparse
import contextlib
import dataclasses
import gc
import json
import os
from pathlib import Path
import subprocess
import traceback

import torch
import torch._dynamo.config as dynamo_config
from flashdreams.infra.config import derive_config
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_candidate_checkpoint_01 import cache_digest
from lingbot_chunk_bucketed_95 import ChunkBucketedForcing
from lingbot_chunk_frozen_attention_95 import freeze_profiles, install
from lingbot_clean_first_split_95 import CleanFirstSplit
from lingbot_merged_pipeline_95 import MergedPipeline
import probe_merged_pipeline_95 as preparation
import probe_lingbot_short_chunk_01 as base


class Probe(preparation.Probe):
    @torch.no_grad()
    def init(self, commandline_args):
        base.LingbotCam2VApplication.init(self, commandline_args)
        conditioning = base.resolve_lingbot_conditioning(dict(
            image_path=base.A/'examples'/base.ARGS.scene/'image.jpg',
            intrinsic_path=base.A/'examples'/base.ARGS.scene/'intrinsics.npy',
            prompt_path=base.A/'examples'/base.ARGS.scene/'prompt.txt',
            world_scale=1., pixel_height=480, pixel_width=832), transformer_len_t=4)
        metadata = json.loads((base.R/'runs/lingbot_text_preparation_01/status.json').read_text())
        artifact = next(x for x in metadata['outputs'] if x['scene'] == base.ARGS.scene)
        assert base.file_sha(Path(artifact['path'])) == artifact['sha256']
        text = torch.load(artifact['path'], map_location='cpu', weights_only=True)
        assert text['prompt'] == conditioning.prompt
        torch.manual_seed(20261108)
        self._pipeline = self.pipeline_config.setup().to('cuda').eval()
        image = base.load_first_frame_tensor(conditioning.first_frame_path, pixel_height=480,
            pixel_width=832, device=torch.device('cuda'), dtype=self.defaults.first_frame_dtype,
            interpolation=self.defaults.first_frame_interpolation, install_hint=self.defaults.install_hint)
        prepared, evidence = base.prepare_image_encoder(self._pipeline.encoder.i2v_encoder, image)
        self._pipeline.encoder.i2v_encoder = prepared
        self.text, self.conditioning, self.image = text, conditioning, image
        t = self._pipeline.diffusion_model.transformer
        assert (t.config.len_t,t.config.sink_size_t,t.config.window_size_t,
                t.config.reference_noise_steps) == (4,6,18,48)
        scheduler = self._pipeline.diffusion_model.scheduler
        base.state['image_preparation'] = evidence
        base.state['actual_sampler'] = dict(timesteps=scheduler.denoising_step_list.tolist(),
            sigmas=scheduler.denoising_sigmas.tolist(),
            scope='Unchanged released local sampler; paper prints ideal shifted floating timesteps.')
        base.save()
        self.pair = CleanFirstSplit(getattr(t.network,'_orig_mod',t.network),
                                   dynamic=t.config.compile_dynamic)
        # Existing actual-model serial/deferred dependency check. Its native
        # prefix also encounters all six full-query cache lengths, including
        # the two missing 31200/37440-key hardware profiles.
        self.qualify()
        profiles = freeze_profiles(Path(os.environ['TRITON_CACHE_DIR']))
        full_keys = {row['key'][2] for rows in profiles['kernels'].values()
                     for row in rows if row['key'][1] == 6240}
        assert {31200,37440}.issubset(full_keys), sorted(full_keys)
        profile_path = base.OUT/'frozen_attention_profiles.json'
        assert not profile_path.exists()
        profile_path.write_text(json.dumps(profiles,indent=2)+'\n')
        base.state['hardware_profiles'] = dict(path=str(profile_path),
            sha256=base.file_sha(profile_path),full_query_key_lengths=sorted(full_keys),
            policy='Measured hardware tiles only; no output-quality or policy-based selection.')
        self.dispatches = install(profile_path,query_bucket=128)
        base.save()
        for arm in PROTOCOL['arms']:
            gc.collect();torch.cuda.empty_cache()
            self.continuous(arm)

    def new_cache(self):
        cache = super().new_cache()
        kv = cache.transformer_cache.network_cache.block_caches[0].self_attn
        layout = dict(k_shape=list(kv._k.shape),v_shape=list(kv._v.shape),
                      k_stride=list(kv._k.stride()),v_stride=list(kv._v.stride()))
        assert kv._k.shape[1] == kv._v.shape[1] == 37440
        if 'cache_layout' in base.state:
            assert base.state['cache_layout'] == layout
        else:
            base.state['cache_layout'] = layout;base.save()
        return cache

    def continuous(self, arm):
        p=self._pipeline;c=self.new_cache();t=p.diffusion_model.transformer
        row=dict(arm=arm,chunks=[],human_quality_accepted=False)
        base.state['runs'].append(row)
        base.state.update(active_phase='continuous_screen',active_arm=arm);base.save()
        videos=[]
        with contextlib.ExitStack() as stack:
            merged=stack.enter_context(MergedPipeline(p,c,pair=self.pair).install())
            method=None
            if arm != 'native_merged':
                method=ChunkBucketedForcing(t,p.diffusion_model.scheduler,
                    mode='prefix' if arm=='prefix1_merged' else 'paper',frames=4,
                    sink_frames=6,window_frames=18,prefix_steps=1)
                method.collect_score_summary=True
                stack.enter_context(method.install())
            for i,yaw in enumerate(PROTOCOL['yaw_by_chunk']):
                base.state['active_chunk']=i;base.save()
                video=p.generate(i,c,input=self.camera(i,yaw)).cpu()
                assert torch.isfinite(video).all() and torch.isfinite(c.final_state.clean_latent).all()
                videos.append(video)
                row['chunks'].append(dict(index=i,yaw=yaw,frames=len(video),
                    RGB_sha256=base.tensor_sha(video),latent_sha256=base.tensor_sha(c.final_state.clean_latent),
                    policy=dict(method.rows[-1]) if method else None,
                    verifier_history_frames=len(method.history) if method else None))
                if method:assert len(method.history) <= 24
                merged.defer()
                if i==0:
                    row['initial_noise_sha256']=base.tensor_sha(c.transformer_cache.reference_noise_bank)
                    row['image_sha256']=base.tensor_sha(self.image)
                    assert row['initial_noise_sha256']==PROTOCOL['initial_noise_sha256']
                    assert row['image_sha256']==PROTOCOL['image_sha256']
            merged.drain()
            row.update(merged_pairs=merged.merged_pairs,final_drains=merged.drains)
            assert merged.merged_pairs==15 and merged.drains==1
        row['rng_after']=base.tensor_sha(p.diffusion_model.rng.get_state())
        row['final_cache_digest']=cache_digest(c)
        row['final_metadata']=[[b.self_attn._prev_chunk_idx,b.self_attn._curr_chunk_idx,b.self_attn._n_cached]
            for b in c.transformer_cache.network_cache.block_caches]
        assert all(x[0]==15 and x[1] is None for x in row['final_metadata'])
        combined=torch.cat(videos);assert combined.shape==(253,3,480,832)
        preview=base.OUT/(arm+'_offline_30fps.mp4')
        base.write_video_tensor(combined,preview,fps=30,layout='tchw')
        row['offline_preview']=dict(path=str(preview),sha256=base.file_sha(preview),
            bytes=preview.stat().st_size,scope='Offline playback rate, not generation FPS.')
        samples=base.OUT/(arm+'_fixed_frames_remote_only.pt')
        torch.save(combined[PROTOCOL['sample_frames']],samples)
        row['fixed_frames']=dict(path=str(samples),frames=PROTOCOL['sample_frames'],sha256=base.file_sha(samples))
        base.state['attention_dispatch']=[d.counters() for d in self.dispatches]
        assert all(d.forbidden_bench_calls==0 for d in self.dispatches)
        base.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    args=parser.parse_args();PROTOCOL=json.loads(args.protocol.read_text())
    assert PROTOCOL['arms']==['native_merged','tf_merged','prefix1_merged']
    assert len(PROTOCOL['yaw_by_chunk'])==16 and PROTOCOL['window_frames']==18
    torch.set_num_threads(1)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    base.ARGS=argparse.Namespace(length=4,decoder='compiled',scene='01',blocks=48,warmup=0,compare_native=False)
    original_config=base.config
    def config(a):
        c=derive_config(original_config(a),name='lingbot-published-history-screen',
                        diffusion_model=dict(transformer=dict(window_size_t=18)))
        return dataclasses.replace(c,decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output
    assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='starting_paper_window',pid=os.getpid(),runs=[],protocol=PROTOCOL,
        protocol_sha256=base.file_sha(args.protocol),application_FPS=False,human_quality_accepted=False,
        retry_qualification=False,independent_input_arrivals=False,external_author_implementation=False,
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in PROTOCOL['sources_sha256']})
    assert base.state['source_sha256']==PROTOCOL['sources_sha256']
    base.save();app=Probe()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','0','--no-ui','--seed','20261108'])
        assert len({r['rng_after'] for r in base.state['runs']})==1
        base.state.update(status='completed_paper_window',active_phase=None,active_arm=None)
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc());raise
    finally:
        app.close();base.save()
