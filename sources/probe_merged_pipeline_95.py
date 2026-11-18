"""Finite actual-pipeline qualification and continuous quality diagnostic.

Native and TF use the same clean/first adapter. No new recovery, FPS, display,
or independent input-arrival claim. Original source is never modified.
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
import traceback
from types import SimpleNamespace

import torch
import torch._dynamo.config as dynamo_config
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_candidate_checkpoint_01 import cache_digest
from lingbot_chunk_bucketed_95 import ChunkBucketedForcing
from lingbot_chunk_frozen_attention_95 import install as install_frozen_attention
from lingbot_clean_first_split_95 import CleanFirstSplit
from lingbot_host_reference_95 import HostParentReference
from lingbot_merged_pipeline_95 import MergedPipeline
from probe_clean_first_split_95 import difference
import probe_lingbot_short_chunk_01 as base


class Probe(base.ShortChunk):
    @torch.no_grad()
    def init(self, commandline_args):
        # Reuse preparation, but not ShortChunk.init's three-rollout reporter.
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
        base.state['image_preparation'] = evidence
        base.save()
        self.text, self.conditioning, self.image = text, conditioning, image
        t = self._pipeline.diffusion_model.transformer
        assert (t.config.len_t,t.config.sink_size_t,t.config.window_size_t,t.config.reference_noise_steps) == (4,6,12,48)
        raw = getattr(t.network, '_orig_mod', t.network)
        self.pair = CleanFirstSplit(raw, dynamic=t.config.compile_dynamic)
        self.qualify()
        for arm in PROTOCOL['arms']:
            gc.collect();torch.cuda.empty_cache()
            self.continuous(arm)

    def new_cache(self):
        p = self._pipeline
        torch.manual_seed(20261108);p.diffusion_model._rng = None
        p.text_encoder = base.PreparedPromptEncoder(self.text['prompt'], self.text['embedding']).to('cuda')
        return p.initialize_cache(text=[self.conditioning.prompt], image=self.image)

    def camera(self, index, yaw):
        n = self._pipeline.get_num_output_frames(index)
        poses = torch.eye(4,device='cuda').repeat(n,1,1)
        poses[...,0,0]=poses[...,2,2]=math.cos(yaw)
        poses[...,0,2]=math.sin(yaw);poses[...,2,0]=-math.sin(yaw)
        return base.CamCtrlInput(poses=poses, world_scale=1.,
            intrinsics=self.conditioning.base_intrinsics.repeat(n,1).to('cuda'))

    def qualify(self):
        p=self._pipeline;c=self.new_cache()
        base.state.update(active_phase='pipeline_same_parent',qualification={});base.save()
        for i in range(6):
            p.generate(i,c,input=self.camera(i,0.))
            if i<5:p.finalize(i,c)
        dummy=SimpleNamespace(active=None,audit_teacher=False,history=[],reference=None,
            last_clean=None,last_cache=None,rows=[])
        parent=HostParentReference(p,c,dummy)
        base.state['diagnostic_host_backup_bytes']=parent.host_bytes
        def run(mode):
            parent.restore()
            if mode == 'native':
                p.finalize(5,c)
                video=p.generate(6,c,input=self.camera(6,.12))
            else:
                with MergedPipeline(p,c,mode=mode,pair=self.pair).install() as merged:
                    merged.defer()
                    video=p.generate(6,c,input=self.camera(6,.12))
                    assert merged.merged_pairs==1 and merged.pending is None
            return video.cpu(),c.final_state.clean_latent.cpu(),cache_digest(c),base.tensor_sha(p.diffusion_model.rng.get_state())
        try:
            run('native')  # fixed warm call
            reference=run('native')
            for mode in ['native','serial','batched']:
                observed=run(mode)
                result=dict(RGB=difference(reference[0],observed[0]),latent=difference(reference[1],observed[1]),
                    full_cache_digest_equal=reference[2]==observed[2],rng_equal=reference[3]==observed[3])
                base.state['qualification'][mode]=result;base.save()
                assert result['RGB']['finite'] and result['latent']['finite'] and result['rng_equal']
                if mode!='batched':
                    assert result['RGB']['equal'] and result['latent']['equal'] and result['full_cache_digest_equal'],mode
            base.state['deferred_serial_integration_exact']=True;base.save()
        finally:
            parent.release()
        del c

    def continuous(self,arm):
        p=self._pipeline;c=self.new_cache();t=p.diffusion_model.transformer
        merged= None if arm.endswith('_serial') else MergedPipeline(p,c,pair=self.pair)
        row=dict(arm=arm,chunks=[],human_quality_accepted=False)
        base.state['runs'].append(row)
        base.state.update(active_phase='continuous_screen',active_arm=arm);base.save()
        videos=[]
        with contextlib.ExitStack() as stack:
            if merged:stack.enter_context(merged.install())
            method=None
            if arm.startswith('tf_'):
                # Construct after the common wrapper so first-pass capture
                # delegates to the shared execution path too.
                method=ChunkBucketedForcing(t,p.diffusion_model.scheduler,mode='paper',frames=4)
                method.collect_score_summary=False
                stack.enter_context(method.install())
            for i,yaw in enumerate(PROTOCOL['yaw_by_chunk']):
                base.state['active_chunk']=i;base.save()
                video=p.generate(i,c,input=self.camera(i,yaw)).cpu()
                assert torch.isfinite(video).all()
                assert torch.isfinite(c.final_state.clean_latent).all()
                videos.append(video)
                row['chunks'].append(dict(index=i,yaw=yaw,frames=len(video),RGB_sha256=base.tensor_sha(video),
                    latent_sha256=base.tensor_sha(c.final_state.clean_latent),
                    policy=dict(method.rows[-1]) if method else None))
                if merged:merged.defer()
                else:p.finalize(i,c)
                if i==0:
                    row['initial_noise_sha256']=base.tensor_sha(c.transformer_cache.reference_noise_bank)
                    row['image_sha256']=base.tensor_sha(self.image)
                    assert row['initial_noise_sha256']==PROTOCOL['initial_noise_sha256']
                    assert row['image_sha256']==PROTOCOL['image_sha256']
            if merged:
                merged.drain()
                row.update(merged_pairs=merged.merged_pairs,final_drains=merged.drains)
                assert merged.merged_pairs==len(videos)-1 and merged.drains==1
        row['rng_after']=base.tensor_sha(p.diffusion_model.rng.get_state())
        row['final_cache_digest']=cache_digest(c)
        row['final_metadata']=[[b.self_attn._prev_chunk_idx,b.self_attn._curr_chunk_idx,b.self_attn._n_cached]
            for b in c.transformer_cache.network_cache.block_caches]
        assert all(x[0]==len(videos)-1 and x[1] is None for x in row['final_metadata'])
        combined=torch.cat(videos)
        preview=base.OUT/(arm+'_offline_30fps.mp4')
        base.write_video_tensor(combined,preview,fps=30,layout='tchw')
        row['offline_preview']=dict(path=str(preview),sha256=base.file_sha(preview),bytes=preview.stat().st_size,
            scope='Offline playback; not generated FPS or input-response timing.')
        samples=base.OUT/(arm+'_fixed_frames_remote_only.pt')
        torch.save(combined[PROTOCOL['sample_frames']],samples)
        row['fixed_frames']=dict(path=str(samples),frames=PROTOCOL['sample_frames'],sha256=base.file_sha(samples))
        base.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--attention-profiles',type=Path,required=True)
    args=parser.parse_args();PROTOCOL=json.loads(args.protocol.read_text())
    torch.set_num_threads(1)
    assert PROTOCOL['arms']==['native_serial','native_merged','tf_serial','tf_merged']
    assert len(PROTOCOL['yaw_by_chunk'])==16
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    dispatch=install_frozen_attention(args.attention_profiles,query_bucket=128)
    base.ARGS=argparse.Namespace(length=4,decoder='compiled',scene='01',blocks=48,warmup=0,compare_native=False)
    original_config=base.config
    def config(a):
        return dataclasses.replace(original_config(a),decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output
    assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='starting_merged_pipeline',pid=os.getpid(),runs=[],protocol=PROTOCOL,
        protocol_sha256=base.file_sha(args.protocol),application_FPS=False,human_quality_accepted=False,
        retry_qualification=False,independent_input_arrivals=False,external_author_implementation=False,
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in PROTOCOL['sources_sha256']})
    assert base.state['source_sha256']==PROTOCOL['sources_sha256']
    base.save();app=Probe()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','0','--no-ui','--seed','20261108'])
        base.state.update(status='completed_merged_pipeline',active_phase=None,active_arm=None)
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc());raise
    finally:
        base.state['attention_dispatch']=[d.counters() for d in dispatch]
        app.close();base.save()
