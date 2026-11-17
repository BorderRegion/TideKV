"""Finite paired fullmodel qualification of the exact Vstorage transformation."""
import argparse
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import traceback
import torch
import torch._dynamo.config as dynamo_config
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_bucketed_forcing_95 import BucketedForcing
from lingbot_frozen_attention_95 import install as install_frozen_attention
from lingbot_ring_value_95 import RingForcing,install_attention,install_cache,logical_value_cpu
import probe_lingbot_short_chunk_01 as base


class Probe(base.ShortChunk):
    def rollout(self,trial,kind,text,conditioning,image):
        if trial:return base.state['runs'][0]
        pipe=self._pipeline;model=pipe.diffusion_model
        assert model.transformer.config.reference_noise_steps==192
        base.state['actual_reference_noise_steps']=model.transformer.config.reference_noise_steps
        install_attention(model.transformer)
        native_outputs=[]
        saved_mismatch=False
        for arm in ['native_tf','ring_tf']:
            torch.manual_seed(20261108);model._rng=None
            pipe.text_encoder=base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
            cache=pipe.initialize_cache(text=[conditioning.prompt],image=image)
            if arm=='ring_tf':install_cache(cache.transformer_cache)
            cls=RingForcing if arm=='ring_tf' else BucketedForcing
            method=cls(model.transformer,model.scheduler,mode='paper')
            method.threshold_red=THRESHOLDS['red']['threshold'];method.threshold_stability=THRESHOLDS['stability']['threshold']
            method.collect_score_summary=False
            row=dict(arm=arm,status='running',rng_before=base.tensor_sha(model.rng.get_state()),chunks=[])
            base.state['runs'].append(row);base.state['active_arm']=arm;base.save()
            with method.install():
                for index in range(32):
                    count=pipe.get_num_output_frames(index)
                    pose=torch.eye(4,device='cuda').repeat(count,1,1)
                    pose[...,0,0]=math.cos(0.);pose[...,0,2]=math.sin(0.)
                    pose[...,2,0]=-math.sin(0.);pose[...,2,2]=math.cos(0.)
                    camera=base.CamCtrlInput(poses=pose,world_scale=1.,intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))
                    video=pipe.generate(index,cache,input=camera);cpu=video.cpu()
                    latent_sha=base.tensor_sha(method.last_clean)
                    if arm=='native_tf':native_outputs.append((cpu,method.last_clean.detach().cpu()))
                    pipe.finalize(index,cache)
                    row['chunks'].append(dict(index=index,frames=count,sha256=base.tensor_sha(cpu),latent_sha256=latent_sha,
                                               policy=method.rows[-1]))
                    if arm=='ring_tf':
                        ref=base.state['runs'][0]['chunks'][index]
                        row['chunks'][-1]['paired_RGB_exact']=row['chunks'][-1]['sha256']==ref['sha256']
                        row['chunks'][-1]['paired_latent_exact']=latent_sha==ref['latent_sha256']
                        if not row['chunks'][-1]['paired_RGB_exact'] or not row['chunks'][-1]['paired_latent_exact']:
                            expected_rgb,expected_latent=native_outputs[index]
                            observed_latent=method.last_clean.detach().cpu()
                            def relative(a,b):return float((a.float()-b.float()).square().mean().sqrt()/a.float().square().mean().sqrt().clamp_min(1e-8))
                            row['chunks'][-1]['RGB_relative_RMS']=relative(expected_rgb,cpu)
                            row['chunks'][-1]['latent_relative_RMS']=relative(expected_latent,observed_latent)
                            if not saved_mismatch:
                                path=base.OUT/'first_mismatch.pt'
                                torch.save(dict(index=index,native_RGB=expected_rgb,ring_RGB=cpu,
                                    native_latent=expected_latent,ring_latent=observed_latent),path)
                                base.state['first_mismatch_remote_only']=str(path);saved_mismatch=True
                    if index%4==0:base.state['active_chunk']=index;base.save()
                    del video,cpu,camera,pose
            torch.cuda.synchronize()
            state_hashes={}
            for i,b in enumerate(cache.transformer_cache.network_cache.block_caches):
                state_hashes[f'{i}.K']=base.tensor_sha(b.self_attn._k)
                state_hashes[f'{i}.V_logical']=base.tensor_sha(logical_value_cpu(b.self_attn))
                for name in ['camera_scale','camera_shift','key_history_sum']:
                    state_hashes[f'{i}.{name}']=base.tensor_sha(getattr(b,name))
            row.update(status='completed',rng_after=base.tensor_sha(model.rng.get_state()),state_hashes=state_hashes,
                       noise_bank_sha256=base.tensor_sha(cache.transformer_cache.reference_noise_bank))
            if arm=='ring_tf':
                ref=base.state['runs'][0]
                qualification=dict(RGB_all_exact=all(c['paired_RGB_exact'] for c in row['chunks']),
                    latent_all_exact=all(c['paired_latent_exact'] for c in row['chunks']),
                    policies_all_exact=all(a['policy']==b['policy'] for a,b in zip(ref['chunks'],row['chunks'])),
                    full_logical_KV_and_auxiliary_exact=ref['state_hashes']==state_hashes,
                    RNG_before_exact=ref['rng_before']==row['rng_before'],RNG_after_exact=ref['rng_after']==row['rng_after'],
                    reference_noise_bank_exact=ref['noise_bank_sha256']==row['noise_bank_sha256'])
                qualification['passed']=all(qualification.values());base.state['qualification']=qualification
            base.save();del cache,method;gc.collect();torch.cuda.empty_cache()
        return base.state['runs'][0]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--thresholds',type=Path,required=True)
    p.add_argument('--attention-profiles',type=Path,required=True);args=p.parse_args()
    THRESHOLDS=json.loads(args.thresholds.read_text())
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    DISPATCHES=install_frozen_attention(args.attention_profiles,query_bucket=128)
    base.ARGS=argparse.Namespace(length=1,decoder='compiled',scene='01',blocks=192,warmup=18,compare_native=False)
    original_config=base.config
    def config(a):return dataclasses.replace(original_config(a),decoder=TaehvVAEDecoderConfig(
        checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output;assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='running_ring_qualification',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
        performance_eligible=False,human_quality_accepted=False,original_commit=base.COMMIT,
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in ['probe_ring_model_95.py','lingbot_ring_value_95.py',
            'lingbot_bucketed_forcing_95.py','lingbot_speculative_forcing_95.py','lingbot_frozen_attention_95.py']})
    base.save();app=Probe()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','192','--warmup-blocks','18','--no-ui','--seed','20261108'])
        base.state.update(status='completed_ring_qualification',rollouts=[],comparisons=[])
    except BaseException:base.state.update(status='failed',error=traceback.format_exc());raise
    finally:app.close();base.save()
