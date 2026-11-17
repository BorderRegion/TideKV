"""Four-latent native/row-undo/readset full-model recovery qualification.

Uninterrupted matching policy is the semantic reference. Injected rejection
is a mechanism test, not an observed quality-failure rate. No performance
timing. Reuse the prior one-frame protocol, adapted to the first full-cache
position (index5) and a four-frame evicted-row journal. Default paper policy
uses unchanged published thresholds; forced masks are only a separate explicit
qualification option, never an external algorithm performance result.
"""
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
from lingbot_chunk_forcing_v2_95 import SpeculativeForcing
from lingbot_chunk_retry_95 import NativePositionRetryCheckpoint as FreshRetryCheckpoint, RetainedRollRegistry, FreshRowCheckpoint
from lingbot_kv_journal_01 import JournalRegistry
import probe_lingbot_short_chunk_01 as base


def final_hashes(cache,method):
    tc=cache.transformer_cache
    result={}
    for i,b in enumerate(tc.network_cache.block_caches):
        k=b.self_attn
        for name,tensor in [('K',k._k),('V',k._v),('camera_scale',b.camera_scale),
                            ('camera_shift',b.camera_shift),('key_history_sum',b.key_history_sum)]:
            result[f'block{i}.{name}']=base.tensor_sha(tensor)
        result[f'block{i}.metadata']=[k._n_cached,k._prev_chunk_idx,k._curr_chunk_idx,
                                     b.key_history_chunk,b.key_history_length]
    result['pipeline_metadata']=[cache.autoregressive_index,tc.autoregressive_index,
                                 tc.camera_cache_chunk_idx,cache.encoder_cache.i2v.position,
                                 cache.encoder_cache.i2v.next_index]
    for name,tensor in [('camera_last_pose',cache.encoder_cache.camera_last_pose),
                        ('rope_freqs',tc.rope_freqs),('reference_noise_bank',tc.reference_noise_bank),
                        ('TF_reference',method.reference),('TF_last_clean',method.last_clean)]:
        result[name]=base.tensor_sha(tensor)
    result['TF_history']=[base.tensor_sha(t) for t in method.history]
    result['decoder']={str(k):base.tensor_sha(v) for k,v in cache.decoder_cache.dec_state.items()}
    return result


class Probe(base.ShortChunk):
    def rollout(self,trial,kind,text,conditioning,image):
        if trial:return base.state['runs'][0]
        torch.set_num_threads(1)
        pipe=self._pipeline;model=pipe.diffusion_model
        assert model.transformer.config.reference_noise_steps==48
        assert model.transformer.config.len_t==4
        assert (model.transformer.config.sink_size_t,model.transformer.config.window_size_t)==(6,12)
        assert model.config.context_noise==0
        base.state['actual_reference_noise_steps']=48
        base.state['initial_noise_latents']=192
        native_outputs=[]
        def camera_for(index,offset=0.):
            count=pipe.get_num_output_frames(index)
            angle=offset
            poses=torch.eye(4,device='cuda').repeat(count,1,1)
            poses[...,0,0]=math.cos(angle);poses[...,0,2]=math.sin(angle)
            poses[...,2,0]=-math.sin(angle);poses[...,2,2]=math.cos(angle)
            return base.CamCtrlInput(poses=poses,world_scale=1.,
                intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))
        for arm in ['native_tf','row_retry_tf','fresh_retry_tf']:
            torch.manual_seed(20261108);model._rng=None
            pipe.text_encoder=base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
            cache=pipe.initialize_cache(text=[conditioning.prompt],image=image)
            method=SpeculativeForcing(model.transformer,model.scheduler,mode=POLICY,frames=4,
                                      sink_frames=6,window_frames=12)
            assert (method.threshold_red,method.threshold_stability)==(.375,.300)
            method.collect_score_summary=False
            row=dict(arm=arm,status='running',rng_before=base.tensor_sha(model.rng.get_state()),
                     chunks=[],rejections=[])
            base.state['runs'].append(row);base.state['active_arm']=arm;base.save()
            with method.install(), JournalRegistry() as registry, RetainedRollRegistry():
                def checkpoint_for(index):
                    return FreshRowCheckpoint(pipe,cache,method,index,registry) if arm=='row_retry_tf' else FreshRetryCheckpoint(pipe,cache,method,index)
                for index in range(8):
                    if arm!='native_tf' and index in {5,6,7}:
                        # The changed camera is an explicit current-input test,
                        # not a prediction or a timed arrival-policy experiment.
                        for rejection in range(2):
                            checkpoint=checkpoint_for(index)
                            failed=pipe.generate(index,cache,input=camera_for(index,.1+.03*rejection))
                            checkpoint.abort(poison_dead_tail=True)
                            row['rejections'].append(dict(index=index,rejection=rejection,
                                dead_tail_poisoned=True,private_KV_copy_bytes=checkpoint.private_KV_copy_bytes,
                                recovery_KV_copy_bytes=getattr(checkpoint,'recovery_KV_copy_bytes',0),
                                auxiliary_snapshot_bytes=checkpoint.auxiliary_snapshot_bytes,
                                rng_snapshot_bytes=checkpoint.rng_snapshot_bytes))
                            del failed,checkpoint
                    checkpoint=(checkpoint_for(index)
                                if arm!='native_tf' and index>=5 else None)
                    video=pipe.generate(index,cache,input=camera_for(index))
                    cpu=video.cpu();latent=method.last_clean.detach().cpu()
                    assert video.shape==(13 if index==0 else 16,3,480,832)
                    assert torch.isfinite(cpu).all() and torch.isfinite(latent).all()
                    if index==0:
                        bank=cache.transformer_cache.reference_noise_bank
                        assert list(bank.shape)==[192,16,60,104]
                        row['initial_noise_sha256']=base.tensor_sha(bank)
                        row['image_sha256']=base.tensor_sha(image)
                        assert row['initial_noise_sha256']=='9fa61cf6729ac3ec8c51d46c72b7f32d3603d0accba9b4431569c88480784db1'
                        assert row['image_sha256']=='fa06db413438e686e9719854adb119d60007b8bf0c82d83007494387c7ed00ab'
                    pipe.finalize(index,cache)
                    if checkpoint is not None:checkpoint.commit()
                    item=dict(index=index,sha256=base.tensor_sha(cpu),latent_sha256=base.tensor_sha(latent),
                              policy=method.rows[-1])
                    row['chunks'].append(item)
                    if arm=='native_tf':native_outputs.append((cpu,latent))
                    else:
                        ref=base.state['runs'][0]['chunks'][index]
                        item['RGB_exact']=item['sha256']==ref['sha256']
                        item['latent_exact']=item['latent_sha256']==ref['latent_sha256']
                        item['policy_exact']=item['policy']==ref['policy']
                        if not all(item[k] for k in ['RGB_exact','latent_exact','policy_exact']):
                            path=base.OUT/(arm+'_first_mismatch_remote_only.pt')
                            torch.save(dict(index=index,native=native_outputs[index],retry=(cpu,latent)),path)
                            base.state['first_mismatch_remote_only']=str(path);base.save()
                            raise RuntimeError(arm+' qualification mismatch at '+str(index))
                    if index%4==0 or index in {5,6,7}:base.state['active_chunk']=index;base.save()
                    del video,cpu,latent,checkpoint
            torch.cuda.synchronize()
            row.update(status='completed',rng_after=base.tensor_sha(model.rng.get_state()),
                       state_hashes=final_hashes(cache,method),TF_rows=len(method.rows))
            if arm!='native_tf':
                ref=base.state['runs'][0]
                q=dict(all_outputs_and_policies_exact=all(all(c[k] for k in ['RGB_exact','latent_exact','policy_exact']) for c in row['chunks']),
                    final_KV_auxiliary_and_TF_exact=ref['state_hashes']==row['state_hashes'],
                    RNG_before_exact=ref['rng_before']==row['rng_before'],
                    RNG_after_exact=ref['rng_after']==row['rng_after'],
                    accepted_rows_exact=ref['TF_rows']==row['TF_rows']==8,
                    six_poisoned_retries=len(row['rejections'])==6)
                q['passed']=all(q.values());row['qualification']=q; base.state.setdefault('qualifications',{})[arm]=q
                assert q['passed'],q
            base.save();del cache,method;gc.collect();torch.cuda.empty_cache()
        return base.state['runs'][0]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--policy',choices=['paper','forced'],default='paper')
    args=p.parse_args();POLICY=args.policy
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    base.ARGS=argparse.Namespace(length=4,decoder='compiled',scene='01',blocks=48,warmup=0,compare_native=False)
    original=base.config
    def config(a):return dataclasses.replace(original(a),decoder=TaehvVAEDecoderConfig(
        checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output;assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='running_fourframe_recovery_qualification',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
        performance_eligible=False,human_quality_accepted=False,original_commit=base.COMMIT,
        frames_per_chunk=4,accepted_chunks=8,policy=POLICY,decoder='existing lighttaew2_1',
        contract='One unpublished mature candidate, P1 maintenance, same-position dense-first retry. Injected rejects before clean finalize; no changed publication or future input prediction.',
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in ['probe_chunk_recovery_model_95.py','lingbot_chunk_retry_95.py','lingbot_retry_position_95.py',
            'lingbot_candidate_checkpoint_01.py','lingbot_chunk_forcing_v2_95.py','lingbot_kv_journal_01.py']})
    base.save();app=Probe()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','0','--no-ui','--seed','20261108'])
        base.state.update(status='completed_fourframe_recovery_qualification',rollouts=[],comparisons=[])
    except BaseException:base.state.update(status='failed',error=traceback.format_exc());raise
    finally:app.close();base.save()
