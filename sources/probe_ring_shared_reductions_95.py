"""Compiled prefix snapshots isolate the first arithmetic divergence.

Untimed diagnostic. Observe existing custom-op backends without changing the
compiled network source; raw tensors remain on the5080.
"""
import argparse
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import traceback
import torch
import torch._dynamo.config as dynamo_config
import torch._inductor.config as inductor_config
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot.impl.transformer.impl.modules import _call_sage_attention
from lingbot_bucketed_forcing_95 import BucketedForcing
from lingbot_frozen_attention_95 import install as install_frozen_attention
import lingbot_ring_value_95 as ring
import probe_lingbot_short_chunk_01 as base
import instrument_compiled_prefix_args_95 as prefix
import lingbot_shared_reductions_95 as shared


def relative(a,b):
    if a is None or b is None:return None
    if a.shape!=b.shape:return None
    return float((a.float()-b.float()).square().mean().sqrt()/a.float().square().mean().sqrt().clamp_min(1e-8))


class Capture:
    def predict(self,**kwargs):
        self.forward_inputs.append(kwargs['network_input'].detach().cpu())
        result=super().predict(**kwargs)
        self.forward_outputs.append(result.detach().cpu())
        return result


class Native(Capture,BucketedForcing):pass
class Circular(Capture,ring.RingForcing):pass


class Probe(base.ShortChunk):
    def rollout(self,trial,kind,text,conditioning,image):
        if trial:return base.state['runs'][0]
        # Discard app startup graphs specialized from other chunk lengths.
        # Both paths now compile from the same actual one-chunk workload.
        torch._dynamo.reset()
        base.state['compiler_startup_graphs_reset']=True
        base.state['fx_graph_cache_enabled']=inductor_config.fx_graph_cache
        assert not inductor_config.fx_graph_cache
        shared.install()
        torch.set_num_threads(1)
        pipe=self._pipeline;model=pipe.diffusion_model
        assert model.transformer.config.reference_noise_steps==192
        ring.install_attention(model.transformer)
        native_key='cuda' if 'cuda' in _call_sage_attention._backend_fns else None
        ring_key='cuda' if 'cuda' in ring.ring_sage._backend_fns else None
        native_backend=_call_sage_attention._backend_fns[native_key]
        ring_backend=ring.ring_sage._backend_fns[ring_key]
        base.state['observed_backend_keys']=dict(native=native_key,ring=ring_key)
        reference=[];observations=[];current={};outputs={};saved_layer=False
        def observe(which,original):
            def call(*a,**kw):
                nonlocal saved_layer
                prefix.stop()
                out=original(*a,**kw)
                if not current.get('collect'):return out
                mean=a[4] if which=='native' else a[6]
                tensors={name:t.detach().cpu() if t is not None else None
                    for name,t in [('Q',a[0]),('K',a[1]),('V',a[2]),('mean',mean),('output',out)]}
                index=len(observations)
                row=dict(call=index,backend=which,shape=list(a[0].shape),V_stride=list(a[2].stride()))
                if current['arm']=='native_cold':reference.append(tensors)
                elif index<len(reference):
                    ref=reference[index]
                    row['exact']={k:(ref[k] is None and v is None) or (ref[k] is not None and v is not None and torch.equal(ref[k],v)) for k,v in tensors.items()}
                    row['relative_RMS']={k:relative(ref[k],v) for k,v in tensors.items()}
                    if current['arm']=='native_repeat':reference[index]=tensors
                    if current['arm']=='ring' and not all(row['exact'].values()) and not saved_layer:
                        path=base.OUT/'first_attention_boundary_difference.pt'
                        torch.save(dict(call=index,native=ref,ring=tensors),path)
                        base.state['first_boundary_difference_remote_only']=str(path);saved_layer=True
                if which=='ring':
                    teacher=native_backend(a[0],a[1],a[2],True,mean).detach().cpu()
                    row['same_input_native_attention_exact']=torch.equal(teacher,tensors['output'])
                    row['same_input_native_attention_relative_RMS']=relative(teacher,tensors['output'])
                observations.append(row)
                return out
            return call
        _call_sage_attention._backend_fns[native_key]=observe('native',native_backend)
        ring.ring_sage._backend_fns[ring_key]=observe('ring',ring_backend)
        try:
            for arm in ['native_cold','native_repeat','ring','native_after']:
                shared.set_arm(arm)
                current.update(arm=arm,collect=False);observations=[]
                torch.manual_seed(20261108);model._rng=None
                pipe.text_encoder=base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
                cache=pipe.initialize_cache(text=[conditioning.prompt],image=image)
                if arm=='ring':ring.install_cache(cache.transformer_cache)
                cls=Circular if arm=='ring' else Native
                method=cls(model.transformer,model.scheduler,mode='paper')
                method.forward_inputs=[];method.forward_outputs=[]
                method.threshold_red=THRESHOLDS['red']['threshold'];method.threshold_stability=THRESHOLDS['stability']['threshold']
                method.collect_score_summary=False
                row=dict(arm=arm,status='running',rng_before=base.tensor_sha(model.rng.get_state()),chunks=[])
                base.state['runs'].append(row);base.state['active_arm']=arm;base.save()
                with method.install():
                    count=pipe.get_num_output_frames(0);pose=torch.eye(4,device='cuda').repeat(count,1,1)
                    pose[...,0,0]=math.cos(0.);pose[...,0,2]=math.sin(0.);pose[...,2,0]=-math.sin(0.);pose[...,2,2]=math.cos(0.)
                    camera=base.CamCtrlInput(poses=pose,world_scale=1.,intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))
                    current['collect']=True
                    prefix.begin(arm)
                    video=pipe.generate(0,cache,input=camera);cpu=video.cpu();latent=method.last_clean.detach().cpu()
                    current['collect']=False
                    prefix.stop()
                    row['compiled_prefix']=prefix.rows
                    base.state['observed_compiled_modules']=prefix.modules
                    outputs[arm]=dict(RGB=cpu,latent=latent,network_inputs=method.forward_inputs,flows=method.forward_outputs)
                    row.update(noise_bank_sha256=base.tensor_sha(cache.transformer_cache.reference_noise_bank),
                        reference_I2V_sha256=base.tensor_sha(method.reference),
                        network_input_sha256=[base.tensor_sha(t) for t in method.forward_inputs],
                        flow_sha256=[base.tensor_sha(t) for t in method.forward_outputs],
                        attention_observations=observations,
                        chunks=[dict(index=0,sha256=base.tensor_sha(cpu),latent_sha256=base.tensor_sha(latent),policy=method.rows[-1])])
                    pipe.finalize(0,cache)
                row.update(status='completed',rng_after=base.tensor_sha(model.rng.get_state()))
                base.state['shared_reductions']=shared.summary()
                base.save();del cache,method,video,camera,pose;gc.collect();torch.cuda.empty_cache()
            pairs=[]
            for left,right in [('native_cold','native_repeat'),('native_repeat','ring'),('native_repeat','native_after')]:
                a=outputs[left];b=outputs[right]
                pairs.append(dict(left=left,right=right,RGB_exact=torch.equal(a['RGB'],b['RGB']),latent_exact=torch.equal(a['latent'],b['latent']),
                    RGB_relative_RMS=relative(a['RGB'],b['RGB']),latent_relative_RMS=relative(a['latent'],b['latent']),
                    first_network_input_exact=torch.equal(a['network_inputs'][0],b['network_inputs'][0]),
                    first_flow_exact=torch.equal(a['flows'][0],b['flows'][0]),first_flow_relative_RMS=relative(a['flows'][0],b['flows'][0])))
            base.state['diagnostic_pairs']=pairs
            torch.save(outputs,base.OUT/'first_chunk_outputs_remote_only.pt')
            base.state['tensor_artifact_remote_only']=str(base.OUT/'first_chunk_outputs_remote_only.pt')
        finally:
            base.state['shared_reductions']=shared.summary()
            _call_sage_attention._backend_fns[native_key]=native_backend
            ring.ring_sage._backend_fns[ring_key]=ring_backend
        return base.state['runs'][0]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--thresholds',type=Path,required=True)
    p.add_argument('--attention-profiles',type=Path,required=True);args=p.parse_args();THRESHOLDS=json.loads(args.thresholds.read_text())
    DISPATCHES=install_frozen_attention(args.attention_profiles,query_bucket=128)
    base.ARGS=argparse.Namespace(length=1,decoder='compiled',scene='01',blocks=192,warmup=0,compare_native=False)
    original=base.config
    def config(a):return dataclasses.replace(original(a),decoder=TaehvVAEDecoderConfig(
        checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output;assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='running_first_chunk_diagnostic',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
        performance_eligible=False,human_quality_accepted=False,source_sha256={n:base.file_sha(Path(__file__).with_name(n))
        for n in ['probe_ring_shared_reductions_95.py','lingbot_shared_reductions_95.py','instrument_compiled_prefix_args_95.py','lingbot_ring_value_95.py','lingbot_bucketed_forcing_95.py']})
    prefix.install(base.OUT)
    base.save();app=Probe()
    try:
        with inductor_config.patch(fx_graph_cache=False,fx_graph_remote_cache=False), dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','192','--warmup-blocks','0','--no-ui','--seed','20261108'])
        base.state.update(status='completed_first_chunk_diagnostic',rollouts=[],comparisons=[])
    except BaseException:base.state.update(status='failed',error=traceback.format_exc());raise
    finally:app.close();base.save()
