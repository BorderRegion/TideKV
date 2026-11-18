"""R56: same clean/first experiment, cache-index hooks outside compiled graphs.

First compare eager serial and eager layer-interleaved execution exactly.
Then record batching/compilation numerical differences, followed by a fixed
three-pair network-only cost check. No application FPS, new quality labels,
online arrivals, speculative rollback, or complete author-runtime claim.
"""
import argparse
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback
from types import SimpleNamespace

import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from triton import knobs
from flashdreams.infra.compile import compile_module
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_clean_first_pair_95 import CleanFirstPair, serial_pair
from lingbot_clean_first_split_95 import CleanFirstSplit
from lingbot_host_reference_95 import HostParentReference
from lingbot_chunk_frozen_attention_95 import install as install_frozen_attention
import probe_lingbot_short_chunk_01 as base


class CapturedFirst(Exception):
    pass


def cpu_state(cache):
    result = []
    for b in cache.block_caches:
        k = b.self_attn
        result.append(dict(K=k._k.cpu(), V=k._v.cpu(),
            camera_scale=b.camera_scale.cpu(), camera_shift=b.camera_shift.cpu(),
            key_history_sum=b.key_history_sum.cpu(),
            metadata=[k._n_cached,k._prev_chunk_idx,k._curr_chunk_idx,
                      b.key_history_length,b.key_history_chunk]))
    return result


def difference(reference, value):
    value = value.detach().cpu()
    assert reference.shape == value.shape and reference.dtype == value.dtype
    if torch.equal(reference, value):
        return dict(equal=True, finite=True, relative_RMS=0., max_absolute=0.)
    a, b = reference.float(), value.float()
    finite = bool(torch.isfinite(b).all())
    if not finite:
        return dict(equal=False, finite=False, relative_RMS=None, max_absolute=None)
    delta = b-a
    return dict(equal=False, finite=finite,
        relative_RMS=float(delta.square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-12)),
        max_absolute=float(delta.abs().max()))


def compare(reference_flow, reference_state, flow, cache):
    result = dict(flows={name:difference(a,b) for name,a,b in
        zip(['parent_clean','child_first'],reference_flow,flow)}, layers=[])
    for i,(a,b) in enumerate(zip(reference_state,cache.block_caches)):
        k=b.self_attn
        row=dict(layer=i,metadata_equal=a['metadata']==[k._n_cached,k._prev_chunk_idx,k._curr_chunk_idx,
            b.key_history_length,b.key_history_chunk])
        for name,tensor in [('K',k._k),('V',k._v),('camera_scale',b.camera_scale),
                            ('camera_shift',b.camera_shift),('key_history_sum',b.key_history_sum)]:
            row[name]=difference(a[name],tensor)
        result['layers'].append(row)
    values=list(result['flows'].values())+[r[k] for r in result['layers']
        for k in ['K','V','camera_scale','camera_shift','key_history_sum']]
    result.update(all_equal=all(v['equal'] for v in values) and all(r['metadata_equal'] for r in result['layers']),
        finite=all(v['finite'] for v in values),max_relative_RMS=max(v['relative_RMS'] for v in values if v['relative_RMS'] is not None),
        all_layer_metadata_equal=all(r['metadata_equal'] for r in result['layers']))
    return result


class Probe(base.ShortChunk):
    def rollout(self,trial,kind,text,conditioning,image):
        if trial:
            return base.state['runs'][0]
        torch.set_num_threads(1)
        pipe=self._pipeline;model=pipe.diffusion_model;t=model.transformer
        assert (t.config.len_t,t.config.sink_size_t,t.config.window_size_t,t.config.reference_noise_steps)==(4,6,12,48)
        assert t.config.compile_dynamic and not t._use_cuda_graph and model.config.context_noise==0
        torch.manual_seed(20261108);model._rng=None
        pipe.text_encoder=base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
        cache=pipe.initialize_cache(text=[conditioning.prompt],image=image)
        tc=cache.transformer_cache
        row=dict(bootstrap=[],qualifications={},cost_pairs=[])
        base.state['runs'].append(row);base.save()

        def camera(index,angle):
            count=pipe.get_num_output_frames(index)
            poses=torch.eye(4,device='cuda').repeat(count,1,1)
            poses[...,0,0]=math.cos(angle);poses[...,0,2]=math.sin(angle)
            poses[...,2,0]=-math.sin(angle);poses[...,2,2]=math.cos(angle)
            return base.CamCtrlInput(poses=poses,world_scale=1.,
                intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))

        for index in range(6):
            base.state.update(active_phase='bootstrap',active_chunk=index);base.save()
            video=pipe.generate(index,cache,input=camera(index,0.))
            row['bootstrap'].append(dict(index=index,RGB_sha256=base.tensor_sha(video)))
            if index==0:
                row['noise_sha256']=base.tensor_sha(tc.reference_noise_bank)
                row['image_sha256']=base.tensor_sha(image)
                assert row['noise_sha256']==PROTOCOL['initial_noise_sha256']
                assert row['image_sha256']==PROTOCOL['image_sha256']
            if index<5:pipe.finalize(index,cache)
            del video
        parent_index=5;child_index=6
        final=cache.final_state
        assert final.autoregressive_index==parent_index
        parent_x=t._build_network_input(final.clean_latent,final.input.i2v)
        parent_rope=tc.rope_freqs.detach().clone()
        parent_t=torch.tensor(0.,device=t.device,dtype=t.dtype)
        dummy=SimpleNamespace(active=None,audit_teacher=False,history=[],reference=None,
            last_clean=None,last_cache=None,rows=[])
        snapshot=HostParentReference(pipe,cache,dummy)
        row['diagnostic_host_backup_bytes']=snapshot.host_bytes
        native_predict=t.predict_flow
        child={}
        def capture(*,noisy_latent,timestep,cache,input):
            assert cache.autoregressive_index==child_index
            child.update(x=t._build_network_input(noisy_latent,input.i2v).detach().clone(),timestep=timestep.detach().clone(),
                plucker=input.plucker.to(dtype=t.dtype).detach().clone(),rope=cache.rope_freqs.detach().clone())
            raise CapturedFirst()
        try:
            pipe.finalize(parent_index,cache)
            t.predict_flow=capture
            try:
                pipe.generate(child_index,cache,input=camera(child_index,.12))
            except CapturedFirst:
                pass
            else:
                raise AssertionError('First flow was not intercepted')
        finally:
            t.predict_flow=native_predict
            snapshot.restore()
        assert child and child['x'].shape==parent_x.shape
        row['captured_inputs']={k:base.tensor_sha(v) for k,v in child.items()}
        row['captured_inputs']['parent_x']=base.tensor_sha(parent_x)
        row['captured_shapes']={k:list(v.shape) for k,v in child.items()}
        row['input_scope']='Explicitly supplied parent0/child0.12rad camera. No predicted future action or arrival measurement.'
        # Small captured network tensors are diagnostic artifacts, remote only.
        torch.save(dict(parent_x=parent_x.cpu(),parent_rope=parent_rope.cpu(),parent_t=parent_t.cpu(),
            child={k:v.cpu() for k,v in child.items()}),base.OUT/'captured_pair_inputs_remote_only.pt')
        base.save()

        raw=getattr(t.network,'_orig_mod',t.network)
        interleaved=CleanFirstPair(raw,batched=False)
        batched=CleanFirstPair(raw,batched=True)
        split_eager=CleanFirstSplit(raw,compiled=False)
        kwargs=dict(parent_x=parent_x,child_x=child['x'],parent_timestep=parent_t,
            child_timestep=child['timestep'],cache=tc.network_cache,parent_rope=parent_rope,
            child_rope=child['rope'],child_plucker=child['plucker'],parent_index=parent_index)
        def execute(kind):
            if kind=='eager_serial':return serial_pair(raw,**kwargs)
            if kind=='compiled_serial':return serial_pair(t.network,**kwargs)
            if kind=='eager_interleaved':return interleaved(**kwargs)
            if kind=='eager_batched':return batched(**kwargs)
            if kind=='eager_split':return split_eager(**kwargs)
            if kind=='compiled_batched':return compiled(**kwargs)
            raise ValueError(kind)
        def restored(kind):
            snapshot.restore();torch.cuda.synchronize()
            base.state['active_phase']=kind;base.save()
            return execute(kind)
        try:
            restored('eager_serial')  # fixed discarded warm call
            reference=tuple(v.cpu() for v in restored('eager_serial'))
            reference_state=cpu_state(tc.network_cache)
            for kind in ['eager_serial','eager_interleaved','eager_batched','eager_split']:
                flow=restored(kind)
                result=compare(reference,reference_state,flow,tc.network_cache)
                row['qualifications'][kind]=result
                torch.save(dict(reference=reference,observed=tuple(v.cpu() for v in flow)),
                    base.OUT/(kind+'_flows_remote_only.pt'))
                del flow
                base.save()
                assert result['finite'] and result['all_layer_metadata_equal'],kind
                if kind!='eager_batched':
                    assert result['all_equal'],'Eager same-operation dependency qualification failed: '+kind
            row['eager_dependency_qualified']=True
            del reference,reference_state;gc.collect()

            compiled=CleanFirstSplit(raw,dynamic=t.config.compile_dynamic)
            # Fixed warm calls for both paths. No repeated-until-pass loop.
            for kind in ['compiled_serial','compiled_batched','compiled_serial','compiled_batched']:
                restored(kind)
            reference=tuple(v.cpu() for v in restored('compiled_serial'))
            reference_state=cpu_state(tc.network_cache)
            for kind in ['compiled_serial','compiled_batched']:
                flow=restored(kind)
                result=compare(reference,reference_state,flow,tc.network_cache)
                row['qualifications'][kind]=result
                torch.save(dict(reference=reference,observed=tuple(v.cpu() for v in flow)),
                    base.OUT/(kind+'_flows_remote_only.pt'))
                del flow
                base.save()
                assert result['finite'] and result['all_layer_metadata_equal'],kind
                if kind=='compiled_serial':assert result['all_equal'],'Compiled serial reference is not repeatable'
            del reference,reference_state;gc.collect()

            for rnd,order in enumerate(PROTOCOL['cost_orders']):
                for kind in order:
                    snapshot.restore();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    base.state.update(active_phase='network_cost',active_arm=kind,active_round=rnd);base.save()
                    before_graph=counters['stats']['unique_graphs'];before_jit=JIT['count']
                    before_attn=[d.counters() for d in DISPATCHES]
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize();start=time.monotonic_ns();begin.record()
                    flow=execute(kind);end.record();end.synchronize();stop=time.monotonic_ns()
                    record=dict(round=rnd,arm=kind,host_wall_ms=(stop-start)/1e6,
                        stream_interval_ms=begin.elapsed_time(end),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        new_graphs=counters['stats']['unique_graphs']-before_graph,new_kernels=JIT['count']-before_jit,
                        attention_delta=[{k:d.counters()[k]-a[k] for k in a} for d,a in zip(DISPATCHES,before_attn)])
                    record['eligible']=(record['new_graphs']==0 and record['new_kernels']==0 and
                        all(d['forbidden_bench_calls']==0 for d in record['attention_delta']))
                    record['output_hashes']=[base.tensor_sha(v) for v in flow]
                    row['cost_pairs'].append(record);del flow;base.save()
            base.state.update(dependency_qualified=True,attention_dispatch=[d.counters() for d in DISPATCHES])
        finally:
            snapshot.release()
        return row


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--attention-profiles',type=Path,required=True)
    args=p.parse_args();PROTOCOL=json.loads(args.protocol.read_text())
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    DISPATCHES=install_frozen_attention(args.attention_profiles,query_bucket=128)
    JIT=dict(count=0);old_hook=knobs.runtime.jit_post_compile_hook
    def hook(*a,**kw):
        JIT['count']+=1
        if old_hook:return old_hook(*a,**kw)
    knobs.runtime.jit_post_compile_hook=hook
    base.ARGS=argparse.Namespace(length=4,decoder='compiled',scene='01',blocks=48,warmup=0,compare_native=False)
    original=base.config
    def config(a):
        return dataclasses.replace(original(a),decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output
    assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='starting_shared_pair',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
        protocol=PROTOCOL,protocol_sha256=base.file_sha(args.protocol),human_quality_accepted=False,
        application_FPS=False,full_pipeline_integration=False,retry_qualification=False,
        scope='One matched actual network state; host snapshots outside timing; no end-to-end claim.',
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in [
            'probe_clean_first_split_95.py','lingbot_clean_first_split_95.py','lingbot_clean_first_pair_95.py','lingbot_host_reference_95.py',
            'lingbot_chunk_frozen_attention_95.py']})
    base.save();app=Probe()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','0','--no-ui','--seed','20261108'])
        base.state.update(status='completed_shared_pair',rollouts=[],comparisons=[])
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc());raise
    finally:
        app.close();base.save()
