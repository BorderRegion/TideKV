"""Two-chunk operator profile of qualified fresh-history TF, not an FPS test."""
import argparse
import contextlib
import dataclasses
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from torch.profiler import profile, ProfilerActivity, record_function
from triton import knobs
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_bucketed_forcing_95 import BucketedForcing
from lingbot_frozen_attention_95 import install as install_frozen_attention
import probe_lingbot_short_chunk_01 as base


class Probe(base.ShortChunk):
    def rollout(self,trial,kind,text,conditioning,image):
        if trial:return base.state['runs'][0]
        pipe=self._pipeline;model=pipe.diffusion_model
        assert model.transformer.config.reference_noise_steps==192
        torch.manual_seed(20261108);model._rng=None
        pipe.text_encoder=base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
        cache=pipe.initialize_cache(text=[conditioning.prompt],image=image)
        method=BucketedForcing(model.transformer,model.scheduler,mode='paper')
        method.threshold_red=THRESHOLDS['red']['threshold']
        method.threshold_stability=THRESHOLDS['stability']['threshold']
        method.collect_score_summary=False
        row=dict(status='running',chunks=[],performance_eligible=False,human_quality_accepted=False,
            rng_before=base.tensor_sha(model.rng.get_state()))
        base.state['runs'].append(row)

        def chunk(index,annotate=False):
            span=record_function if annotate else lambda name:contextlib.nullcontext()
            with span('TideKV.input_preparation'):
                count=pipe.get_num_output_frames(index)
                camera=base.CamCtrlInput(poses=torch.eye(4,device='cuda').repeat(count,1,1),
                    world_scale=1.,intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'))
            with span('TideKV.generation'):
                video=pipe.generate(index,cache,input=camera)
            with span('TideKV.host_copy'):
                cpu=video.cpu()
            with span('TideKV.clean_maintenance'):
                pipe.finalize(index,cache)
            row['chunks'].append(dict(index=index,frames=count,policy=method.rows[-1],sha256=base.tensor_sha(cpu)))
            del video,cpu,camera

        with method.install():
            for index in range(66):
                chunk(index)
                if index%8==0:
                    base.state['active_chunk']=index;base.save()
            torch.cuda.synchronize()
            graphs_before=counters['stats']['unique_graphs'];jit_before=JIT_STATS['count']
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],
                         record_shapes=True,profile_memory=False,with_stack=False) as prof:
                for index in [66,67]:chunk(index,annotate=True)
                torch.cuda.synchronize()
            row['profile_new_torch_graphs']=counters['stats']['unique_graphs']-graphs_before
            row['profile_new_triton_kernels']=JIT_STATS['count']-jit_before

        trace=base.OUT/'operator_trace.json'
        prof.export_chrome_trace(str(trace))
        from analyze_external_profile_95 import summarize_trace
        cost=summarize_trace(json.loads(trace.read_text())['traceEvents'])
        kernels=cost['kernels']
        assert kernels, 'CUDA profiler returned no device events'
        averages=[e for e in prof.key_averages() if str(e.device_type).lower().endswith('cpu')]
        operators=[dict(name=e.key,calls=e.count,self_device_ms=float(e.self_device_time_total)/1000,
                        inclusive_device_ms=float(e.device_time_total)/1000,
                        self_cpu_ms=float(e.self_cpu_time_total)/1000) for e in averages]
        reference=json.loads(args.reference.read_text())
        original=next(r for r in reference['runs'] if r['round']==1 and r['arm']=='external_tf')
        indices=list(range(54,68))
        exact=all(row['chunks'][i]['sha256']==original['chunks'][i]['sha256'] for i in indices)
        row.update(status='completed',rng_after=base.tensor_sha(model.rng.get_state()),
            reference_indices=indices,reference_output_sequence_exact=exact,
            reference_source=str(args.reference),reference_source_sha256=base.file_sha(args.reference),
            kernels=kernels,
            operators=sorted(operators,key=lambda r:r['self_device_ms'],reverse=True),
            stage_ranges=[r for r in operators if r['name'].startswith('TideKV.')],
            total_device_kernel_ms=cost['total_device_kernel_ms'],
            trace_cost=cost,
            profile_scope='Two completed chunks66,67, current yaw0 and fresh P1 clean history. Profiler is intrusive; not production FPS or walltime.',
            profile_eligible=exact and row['profile_new_torch_graphs']==0 and row['profile_new_triton_kernels']==0,
            owned_version_pool_bytes=0)
        compressed=trace.with_suffix('.json.gz')
        with trace.open('rb') as src,gzip.open(compressed,'wb') as dst:shutil.copyfileobj(src,dst)
        trace.unlink()
        row['trace']=dict(path=str(compressed),bytes=compressed.stat().st_size,sha256=base.file_sha(compressed),remote_only=True)
        base.save()
        return row


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--thresholds',type=Path,required=True)
    parser.add_argument('--attention-profiles',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    args=parser.parse_args()
    THRESHOLDS=json.loads(args.thresholds.read_text())
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    DISPATCHES=install_frozen_attention(args.attention_profiles,query_bucket=128)
    JIT_STATS={'count':0};old_hook=knobs.runtime.jit_post_compile_hook
    def hook(*a,**kw):
        JIT_STATS['count']+=1
        if old_hook:return old_hook(*a,**kw)
    knobs.runtime.jit_post_compile_hook=hook
    # Noise is [C, T*reference_noise_steps, H, W], so shortening the bank changes
    # every channel's RNG offset. Keep R20's192-bank shape while executing68.
    base.ARGS=argparse.Namespace(length=1,decoder='compiled',scene='01',blocks=192,warmup=66,compare_native=False)
    original_config=base.config
    def config(a):
        return dataclasses.replace(original_config(a),decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config
    base.OUT=args.output;assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='running_operator_profile',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
        performance_eligible=False,human_quality_accepted=False,original_commit=base.COMMIT,
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in
            ['probe_external_profile_95.py','analyze_external_profile_95.py','lingbot_bucketed_forcing_95.py','lingbot_speculative_forcing_95.py',
             'lingbot_tf_version_bank_95.py','lingbot_frozen_attention_95.py','probe_lingbot_short_chunk_01.py']},
        thresholds_sha256=base.file_sha(args.thresholds),attention_profile_sha256=base.file_sha(args.attention_profiles))
    base.save();app=Probe()
    try:
        with dynamo_config.patch(recompile_limit=64,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            # LingbotCam2VApplication._apply_parsed_arguments overrides the bank
            # from total-blocks, even when config already provides a value.
            app.init(['--total-blocks','192','--warmup-blocks','66','--no-ui','--seed','20261108'])
        base.state.update(status='completed_operator_profile',rollouts=[],comparisons=[])
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc());raise
    finally:
        app.close();base.save()
