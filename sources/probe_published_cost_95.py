"""Fixed common-runtime costs at the published24history geometry.

Derived from R59. Drop the already measured serial-merge ablation and the
fixed-one-step arm whose R60 late frames blur; do not change its thresholds.

Publication-to-publication windows contain the same parent clean operations
under serial and merged schedules. Full episode time additionally charges the
terminal drain. No independently arriving inputs or physical display claim.
"""
import argparse
import contextlib
import copy
import dataclasses
import gc
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from triton import knobs
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from analyze_merged_retry_95 import analyze as validate_recovery
from lingbot_chunk_bucketed_95 import ChunkBucketedForcing
from lingbot_chunk_frozen_attention_95 import install as install_frozen_attention
from lingbot_chunk_retry_95 import RetainedRollRegistry
from lingbot_kv_journal_01 import JournalRegistry
from lingbot_merged_pipeline_95 import MergedPipeline
from lingbot_merged_retry_95 import LayerBoundaryPair, MergedRetryCheckpoint
from prepare_published_history_95 import HistoryProbe
from flashdreams.infra.config import derive_config
import probe_lingbot_short_chunk_01 as base


def execution_counters():
    return dict(graphs=counters['stats']['unique_graphs'],kernels=JIT['count'],
        attention=[d.counters() for d in DISPATCHES])


def counter_delta(end,start):
    return dict(new_graphs=end['graphs']-start['graphs'],new_kernels=end['kernels']-start['kernels'],
        attention=[{k:a[k]-b[k] for k in a} for a,b in zip(end['attention'],start['attention'])])


def eligible(delta):
    return delta['new_graphs']==delta['new_kernels']==0 and all(a['forbidden_bench_calls']==0 for a in delta['attention'])


class Probe(HistoryProbe):
    @torch.no_grad()
    def qualify(self):
        t=self._pipeline.diffusion_model.transformer
        self.pair=LayerBoundaryPair(getattr(t.network,'_orig_mod',t.network),dynamic=t.config.compile_dynamic)
        for rnd,order in enumerate(PROTOCOL['round_orders']):
            for arm in order:
                gc.collect();torch.cuda.empty_cache()
                base.state.update(active_round=rnd,active_arm=arm,active_phase='warmup' if rnd==0 else 'formal_cost')
                base.save()
                self.one(rnd,arm)

    def one(self,rnd,arm):
        p=self._pipeline;t=p.diffusion_model.transformer
        start=time.monotonic_ns();c=self.new_cache();torch.cuda.synchronize()
        cache_init_ms=(time.monotonic_ns()-start)/1e6
        merged=None if arm=='native_serial' else MergedPipeline(p,c,pair=self.pair)
        protected=arm.startswith(('row_','tide_'))
        kind='row' if arm.startswith('row_') else 'tide'
        cancel='_cancel_' in arm
        row=dict(round=rnd,arm=arm,chunks=[],attempts=[],cache_init_ms=cache_init_ms,
            human_quality_accepted=False,independent_input_arrivals=False,formal_FPS_scope='CPU publication, not physical display')
        base.state['runs'].append(row);base.save()
        outputs=[];events=[];self.pair.on_parent_ready=None
        with contextlib.ExitStack() as stack:
            if merged:stack.enter_context(merged.install())
            method=None
            if not arm.startswith('native'):
                method=ChunkBucketedForcing(t,p.diffusion_model.scheduler,
                    mode='prefix' if arm.startswith('prefix1') else 'paper',frames=4,window_frames=18,prefix_steps=1)
                method.collect_score_summary=False;stack.enter_context(method.install())
            jr=stack.enter_context(JournalRegistry()) if protected else None
            rr=stack.enter_context(RetainedRollRegistry()) if protected else None
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            full_before=execution_counters();full_start=time.monotonic_ns()
            for index,current_yaw in enumerate(PROTOCOL['yaw_by_chunk']):
                yaws=([PROTOCOL['rejected_yaw'],current_yaw]
                      if cancel and index==PROTOCOL['cancel_index'] else [current_yaw])
                for attempt,yaw in enumerate(yaws):
                    accepted=attempt==len(yaws)-1
                    ticks=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
                    admitted=time.monotonic_ns();ticks[0].record()
                    cp=None
                    if protected and index>=PROTOCOL['protection_begin_index']:
                        cp=MergedRetryCheckpoint(merged,method,index,kind=kind,row_registry=jr,roll_registry=rr)
                    self.pair.on_parent_ready=cp.parent_ready if cp is not None and merged.pending is not None else None
                    ticks[1].record()
                    video=p.generate(index,c,input=self.camera(index,yaw))
                    ticks[2].record();cpu=video.cpu();ready=time.monotonic_ns();ticks[3].record()
                    policy=copy.deepcopy(method.rows[-1]) if method else dict(active_tokens=[6240]*4,
                        executed_tokens=[6240]*4,mean_steps=4.,mean_executed_steps=4.)
                    if accepted:
                        if cp:cp.commit()
                    else:
                        assert cp is not None
                        cp.abort(poison_dead_tail=False)
                    ticks[4].record();resolved=time.monotonic_ns()
                    record=dict(index=index,attempt=attempt,accepted=accepted,current_yaw=yaw,
                        admitted_ns=admitted,CPU_ready_ns=ready,resolved_ns=resolved,
                        admission_to_CPU_ms=(ready-admitted)/1e6,admission_to_resolution_ms=(resolved-admitted)/1e6,
                        policy=policy,private_KV_copy_bytes=cp.private_KV_copy_bytes if cp else 0,
                        auxiliary_snapshot_bytes=cp.auxiliary_snapshot_bytes if cp else 0,
                        recovery_KV_copy_payload_bytes=cp.recovery_KV_copy_bytes if cp else 0)
                    row['attempts'].append(record);events.append(ticks);outputs.append(cpu)
                    if accepted:
                        item=dict(index=index,frames=len(cpu),published_ns=resolved,
                            accepted_attempt=len(row['attempts'])-1)
                        row['chunks'].append(item)
                        if index==PROTOCOL['steady_anchor_index']:
                            prefix_peak=torch.cuda.max_memory_allocated()
                            prefix_reserved_peak=torch.cuda.max_memory_reserved()
                            torch.cuda.reset_peak_memory_stats()
                            steady_before=execution_counters();steady_start=resolved
                        if index==len(PROTOCOL['yaw_by_chunk'])-1:
                            steady_end=resolved;steady_after=execution_counters()
                            row['steady_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
                    del video,cpu,cp
                self.pair.on_parent_ready=None
                if merged:merged.defer()
                else:p.finalize(index,c)
            if merged:merged.drain()
            torch.cuda.synchronize();full_end=time.monotonic_ns();full_after=execution_counters()
            row.update(steady_start_ns=steady_start,steady_end_ns=steady_end,
                full_start_ns=full_start,full_end_ns=full_end,
                terminal_drain_ms=(full_end-steady_end)/1e6,
                prefix_peak_allocated_bytes=prefix_peak,
                steady_through_drain_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                full_peak_allocated_bytes=max(prefix_peak,torch.cuda.max_memory_allocated()),
                full_peak_reserved_bytes=max(prefix_reserved_peak,torch.cuda.max_memory_reserved()),
                full_counters=counter_delta(full_after,full_before),
                steady_counters=counter_delta(steady_after,steady_before),
                merged_pairs=merged.merged_pairs if merged else 0,
                terminal_drains=merged.drains if merged else 1)
            assert row['merged_pairs']==(15 if merged else 0) and row['terminal_drains']==1
        row['full_timing_eligible']=rnd>0 and eligible(row['full_counters'])
        row['steady_timing_eligible']=rnd>0 and eligible(row['steady_counters'])
        assert len(row['chunks'])==16 and len(row['attempts'])==(17 if cancel else 16)
        frames=sum(x['frames'] for x in row['chunks']);assert frames==253
        steady_frames=sum(x['frames'] for x in row['chunks'] if x['index']>PROTOCOL['steady_anchor_index'])
        assert steady_frames==128
        row['full_episode_FPS']=frames/((full_end-full_start)/1e9)
        row['steady_publication_FPS']=steady_frames/((steady_end-steady_start)/1e9)
        row['peak_private_snapshot_bytes']=max(a['private_KV_copy_bytes']+a['auxiliary_snapshot_bytes'] for a in row['attempts'])
        row['rng_after']=base.tensor_sha(p.diffusion_model.rng.get_state())
        row['initial_noise_sha256']=base.tensor_sha(c.transformer_cache.reference_noise_bank)
        row['image_sha256']=base.tensor_sha(self.image)
        assert row['initial_noise_sha256']==PROTOCOL['initial_noise_sha256']
        assert row['image_sha256']==PROTOCOL['image_sha256']
        for record,tick,video in zip(row['attempts'],events,outputs,strict=True):
            assert torch.isfinite(video).all()
            record['RGB_sha256']=base.tensor_sha(video)
            record['CUDA_intervals_ms']=dict(admission_snapshot=tick[0].elapsed_time(tick[1]),
                generation=tick[1].elapsed_time(tick[2]),CPU_copy=tick[2].elapsed_time(tick[3]),
                resolution=tick[3].elapsed_time(tick[4]))
        for item in row['chunks']:
            item['RGB_sha256']=row['attempts'][item['accepted_attempt']]['RGB_sha256']
        row['component_scope']='CUDA stream intervals include host enqueue gaps; lazy row backups are inside generation. Forced rejection is a cost intervention, not a natural Q-failure rate.'
        row['memory_scope']='Inference after cache initialization, including first generation and terminal clean; allocator reserved and allocated peaks are separate.'
        base.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True);parser.add_argument('--attention-profiles',type=Path,required=True)
    args=parser.parse_args();PROTOCOL=json.loads(args.protocol.read_text())
    gate=Path(PROTOCOL['recovery_status'])
    assert base.file_sha(gate)==PROTOCOL['recovery_status_sha256']
    recovery=json.loads(gate.read_text())
    assert recovery['protocol']['window_frames']==PROTOCOL['window_frames']==18
    assert validate_recovery(recovery)['recovery_qualified']
    assert base.file_sha(args.attention_profiles)==PROTOCOL['attention_profiles_sha256']
    assert PROTOCOL['arms']==[] and len(PROTOCOL['round_orders'])==4
    expected=sorted(PROTOCOL['round_orders'][0])
    assert len(expected)==len(set(expected))==6 and all(sorted(x)==expected for x in PROTOCOL['round_orders'])
    assert PROTOCOL['steady_anchor_index']==7 and PROTOCOL['protection_begin_index']==6
    assert PROTOCOL['cancel_index']==10 and len(PROTOCOL['yaw_by_chunk'])==16
    torch.set_num_threads(1)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    DISPATCHES=install_frozen_attention(args.attention_profiles,query_bucket=128)
    JIT=dict(count=0);old_hook=knobs.runtime.jit_post_compile_hook
    def hook(*a,**kw):
        JIT['count']+=1
        if old_hook:return old_hook(*a,**kw)
    knobs.runtime.jit_post_compile_hook=hook
    base.ARGS=argparse.Namespace(length=4,decoder='compiled',scene='01',blocks=48,warmup=0,compare_native=False)
    original_config=base.config
    def config(a):
        c=derive_config(original_config(a),name='lingbot-published-history-cost',diffusion_model=dict(transformer=dict(window_size_t=18)))
        return dataclasses.replace(c,decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output
    assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='starting_merged_cost',pid=os.getpid(),runs=[],protocol=PROTOCOL,
        protocol_sha256=base.file_sha(args.protocol),human_quality_accepted=False,independent_input_arrivals=False,
        external_author_implementation=False,scope='Finite same-work shared-runtime producer capacity and injected rejection cost. CPU publication, not display/online response.',
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in PROTOCOL['sources_sha256']})
    assert base.state['source_sha256']==PROTOCOL['sources_sha256']
    base.save();app=Probe()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','0','--no-ui','--seed','20261108'])
        base.state.update(status='completed_merged_cost',active_phase=None,active_arm=None)
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc());raise
    finally:
        app.close();base.save()
