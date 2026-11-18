"""Actual merged-parent recovery at the published 6+18 history.

Adapted from the frozen R58 driver; only history/model preparation changes.

Reference is the actual merged parent's completed clean state, captured per
layer before child rolling. It is not a re-executed unbatched parent with
different floating-point arithmetic. Full CPU copies are diagnostic only.
"""
import argparse
import contextlib
import copy
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import traceback

import torch
import torch._dynamo.config as dynamo_config
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
from lingbot_chunk_bucketed_95 import ChunkBucketedForcing
from lingbot_chunk_frozen_attention_95 import install as install_frozen_attention
from lingbot_chunk_retry_95 import RetainedRollRegistry
from lingbot_host_reference_95 import HostParentReference
from lingbot_kv_journal_01 import JournalRegistry
from lingbot_merged_pipeline_95 import MergedPipeline
from lingbot_merged_retry_95 import LayerBoundaryPair, MergedRetryCheckpoint
from probe_chunk_recovery_model_95 import final_hashes
from probe_clean_first_split_95 import difference
from prepare_published_history_95 import HistoryProbe
from flashdreams.infra.config import derive_config
import probe_lingbot_short_chunk_01 as base


def layer_snapshot(block):
    k=block.self_attn
    return dict(K=k._k.cpu(),V=k._v.cpu(),camera_scale=block.camera_scale.cpu(),
        camera_shift=block.camera_shift.cpu(),key_history_sum=block.key_history_sum.cpu(),
        metadata=[k._n_cached,k._prev_chunk_idx,k._curr_chunk_idx,
                  block.key_history_length,block.key_history_chunk])


def check_layer(block,saved):
    observed=layer_snapshot(block)
    assert observed['metadata']==saved['metadata']
    assert all(torch.equal(observed[k],saved[k]) for k in saved if k!='metadata')


def restore_layer(block,saved):
    k=block.self_attn
    for dest,name in [(k._k,'K'),(k._v,'V'),(block.camera_scale,'camera_scale'),
                      (block.camera_shift,'camera_shift'),(block.key_history_sum,'key_history_sum')]:
        dest.copy_(saved[name])
    k._n_cached,k._prev_chunk_idx,k._curr_chunk_idx,block.key_history_length,block.key_history_chunk=saved['metadata']


class Probe(HistoryProbe):
    @torch.no_grad()
    def qualify(self):
        p=self._pipeline;c=self.new_cache();model=p.diffusion_model;t=model.transformer
        self.pair=LayerBoundaryPair(getattr(t.network,'_orig_mod',t.network),dynamic=t.config.compile_dynamic)
        merged=MergedPipeline(p,c,pair=self.pair)
        with merged.install():
            method=ChunkBucketedForcing(t,model.scheduler,mode='paper',frames=4,window_frames=18)
        method.collect_score_summary=False

        @contextlib.contextmanager
        def installed():
            with merged.install(),method.install():yield

        def generate(index,yaw,*,checkpoint=None):
            with installed():
                video=p.generate(index,c,input=self.camera(index,yaw))
                assert torch.isfinite(video).all() and torch.isfinite(method.last_clean).all()
                if checkpoint is not None:checkpoint.commit()
            rgb,latent=video.cpu(),method.last_clean.cpu()
            record=dict(index=index,RGB_sha256=base.tensor_sha(rgb),latent_sha256=base.tensor_sha(latent),
                policy=copy.deepcopy(method.rows[-1]),rng=base.tensor_sha(model.rng.get_state()))
            return record,(rgb,latent)

        with installed():
            for i in range(PROTOCOL['candidate_indices'][0]):
                base.state.update(active_phase='bootstrap',active_chunk=i);base.save()
                p.generate(i,c,input=self.camera(i,0.))
                if i==0:
                    assert base.tensor_sha(c.transformer_cache.reference_noise_bank)==PROTOCOL['initial_noise_sha256']
                    assert base.tensor_sha(self.image)==PROTOCOL['image_sha256']
                if i<PROTOCOL['candidate_indices'][0]-1:p.finalize(i,c)
            merged.defer()
        for index in PROTOCOL['candidate_indices']:
            case=dict(index=index,tests=[])
            base.state['cases'].append(case)
            base.state.update(active_chunk=index,active_phase='capture_committed_parent');base.save()
            assert merged.pending is c.final_state and merged.pending.autoregressive_index==index-1
            old_pending,old_rope=merged.pending,merged.parent_rope
            pending=HostParentReference(p,c,method)
            case['diagnostic_host_before_bytes']=pending.host_bytes
            clean_layers=[]
            def restore_pending():
                self.pair.on_parent_ready=None
                pending.restore()
                merged.pending,merged.parent_rope=old_pending,old_rope
            def restore_committed():
                restore_pending()
                for b,s in zip(c.transformer_cache.network_cache.block_caches,clean_layers,strict=True):
                    restore_layer(b,s)
                merged.pending=merged.parent_rope=None
            try:
                generate(index,PROTOCOL['rejected_yaws'][0])  # fixed warm call
                restore_pending()
                def capture(layer,block):
                    assert layer==len(clean_layers)
                    clean_layers.append(layer_snapshot(block))
                self.pair.on_parent_ready=capture
                generate(index,PROTOCOL['rejected_yaws'][0])
                assert len(clean_layers)==30
                case['diagnostic_committed_layer_bytes']=sum(v.numel()*v.element_size()
                    for s in clean_layers for k,v in s.items() if k!='metadata')
                case['committed_parent_layer_hashes']=[{k:base.tensor_sha(v) for k,v in s.items() if k!='metadata'}
                    for s in clean_layers]
                restore_pending()
                # Parent clean must not depend on the next supplied camera.
                checked=[]
                def check_parent(layer,block):
                    check_layer(block,clean_layers[layer]);checked.append(layer)
                self.pair.on_parent_ready=check_parent
                generate(index,PROTOCOL['rejected_yaws'][1])
                assert checked==list(range(30))
                case['parent_clean_independent_of_child_camera']=True
                base.save()
                restore_committed();generate(index,PROTOCOL['accepted_yaw'])
                restore_committed();reference,reference_tensors=generate(index,PROTOCOL['accepted_yaw'])
                reference['state_hashes']=final_hashes(c,method)
                restore_committed();repeat,repeat_tensors=generate(index,PROTOCOL['accepted_yaw'])
                repeat['state_hashes']=final_hashes(c,method)
                assert repeat==reference,'Committed-parent reference is not repeatable'
                case['committed_parent_reference_repeat_equal']=True
                del repeat_tensors
                base.save()
                for kind in PROTOCOL['protected_arms']:
                    restore_pending()
                    base.state.update(active_phase=kind);base.save()
                    result=dict(kind=kind,rejected=[]);case['tests'].append(result)
                    with JournalRegistry() as jr,RetainedRollRegistry() as rr:
                        for attempt,yaw in enumerate(PROTOCOL['rejected_yaws']):
                            cp=MergedRetryCheckpoint(merged,method,index,kind=kind,row_registry=jr,roll_registry=rr)
                            if merged.pending is not None:
                                def boundary(layer,block):
                                    check_layer(block,clean_layers[layer])
                                    cp.parent_ready(layer,block)
                                self.pair.on_parent_ready=boundary
                            else:self.pair.on_parent_ready=None
                            _,discarded=generate(index,yaw)
                            cp.abort(poison_dead_tail=True)
                            result['rejected'].append(dict(attempt=attempt,yaw=yaw,poison_dead_tail=True,
                                private_KV_copy_bytes=cp.private_KV_copy_bytes,
                                auxiliary_snapshot_bytes=cp.auxiliary_snapshot_bytes,
                                recovery_KV_copy_payload_bytes=cp.recovery_KV_copy_bytes,
                                parent_clean_completed_once=True))
                            del cp,discarded
                        self.pair.on_parent_ready=None
                        cp=MergedRetryCheckpoint(merged,method,index,kind=kind,row_registry=jr,roll_registry=rr)
                        observed,tensors=generate(index,PROTOCOL['accepted_yaw'],checkpoint=cp)
                        observed['state_hashes']=final_hashes(c,method)
                        result['equality']={k:observed[k]==reference[k] for k in reference}
                        result['output_differences']={k:difference(a,b) for k,a,b in
                            zip(['RGB','latent'],reference_tensors,tensors)}
                        result['accepted']=observed
                        base.save()
                        if not all(result['equality'].values()):
                            torch.save(dict(reference=reference_tensors,observed=tensors),
                                base.OUT/f'{kind}_index{index}_mismatch_remote_only.pt')
                            raise RuntimeError('Merged-parent recovery mismatch: '+kind)
                        del cp,tensors
                    base.save()
                # The accepted final Tide child is next iteration's parent;
                # its own clean pass remains pending, exactly as publication.
                with installed():merged.defer()
                del reference_tensors
            finally:
                self.pair.on_parent_ready=None
                pending.release()
                clean_layers.clear()
        with installed():merged.drain()
        base.state.update(recovery_qualified=True,final_drain=True)
        base.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--attention-profiles',type=Path,required=True)
    args=parser.parse_args();PROTOCOL=json.loads(args.protocol.read_text())
    assert PROTOCOL['window_frames']==18 and PROTOCOL['sink_frames']==6
    gate=Path(PROTOCOL['integration_status'])
    assert base.file_sha(gate)==PROTOCOL['integration_status_sha256']
    integration=json.loads(gate.read_text())
    assert integration['status']=='completed_paper_window' and integration['deferred_serial_integration_exact']
    assert base.file_sha(args.attention_profiles)==integration['hardware_profiles']['sha256']
    assert PROTOCOL['arms']==[] and PROTOCOL['candidate_indices']==[6,7,8]
    assert PROTOCOL['protected_arms']==['row','tide']
    torch.set_num_threads(1)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    dispatch=install_frozen_attention(args.attention_profiles,query_bucket=128)
    base.ARGS=argparse.Namespace(length=4,decoder='compiled',scene='01',blocks=48,warmup=0,compare_native=False)
    original_config=base.config
    def config(a):
        c=derive_config(original_config(a),name='lingbot-published-history-retry',diffusion_model=dict(transformer=dict(window_size_t=18)))
        return dataclasses.replace(c,decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config;base.OUT=args.output
    assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='starting_merged_retry',pid=os.getpid(),cases=[],protocol=PROTOCOL,
        protocol_sha256=base.file_sha(args.protocol),application_FPS=False,human_quality_accepted=False,
        independent_input_arrivals=False,external_author_implementation=False,
        scope='Single unpublished child retry preserving actual batched accepted-parent clean; full host oracle excluded from application costs.',
        source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in PROTOCOL['sources_sha256']})
    assert base.state['source_sha256']==PROTOCOL['sources_sha256']
    base.save();app=Probe()
    try:
        with dynamo_config.patch(recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False),base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','0','--no-ui','--seed','20261108'])
        base.state.update(status='completed_merged_retry',active_phase=None)
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc());raise
    finally:
        base.state['attention_dispatch']=[d.counters() for d in dispatch]
        app.close();base.save()
