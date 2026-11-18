"""CPU lifecycle checks with real cache/auxiliary components and proxy flow.

Only parent-clean/child-rollback ordering is tested. No trained-network,
GPU, speed or human-quality claim is made here.
"""
import json
from types import SimpleNamespace
import torch
import chunk_retry_harness_95 as h
from lingbot_candidate_checkpoint_01 import cache_digest
from lingbot_host_reference_95 import HostParentReference
from lingbot_kv_journal_01 import JournalRegistry
from lingbot_chunk_retry_95 import RetainedRollRegistry
from lingbot_merged_retry_95 import MergedRetryCheckpoint


@torch.no_grad()
def checks():
    torch.set_num_threads(1)
    rows=[]
    omitted_parent_clean=[]
    for index in [6,7,8,9]:
        h.FRAMES=4;h.TOKENS=16;h.BOOTSTRAP=index-1
        torch.manual_seed(95)
        h.DECODER=h.MemBlock(8,8,torch.nn.ReLU()).eval()
        p,c,m=h.bootstrap()
        h.generate(p,c,m,index-1)
        pending=HostParentReference(p,c,m)
        h.finalize(c,index-1)
        parent_clean=HostParentReference(p,c,m)
        expected=h.generate(p,c,m,index,angle=.03)
        h.finalize(c,index)
        expected_digest=cache_digest(c)
        expected_rng=p.diffusion_model.rng.get_state().clone()
        expected_history=[x.clone() for x in m.history]
        for kind in ['row','tide']:
            pending.restore()
            merged=SimpleNamespace(pipe=p,cache=c,pending=SimpleNamespace(autoregressive_index=index-1))
            rejects=[]
            with JournalRegistry() as jr,RetainedRollRegistry() as rr:
                for attempt in range(3):
                    cp=MergedRetryCheckpoint(merged,m,index,kind=kind,row_registry=jr,roll_registry=rr)
                    native_start=c.transformer_cache.start
                    if merged.pending is not None:
                        def start(child):
                            assert child==index
                            h.finalize(c,index-1)
                            for layer,b in enumerate(c.transformer_cache.network_cache.block_caches):
                                cp.parent_ready(layer,b)
                            merged.pending=None
                            native_start(child)
                        c.transformer_cache.start=start
                    observed=h.generate(p,c,m,index,angle=.1+.03*attempt if attempt<2 else .03)
                    if 'start' in vars(c.transformer_cache):del c.transformer_cache.start
                    if attempt<2:
                        cp.abort(poison_dead_tail=True)
                        rejects.append(dict(private_KV_bytes=cp.private_KV_copy_bytes,
                            auxiliary_bytes=cp.auxiliary_snapshot_bytes,
                            recovery_KV_copy_payload=cp.recovery_KV_copy_bytes))
                    else:
                        cp.commit()
                        assert h.equal_pair(expected,observed)
                        assert torch.equal(p.diffusion_model.rng.get_state(),expected_rng)
                        assert all(torch.equal(x,y) for x,y in zip(expected_history,m.history))
                        h.finalize(c,index)
                        assert cache_digest(c)==expected_digest
                        rows.append(dict(index=index,kind=kind,rejections=rejects,
                            output_fullcache_history_RNG_equal=True,commit_before_child_clean=True))
            parent_clean.restore()
        pending.restore()
        # A whole pre-child rollback would silently undo accepted-parent
        # clean work. Advancing only its metadata must expose that mistake.
        c.transformer_cache.finalize(index-1)
        wrong=h.generate(p,c,m,index,angle=.03)
        assert not h.equal_pair(expected,wrong)
        omitted_parent_clean.append(dict(index=index,output_mismatch_detected=True))
        parent_clean.release();pending.release()
    assert not torch.cuda.is_initialized()
    return dict(schema='external95_published_history_retry_CPU/v1',window_frames=18,total_history_frames=24,status='passed',cases=rows,
        omitted_parent_clean_negative_controls=omitted_parent_clean,
        GPU_used=False,trained_network=False,performance=False,human_quality=False,
        scope='Actual cache/camera/decoder/TF components, single-layer deterministic proxy flow; GPU merged compiled parent state requires separate qualification.')


if __name__=='__main__':
    original_make=h.make
    def make():
        p,c,m=original_make()
        kv=h.BlockKVCache(k_shape=(1,96,2,4),v_shape=(1,96,2,4),seq_dim=1,
            chunk_size=h.TOKENS,window_size=72,sink_size=24,device='cpu',dtype=torch.float32)
        kv._k.zero_();kv._v.zero_()
        c.transformer_cache.network_cache.block_caches=[h.CamCtrlBlockCache(
            self_attn=kv,cross_attn=None,reuse_key_history=True)]
        m.window_frames=18
        return p,c,m
    h.make=make
    print(json.dumps(checks()))
