"""Bounded compiled-cache/custom-attention ABI check before another model run."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import traceback
import torch
import torch._dynamo.config as dynamo_config
from lingbot.impl.transformer.impl.modules import _call_sage_attention
from lingbot_frozen_attention_95 import install as install_frozen_attention
from lingbot_bucketed_forcing_95 import BucketedKV
import lingbot_ring_value_95 as ring


def native_step(cache,k,v,q):
    cache.update(k,v)
    return _call_sage_attention(q,cache.cached_k(),cache.cached_v(),True,None)


def ring_step(cache,k,v,q):
    cache.update(k,v);meta=cache.v_ring_meta
    return ring.ring_sage(q,cache.cached_k(),cache.cached_v(),meta.offset,meta.sink,meta.window,None)


def run():
    torch.manual_seed(95);chunk=1560;sink=9360;window=18720;length=sink+window
    shape=(1,length,12,128)
    kval=torch.randn(shape,device='cuda',dtype=torch.bfloat16)
    vval=torch.randn((1,12,128,length),device='cuda',dtype=torch.bfloat16).permute(0,3,1,2)
    # Also qualify the new fallback over every cyclic phase, including FP8bits.
    fallback=[]
    offset=torch.zeros((),device='cuda',dtype=torch.int32)
    expected=ring._quantize_value_channels(vval,scale_max=2.,transpose_output=True)
    for phase in range(12):
        value=vval.clone();value[:,sink:]=torch.roll(vval[:,sink:],phase*chunk,dims=1)
        value=value.contiguous();offset.fill_(phase*chunk)
        observed=ring.quantize_any_layout(value,offset,sink,window)
        equal=torch.equal(expected[0].view(torch.uint8),observed[0].view(torch.uint8)) and torch.equal(expected[1],observed[1])
        fallback.append(dict(phase=phase,exact=equal));assert equal
    del value,observed,expected
    compiled_native=torch.compile(native_step,mode='max-autotune-no-cudagraphs',dynamic=True)
    compiled_ring=torch.compile(ring_step,mode='max-autotune-no-cudagraphs',dynamic=True)
    layouts=[];original=ring.quantize_any_layout
    def observe(value,*args):
        layouts.append(dict(shape=list(value.shape),stride=list(value.stride()),fallback=value.stride(1)!=1))
        return original(value,*args)
    ring.quantize_any_layout=observe
    results=[]
    for index,sparse in [(0,False),(17,False),(18,False),(29,False),(30,False),(1,True),(18,True),(29,True),(30,True)]:
        def create():
            cache=ring.BlockKVCache(k_shape=shape,v_shape=shape,seq_dim=1,chunk_size=chunk,
                sink_size=sink,window_size=window,device='cuda',dtype=torch.bfloat16)
            cache._k.copy_(kval);cache._v=vval.clone()
            cache._n_cached=min(index,18)*chunk;cache._prev_chunk_idx=index-1
            return cache
        a=create();base=create();b=ring.RingVCache(base,ring.RingMetadata(base));del base
        previous_offset=0 if index<=18 else ((index-18)%12)*chunk
        if previous_offset:b._v[:,sink:]=torch.roll(vval[:,sink:],previous_offset,dims=1)
        a.before_update(index);b.before_update(index)
        k=torch.randn((1,chunk,12,128),device='cuda',dtype=torch.bfloat16);v=-k
        if sparse:
            a.update(k,v);b.update(k,v)
            active=torch.arange(0,1560,47,device='cuda')
            ca=BucketedKV(a,active,False);cb=ring.RingSelectedKV(b,active,False)
            k=k[:,:128].clone();v=-k;q=k*.25
        else:ca=a;cb=b;q=k*.25
        expected=compiled_native(ca,k,v,q);observed=compiled_ring(cb,k,v,q)
        a.after_update(index);b.after_update(index)
        record=dict(index=index,sparse=sparse,output_exact=torch.equal(expected,observed),
                    output_relative_RMS=float((expected.float()-observed.float()).square().mean().sqrt()/expected.float().square().mean().sqrt().clamp_min(1e-8)),
                    K_exact=torch.equal(a._k,b._k),V_exact=torch.equal(a._v[:,:a._n_cached].cpu(),ring.logical_value_cpu(b)))
        results.append(record);state['cases']=results;save()
        assert record['output_exact'] and record['K_exact'] and record['V_exact'],record
        del a,b,ca,cb,k,v,q,expected,observed
    return dict(status='completed_compiled_qualification',cases=results,all_passed=True,
                fallback_checks=fallback,actual_V_layouts=layouts,fullmodel_runs=0,
                performance_claim=False,scope='Compiled mutatingcache + real frozenSage attention; filling/full/wrap and sparse writes, not fullmodelFPS.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--attention-profiles',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(exist_ok=False);dispatches=install_frozen_attention(args.attention_profiles,query_bucket=128)
    state=dict(status='running_compiled_qualification',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               module_sha256=hashlib.sha256(Path(ring.__file__).read_bytes()).hexdigest())
    def save():
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        (args.output/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        with dynamo_config.patch(recompile_limit=64,fail_on_recompile_limit_hit=True,suppress_errors=False):state.update(run())
    except BaseException:state.update(status='failed',error=traceback.format_exc());raise
    finally:save()
