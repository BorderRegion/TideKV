"""Actual upstream vs compact cache: exact logical reads at every step, CPU."""
import datetime
import hashlib
import json
import os
from pathlib import Path

import torch
from tensordict import TensorDict
from world_engine.model.kv_cache import LayerKVCache
from waypoint_compact_history_41 import CompactLayerKVCache

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'


def selected(cache,mask,k,v):
    count=int(mask.full_kv_num_blocks[0,0,0])
    blocks=mask.full_kv_indices[0,0,0,:count].tolist()
    indices=torch.tensor([b*128+j for b in blocks for j in range(128)])
    assert torch.equal(indices,cache._mask_written.nonzero().flatten())
    return k.index_select(2,indices),v.index_select(2,indices)


def run(window):
    args=(1,2,window*128,4,torch.float32,128,8)
    a=LayerKVCache(*args);b=CompactLayerKVCache(*args)
    assert a.num_buckets==b.num_buckets==window//8
    checked=0
    for frame in range(320):
        kv=torch.arange(2*2*128*4,dtype=torch.float32).reshape(2,1,2,128,4)/2048+frame
        pos=TensorDict({'f_pos':torch.full((1,128),frame,dtype=torch.long)},batch_size=[])
        for frozen in [True,False]:
            ka,va,ma=a.upsert(kv,pos,frozen)
            kb,vb,mb=b.upsert(kv,pos,frozen)
            ra=selected(a,ma,ka,va);rb=selected(b,mb,kb,vb)
            assert all(torch.equal(x,y) for x,y in zip(ra,rb,strict=True))
            end=a.num_buckets*a.tpf
            assert torch.equal(a.kv[:,:,:,:end],b.kv[:,:,:,:b.L])
            assert torch.equal(a.kv[:,:,:,a.L:],b.kv[:,:,:,b.L:])
            assert torch.equal(a.written[:end],b.written[:b.L])
            assert not a.written[end:a.L].any()
            checked+=1
    a.reset();b.reset()
    assert not a.written[:a.L].any() and not b.written[:b.L].any()
    return dict(global_window=window,persistent_slots=b.num_buckets,
        actual_attention_reads_exact=checked,whole_logical_state_exact=True,
        original_capacity=a.capacity,compact_capacity=b.capacity)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    rows=[run(128),run(256)]
    files=[Path(__file__),D/'waypoint_compact_history_41.py',
        D/'Waypoint_Official_Source_01/src/model/kv_cache.py']
    result=dict(status='passed_compact41_CPU_logical_equivalence',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        results=rows,CUDA_initialized=False,model_generated_blocks=0,
        all_model_KV_MiB={
            '128_original':2160,'128_compact':816,
            '256_original':3696,'256_compact':1008},
        sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
        claim='Exact ordered selected K/V tensors and persistent logical state, actual CPU upstream implementation. No attention output/GPU runtime/performance/quality qualification.',
        attribution='Generic allocation improvement shared by strong ordinary baseline and ROB. No inference-time packing or gather in the implementation; audit gather is CPU reference only.',
        GPU_installation_tested=False)
    with (D/'Waypoint_Compact_History_41_CPU_audit.json').open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
