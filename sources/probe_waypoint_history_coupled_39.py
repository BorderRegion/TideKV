"""Coupled upstream upsert plus attention, same fixed global256 shape."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import traceback

import torch
from torch.nn.attention.flex_attention import flex_attention
from torch.nn.functional import scaled_dot_product_attention
from tensordict import TensorDict
from world_engine.model.kv_cache import LayerKVCache
from world_engine.world_engine import COMPILE_OPTIONS

R=Path('/home/ws/work/kv_video_exp')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--window',type=int,choices=[256],required=True)
    args=parser.parse_args()
    out=R/f'runs/waypoint_history_coupled_39_w{args.window}'
    out.mkdir(exist_ok=False)
    state=dict(status='running',pid=os.getpid(),window=args.window,
        proc_start_ticks=Path('/proc/self/stat').read_text().split(') ',1)[1].split()[19],
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cases=[],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        generated_model_blocks=0,performance_measurement=False)
    def save():
        (out/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        torch.manual_seed(439)
        cache=LayerKVCache(1,16,args.window*512,64,torch.bfloat16,512,8).cuda()
        q=torch.randn((1,512,32,64),device='cuda',dtype=torch.bfloat16).transpose(1,2)
        kv=torch.randn((2,1,16,512,64),device='cuda',dtype=torch.bfloat16)
        # Preserve physical K/V shape and real sparse-mask buffers. Only valid
        # history changes; frame0 and full-history masks are runtime tensors.
        def coupled(q,kv,pos):
            k,v,bm=cache.upsert(kv,pos,False)
            return flex_attention(q,k,v,block_mask=bm,enable_gqa=True)
        fn=torch.compile(coupled,fullgraph=True,dynamic=False,options=COMPILE_OPTIONS)
        for frame in [0,256]:
            cache.reset()
            if frame:
                for prior in range(0,frame,8):
                    pos=TensorDict({'f_pos':torch.full((1,512),prior,device='cuda',dtype=torch.long)},batch_size=[])
                    cache.upsert(kv*(1+prior/256),pos,False)
            pos=TensorDict({'f_pos':torch.full((1,512),frame,device='cuda',dtype=torch.long)},batch_size=[])
            k,v,bm=cache.upsert(kv,pos,False)
            indices=cache._mask_written.nonzero().flatten()
            count=int(bm.full_kv_num_blocks[0,0,0].item())
            assert count*128==len(indices)
            torch.cuda.synchronize()
            state.update(phase='compiled_flex_call',frame=frame,valid_tokens=len(indices));save()
            y=fn(q,kv,pos).clone()
            torch.cuda.synchronize()
            assert torch.isfinite(y).all().item()
            # Independent dense FP32 reference reads only selected valid tokens.
            kr=k.index_select(2,indices).float().repeat_interleave(2,dim=1)
            vr=v.index_select(2,indices).float().repeat_interleave(2,dim=1)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                ref=scaled_dot_product_attention(q.float(),kr,vr)
            delta=y.float()-ref
            relative=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(ref))
            assert relative<0.01,relative
            state['cases'].append(dict(frame=frame,valid_tokens=len(indices),
                Q_shape=list(q.shape),Q_stride=list(q.stride()),K_shape=list(k.shape),
                relative_L2_to_FP32_math=relative,max_absolute=float(delta.abs().max()),finite=True))
            del kr,vr,ref,y,delta
            save()
        state['status']='passed_coupled_attention39'
    except BaseException:
        state.update(status='failed_coupled_attention39',error=traceback.format_exc())
        raise
    finally:
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()
        print(json.dumps({k:v for k,v in state.items() if k!='error'}))


if __name__=='__main__':
    with torch.inference_mode():main()
