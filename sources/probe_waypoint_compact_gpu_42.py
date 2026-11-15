"""Fixed operator then single-append qualifications; separate GPU processes."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback

import torch
from tensordict import TensorDict
from torch.nn.attention.flex_attention import flex_attention
from torch.nn.functional import scaled_dot_product_attention
from world_engine.model.kv_cache import LayerKVCache
from world_engine.world_engine import COMPILE_OPTIONS
from waypoint_compact_history_41 import CompactLayerKVCache, install_before_first_frame

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
ROOT=R/'runs/waypoint_compact_gpu_42'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def selected(cache,k,v):
    ids=cache._mask_written.nonzero().flatten()
    return k.index_select(2,ids),v.index_select(2,ids)


def operator():
    torch.manual_seed(439)
    old=LayerKVCache(1,16,256*512,64,torch.bfloat16,512,8).cuda()
    compact=CompactLayerKVCache(1,16,256*512,64,torch.bfloat16,512,8).cuda()
    assert old.num_buckets==compact.num_buckets==32 and compact.L==32*512
    fn=torch.compile(flex_attention,fullgraph=True,dynamic=False,options=COMPILE_OPTIONS)
    q=torch.randn((1,512,32,64),device='cuda',dtype=torch.bfloat16).transpose(1,2)
    kv=torch.randn((2,1,16,512,64),device='cuda',dtype=torch.bfloat16)
    rows=[]
    for frame in (0,256):
        old.reset();compact.reset()
        for prior in range(0,frame,8):
            p=TensorDict({'f_pos':torch.full((1,512),prior,device='cuda',dtype=torch.long)},batch_size=[])
            data=kv*(1+prior/256)
            old.upsert(data,p,False);compact.upsert(data,p,False)
        p=TensorDict({'f_pos':torch.full((1,512),frame,device='cuda',dtype=torch.long)},batch_size=[])
        ka,va,ma=old.upsert(kv,p,False)
        kb,vb,mb=compact.upsert(kv,p,False)
        sa=selected(old,ka,va);sb=selected(compact,kb,vb)
        assert all(torch.equal(x,y) for x,y in zip(sa,sb,strict=True))
        assert torch.equal(old.kv[:,:,:,:compact.L],compact.kv[:,:,:,:compact.L])
        assert torch.equal(old.written[:compact.L],compact.written[:compact.L])
        assert int(ma.full_kv_num_blocks[0,0,0])==int(mb.full_kv_num_blocks[0,0,0])
        assert sb[0].shape[2]==(512 if frame==0 else 16384)
        y=fn(q,kb,vb,block_mask=mb,enable_gqa=True).clone();torch.cuda.synchronize()
        assert torch.isfinite(y).all().item()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            ref=scaled_dot_product_attention(q.float(),sb[0].float().repeat_interleave(2,1),
                sb[1].float().repeat_interleave(2,1))
        delta=y.float()-ref
        relative=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(ref))
        assert relative<0.01,relative
        rows.append(dict(frame=frame,ordered_KV_exact=True,logical_state_exact=True,
            valid_tokens=sb[0].shape[2],physical_tokens=compact.capacity,
            relative_L2_to_FP32=relative,max_absolute=float(delta.abs().max())))
    return dict(cases=rows,generated_model_blocks=0)


def model():
    import numpy as np
    from PIL import Image
    from omegaconf import OmegaConf
    from world_engine import WorldEngine
    A=R/'resources/waypoint_local_realtime_01'
    frozen=json.loads((R/'runs/waypoint_extended_history_38/source_manifest.json').read_text())
    for x in frozen['files']:
        if str(A) in x['path'] or '/Waypoint_Official_Source_01/' in x['path']:
            assert sha(Path(x['path']))==x['sha256'],x['path']
    torch.manual_seed(464);torch.cuda.manual_seed_all(464)
    engine=WorldEngine(str(A/'dit'),quant='fp8w8a8',device='cuda',dtype=torch.bfloat16,
        model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),
            'auto_aspect_ratio':False,'inference_fps':60,'global_window':256})
    assert OmegaConf.to_container(engine.model_cfg,resolve=True)==json.loads(
        (R/'runs/waypoint_extended_history_38/resolved_config.json').read_text())
    changed=install_before_first_frame(engine)
    assert [x['layer'] for x in changed]==[3,7,11,15,19,23]
    assert all(x['num_buckets']==32 and x['pinned_dilation']==8 and x['new_capacity']==33*512 for x in changed)
    kvbytes=sum(x.kv.numel()*x.kv.element_size() for x in engine.kv_cache.layers)
    assert kvbytes==1008*2**20 and all(x.kv.dtype==torch.bfloat16 for x in engine.kv_cache.layers)
    im=Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512),Image.Resampling.BILINEAR)
    seed=torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4,1,1,1)
    torch.compiler.cudagraph_mark_step_begin();engine.append_frame(seed);torch.cuda.synchronize()
    assert engine.frame_ts.item()==1 and all(torch.isfinite(l.kv).all().item() for l in engine.kv_cache.layers)
    return dict(changed=changed,KV_bytes=kvbytes,KV_MiB=kvbytes/2**20,
        config_matches38=True,encoded_append_completed=True,final_frame_ts=1,
        generated_model_blocks=0,finite_KV=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['operator','model'],required=True);mode=p.parse_args().mode
    protocol=json.loads((D/'Waypoint_Compact_GPU_42_protocol.json').read_text())
    assert sha(D/'Waypoint_Compact_History_41_CPU_audit.json')==protocol['CPU_audit_sha256']
    assert sha(D/'waypoint_compact_history_41.py')==protocol['adapter_sha256']
    assert COMPILE_OPTIONS==protocol['settings']['compile_options']
    preparation=json.loads((D/'Waypoint_Compact_GPU_42_preparation.json').read_text())
    for x in preparation['files']:assert sha(D/x['name'])==x['sha256'],x['name']
    B=ROOT/mode;B.mkdir(exist_ok=False)
    state=dict(status='running_compact42',mode=mode,pid=os.getpid(),
        proc_start_ticks=Path('/proc/self/stat').read_text().split(') ',1)[1].split()[19],
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(D/'Waypoint_Compact_GPU_42_protocol.json'))
    def save():
        (B/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        state['result']=(operator if mode=='operator' else model)()
        state['status']='passed_compact42_'+mode
    except BaseException:
        state.update(status='failed_compact42_'+mode,error=traceback.format_exc());raise
    finally:
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
        print(json.dumps({k:v for k,v in state.items() if k!='error'}))


if __name__=='__main__':
    with torch.inference_mode():main()
