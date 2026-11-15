"""Actual upstream upsert overwrite proof and permission/order counterexamples."""
import json
from types import SimpleNamespace
from unittest.mock import patch
import torch
from tensordict import TensorDict
import world_engine.model.kv_cache as kv
from waypoint_compact_history_41 import CompactLayerKVCache
from waypoint_liveness_pool_48 import LivenessProgressivePool,maintain48
from check_waypoint_progressive_pool_20 import Engine,signature
from check_waypoint_segmented_fp8_47 import CompactLayer
from check_waypoint_continuation_driver_21 import Pool,Engine as RouteEngine
from waypoint_complete_p8_32 import maintain32


def main():
    assert not torch.cuda.is_initialized();checks=0
    with patch.object(kv,'make_block_mask',lambda t,c,mask:mask.clone()):
        for dilation in (1,8):
            for frozen in (False,True):
                for full in (False,True):
                    for frame in (256,257,259,260):
                        make=lambda:CompactLayerKVCache(1,1,512,2,torch.float32,2,8) if dilation==8 else kv.LayerKVCache(1,1,32,2,torch.float32,2,1)
                        a,b=make(),make()
                        a.kv.copy_(torch.arange(a.kv.numel()).reshape_as(a.kv))
                        a.written.fill_(True)
                        if not full:a.written[::3]=False
                        a.written[a.L:]=True
                        b.kv.copy_(a.kv);b.written.copy_(a.written)
                        a._mask_written.fill_(True);b._mask_written.fill_(False)
                        b.kv[:,:,:,b.L:].fill_(float('nan'))
                        current=torch.arange(8,dtype=torch.float32).reshape(2,1,1,2,2)+999
                        pos=TensorDict({'f_pos':torch.full((1,2),frame)},batch_size=[1,2])
                        x=a.upsert(current,pos,frozen);y=b.upsert(current,pos,frozen)
                        assert all(torch.equal(u,v) for u,v in zip(x,y,strict=True))
                        assert torch.equal(a.kv,b.kv) and torch.equal(a.written,b.written)
                        checks+=1
    import check_waypoint_progressive_pool_20 as lifecycle
    original=lifecycle.Layer;lifecycle.Layer=CompactLayer;rejected=[]
    try:
        with patch('torch.cuda.current_stream',return_value=SimpleNamespace(cuda_stream=48)):
            p=LivenessProgressivePool(Engine());p.latest=255
            lease=p.begin(torch.ones(1),{'frame_idx':torch.tensor([[256]])},256)
            def reject(name,frame):
                before=signature(p)
                try:p.advance_after_publication(lease,frame)
                except RuntimeError:pass
                else:raise AssertionError(name)
                assert signature(p)==before;rejected.append(name)
            reject('unconsumed_parent_tail',256)
            p.publish_provisional(256)
            reject('wrong_next_boundary',257)
            reject('previous_boundary',255)
    finally:lifecycle.Layer=original
    class LiveRoute(Pool):
        def advance_after_publication(self,lease,frame):
            assert frame==self.latest==self.task.frame+self.task.next_part
            self.advance(lease)
    p,q=LiveRoute('progressive_P8'),Pool('progressive_P8');p.latest=q.latest=160
    e,f=RouteEngine(),RouteEngine()
    rows=[maintain48(e,p,None,None,i) for i in range(161,380)]
    ref=[maintain32(f,q,'progressive_P8',None,None,i) for i in range(161,380)]
    assert rows==ref and p.parts==q.parts and p.events==q.events and p.task is q.task is None
    print(json.dumps(dict(status='passed_liveness48_CPU_contract',actual_upsert_poison_cases=checks,
        rejected=rejected,P8_routing_equal_blocks=219,CUDA_initialized=False,
        scope='Actual upstream upsert overwrites selftail/mask before its returned read; current publication must already have consumed the previous tail. Persistent ring/history is not dead.'),indent=2))
if __name__=='__main__':main()
