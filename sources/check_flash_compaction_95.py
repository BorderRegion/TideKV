"""Diagnose fused-attention query-shape numerical differences, no model timing."""
import json
import subprocess
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend


def main():
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    torch.manual_seed(95)
    q=torch.randn(1,1560,12,128,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(1,28080,12,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
    ids=torch.arange(1560,device='cuda');ids=ids[ids.remainder(4)>2]
    rows=[]
    for name,backend in [('flash',SDPBackend.FLASH_ATTENTION),('cudnn',SDPBackend.CUDNN_ATTENTION),('efficient',SDPBackend.EFFICIENT_ATTENTION)]:
        try:
            with sdpa_kernel(backend):
                def apply(x):return F.scaled_dot_product_attention(x.transpose(1,2),k.transpose(1,2),v.transpose(1,2),dropout_p=0.,is_causal=False).transpose(1,2)
                dense=apply(q).index_select(1,ids).float()
                for size in ([390,512,1024,1560] if name=='flash' else [390]):
                    selected=q.index_select(1,ids)
                    if size>390:selected=torch.cat([selected,selected.new_zeros(1,size-390,12,128)],dim=1)
                    observed=apply(selected)[:,:390].float()
                    error=float((observed-dense).square().mean().sqrt()/dense.square().mean().sqrt())
                    rows.append(dict(backend=name,query_size=size,active_queries=390,relative_rms=error,exact_equal=torch.equal(dense,observed)))
        except RuntimeError as e:
            rows.append(dict(backend=name,error=str(e)))
    print(json.dumps(dict(status='completed_query_shape_diagnostic',rows=rows,not_model_performance=True)))


if __name__=='__main__':main()
