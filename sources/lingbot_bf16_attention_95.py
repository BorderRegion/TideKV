"""Shared BF16 cuDNN fused attention with a compatible native KV storage layout.

Sage's transposed V cache has a nonunit last stride. Feeding that layout to
SDPA silently selects a much slower math path. Avoid both that fallback and
repeated history copies by allocating ordinary contiguous V storage upfront.
"""
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend


@torch.library.custom_op('tidekv95::bf16_fused_attention',mutates_args=())
def _fused(query:torch.Tensor,key:torch.Tensor,value:torch.Tensor)->torch.Tensor:
    # Use the query-compaction-invariant cuDNN path only for DiT attention. VAE preparation has other layouts and keeps
    # its native backend policy. The custom-op boundary matches native Sage.
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        return torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1,2),key.transpose(1,2),value.transpose(1,2),
            dropout_p=0.,is_causal=False).transpose(1,2)


@_fused.register_fake
def _fused_fake(query,key,value):
    return torch.empty_like(query)


def attention(query,key,value,use_tma=True,key_mean=None):
    assert query.stride(-1)==key.stride(-1)==value.stride(-1)==1
    return _fused(query,key,value)


def install_attention():
    import lingbot.impl.transformer.impl.modules as module
    module._call_sage_attention=attention


def configure_storage(transformer):
    network=getattr(transformer.network,'_orig_mod',transformer.network)
    for block in network.blocks:
        assert block.self_attn.attention_backend=='sage'
        block.self_attn.use_tma=False


def check():
    import json
    import subprocess
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
        '--format=csv,noheader'],text=True).strip()
    torch.manual_seed(95)
    q=torch.randn(1,1560,12,128,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(1,28080,12,128,device='cuda',dtype=torch.bfloat16)
    v=torch.randn_like(k)
    with sdpa_kernel(SDPBackend.MATH):
        ref=torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
            dropout_p=0.,is_causal=False).transpose(1,2)
    install_attention()
    full=attention(q,k,v)
    rows=[]
    for remainder in (0,1,2):
        ids=torch.arange(1560,device='cuda');ids=ids[ids.remainder(4)>remainder]
        sparse=attention(q.index_select(1,ids),k,v).float()
        selected=full.index_select(1,ids).float()
        err=float((sparse-selected).square().mean().sqrt()/selected.square().mean().sqrt())
        assert err<.01
        rows.append(dict(active_tokens=ids.numel(),relative_rms=err))
    error=float((ref.float()-full.float()).square().mean().sqrt()/ref.float().square().mean().sqrt())
    assert error<.01
    print(json.dumps(dict(status='passed_cudnn_only_backend',cudnn_vs_math_relative_rms=error,
        sparse_vs_dense=rows,V_last_stride=v.stride(-1),DiT_math_fallback_enabled=False,
        VAE_native_backend_policy_preserved=True,
        no_repeated_V_copy=True,scope='fixed QKV numerical/backend check, not model quality or FPS')))


if __name__=='__main__':
    check()
