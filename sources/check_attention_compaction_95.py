"""Isolate query compaction numerics; no model speed/quality inference."""
import json
import subprocess
import torch
import torch.nn.functional as F
from lingbot.impl.transformer.impl.modules import _call_sage_attention


def main():
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
        '--format=csv,noheader'],text=True).strip()
    torch.manual_seed(95)
    q = torch.randn(1, 1560, 12, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(1, 28080, 12, 128, device='cuda', dtype=torch.bfloat16)
    v = torch.randn(1, 12, 128, 28080, device='cuda', dtype=torch.bfloat16).permute(0,3,1,2)
    def sage(x):
        return _call_sage_attention(x, k, v, True, None)
    def bf16(x):
        return F.scaled_dot_product_attention(x.transpose(1,2), k.transpose(1,2),
            v.transpose(1,2), dropout_p=0., is_causal=False).transpose(1,2)
    rows = []
    with torch.inference_mode():
        for name, fn in [('native_sage_quantized',sage), ('bf16_sdpa',bf16)]:
            full = fn(q)
            for remainder in [0, 1, 2]:
                indices = torch.arange(1560, device='cuda')
                indices = indices[indices.remainder(4) > remainder]
                a = full.index_select(1, indices).float()
                b = fn(q.index_select(1, indices)).float()
                rows.append(dict(backend=name, active_tokens=indices.numel(),
                    exact_equal=torch.equal(a,b), max_abs=float((a-b).abs().max()),
                    relative_rms=float((a-b).square().mean().sqrt()/a.square().mean().sqrt())))
    print(json.dumps(dict(status='completed_attention_numeric_isolation',rows=rows,
        input='Fixed random Q,K,V tensors at Lingbot actual dimensions; only select query rows. No weights or video generation.',
        interpretation='Mathematical attention for selected queries is invariant to removal of other queries; quantized grouping may change it.',
        model_performance_qualified=False, model_quality_assessed=False)))


if __name__ == '__main__':
    main()
