"""Check a frozen hardware tile lookup on actual GPU tensors, no model FPS."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import torch
from flashdreams.accelerated.multi_head_attention.triton.scaled_fp8_attention import scaled_fp8_attention
from lingbot_frozen_attention_95 import install


def main(path, output):
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    torch.manual_seed(95)
    k = torch.randn(1,28080,12,128,device='cuda',dtype=torch.bfloat16)
    v = torch.randn(1,12,128,28080,device='cuda',dtype=torch.bfloat16).permute(0,3,1,2)
    q = torch.randn(1,1560,12,128,device='cuda',dtype=torch.bfloat16)
    def call(x):
        return scaled_fp8_attention(x,k,v,use_tma=True,qk_quantization_blocks=(128,64),use_fp16_pv=True)
    originals = {}
    for length in [37,128,617,1001,1560]:
        originals[length] = call(q[:,:length].contiguous()).clone()
    dispatches = install(path)
    rows = []
    for length, reference in originals.items():
        x = q[:,:length].contiguous()
        observed = call(x)
        error = float((observed.float()-reference.float()).square().mean().sqrt()/reference.float().square().mean().sqrt())
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(10):
            call(x)
        torch.cuda.synchronize()
        rows.append(dict(query_length=length,relative_rms=error,exact=torch.equal(observed,reference),
                         warm_wall_ms_per_call=(time.perf_counter()-started)*100))
    result = dict(status='completed',rows=rows,counters=[d.counters() for d in dispatches],
                  no_padding=True,no_attention_benchmarking=True,not_model_FPS_or_quality=True,
                  passed=all(r['relative_rms']<.01 for r in rows) and rows[-1]['exact'])
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    assert result['passed'],result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--profiles',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert not a.output.exists()
    main(a.profiles,a.output)
