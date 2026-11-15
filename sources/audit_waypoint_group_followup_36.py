"""Describe first-layer differences and current autotune cache;CPU only."""
import datetime
import hashlib
import inspect
import json
from pathlib import Path

import torch
from torch._inductor.codecache import torch_key
from torch._inductor.runtime.autotune_cache import AutotuneCache

R=Path('/home/ws/work/kv_video_exp')


def main():
    assert not torch.cuda.is_initialized()
    paths=[R/f'runs/waypoint_group_attribution_36_{k}/group_tensors.pt' for k in ['a','b']]
    a,b=[torch.load(p,map_location='cpu',weights_only=False)[2] for p in paths]
    stats=[]
    for i,name in [(0,'K'),(1,'V')]:
        x,y=a['tails']['6'][i],b['tails']['6'][i]
        d=(x.float()-y.float()).abs()
        changed=x!=y
        bits=(x.contiguous().view(torch.int16).int()-y.contiguous().view(torch.int16).int()).abs()
        signs_equal=bool(((x<0)==(y<0)).all())
        stats.append(dict(kind=name,elements=x.numel(),changed_elements=int(changed.sum()),
            changed_fraction=float(changed.float().mean()),MAE=float(d.mean()),max_absolute=float(d.max()),
            same_sign_each_element=signs_equal,integer_encoding_distance_histogram={str(int(k)):int(v) for k,v in zip(*torch.unique(bits[changed],return_counts=True))}))
    p=R/'runs/waypoint_group_attribution_36_a/compiled_sources/246ce0faf38d2e69b0a9b28c898721869a8fd7580ad045349bd3cf05e821eaa7.py'
    kernels=[line.split(': ',1)[1] for line in p.read_text().splitlines() if line.startswith('# kernel path:')][:3]
    entries=[]
    for kernel in kernels:
        key=AutotuneCache._prepare_key(kernel)
        h=hashlib.sha256();h.update(key.encode());h.update(torch_key())
        cache=Path(kernel).parent/(h.hexdigest()+'.best_config')
        entries.append(dict(kernel_path=kernel,cache_path=str(cache),exists=cache.exists(),
            sha256=None if not cache.exists() else hashlib.sha256(cache.read_bytes()).hexdigest(),
            mtime_utc=None if not cache.exists() else datetime.datetime.fromtimestamp(cache.stat().st_mtime,datetime.timezone.utc).isoformat(),
            content=None if not cache.exists() else json.loads(cache.read_text())))
    source=Path(inspect.getfile(AutotuneCache))
    result=dict(status='completed_group36_first_layer_CPU_followup',checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        first_layer_index_zero_based=6,first_layer_KV=stats,
        saved_input_strides={k:dict(a=list(a['before'][k].stride()),b=list(b['before'][k].stride())) for k in ['x','v','cond']},
        inspected_compiled_module=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()),
        autotune_implementation=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        current_autotune_cache=entries,cache_snapshot_scope='Observed only after both processes exited; cannot reconstruct actual A runtime configuration from this snapshot.',
        interpretation='Earliest divergence is sparse in layer6 KV and then amplifies. Identical compiledPython source does not capture selected Triton launch configurations. Cache timestamps show some entries rewritten during B; actual per-process launcher configs were not recorded, so autotune causality remains a hypothesis.',
        CUDA_initialized=False,new_generation_blocks=0,new_media_transfer_bytes=0)
    out=R/'reports/Waypoint_Group_Attribution_36/followup.json'
    assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],first_layer_KV=stats)))


if __name__=='__main__':main()
