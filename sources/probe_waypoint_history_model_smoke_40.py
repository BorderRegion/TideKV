"""One encoded seed append with the unchanged history256 configuration.

Fresh compiler caches and synchronous CUDA errors narrow the full-model failure.
No generated blocks, performance test, compiler-option grid, or upstream edits.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf
from world_engine import WorldEngine
from world_engine.world_engine import COMPILE_OPTIONS

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'
A=R/'resources/waypoint_local_realtime_01'
B=R/'runs/waypoint_history_model_smoke_40'


def main():
    assert os.environ['CUDA_LAUNCH_BLOCKING']=='1'
    assert os.environ['TORCHINDUCTOR_CACHE_DIR']==str(R/'cache/torchinductor-history-smoke-40')
    assert COMPILE_OPTIONS==dict(max_autotune=True,coordinate_descent_tuning=True,**{'triton.cudagraphs':True})
    B.mkdir(exist_ok=False)
    state=dict(status='loading',pid=os.getpid(),
        proc_start_ticks=Path('/proc/self/stat').read_text().split(') ',1)[1].split()[19],
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        generated_model_blocks=0,performance_measurement=False,compile_options=COMPILE_OPTIONS)
    def save():
        (B/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        torch.manual_seed(464);torch.cuda.manual_seed_all(464)
        engine=WorldEngine(str(A/'dit'),quant='fp8w8a8',device='cuda',dtype=torch.bfloat16,
            model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),
                'auto_aspect_ratio':False,'inference_fps':60,'global_window':256})
        cfg=OmegaConf.to_container(engine.model_cfg,resolve=True)
        reference=json.loads((R/'runs/waypoint_extended_history_38/resolved_config.json').read_text())
        assert cfg==reference
        im=Image.open(A/'crystal_desert_blade.jpg').convert('RGB').resize((1024,512),Image.Resampling.BILINEAR)
        seed=torch.from_numpy(np.array(im)).unsqueeze(0).repeat(4,1,1,1)
        state.update(status='first_encoded_append',resolved_config_exact_to_38=True);save()
        torch.compiler.cudagraph_mark_step_begin()
        engine.append_frame(seed)
        torch.cuda.synchronize()
        assert all(torch.isfinite(l.kv).all().item() for l in engine.kv_cache.layers)
        assert engine.frame_ts.item()==1
        state.update(status='passed_history40_first_append',final_frame_ts=1,
            KV_finite=True,allocated_GiB=torch.cuda.memory_allocated()/2**30,
            peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
    except BaseException:
        state.update(status='failed_history40_first_append',error=traceback.format_exc())
        raise
    finally:
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
        print(json.dumps({k:v for k,v in state.items() if k!='error'}))


if __name__=='__main__':
    with torch.inference_mode():main()
