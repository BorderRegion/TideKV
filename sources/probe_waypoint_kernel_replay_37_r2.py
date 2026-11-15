"""Replay three frozen kernels on saved inputs; no model frames or FPS claim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback

import torch
from torch._inductor.codecache import PyCodeCache
from world_engine import WorldEngine
from probe_waypoint_consumer_deferral_19 import tensor_sha, tree_signature, cpu
from probe_waypoint_confirmation_08 import sha, utc, write

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'
A=R/'resources/waypoint_local_realtime_01'


def launcher_signature(kernel):
    result=[]
    for launch in kernel.launchers:
        cfg=launch.config
        if getattr(launch,'_is_static',False):
            # InstalledTorch staticlauncher stores its boundkernel in runner,
            # not launch.bin. Read the exact binary selected by that launcher.
            binary=launch.__globals__['runner'].__self__
            # load_kernel() may clear cubin_path. The launcher's cache_hash
            # identifies the exact binary in the installed Torch cache layout.
            from torch._inductor.runtime.triton_heuristics import triton_cache_dir
            path=Path(binary.cubin_path) if binary.cubin_path else Path(triton_cache_dir(0))/launch.cache_hash/(binary.name+'.cubin')
            assert path.is_file(), str(path)
            cubin=path.read_bytes()
            ptx_path=path.with_suffix('.ptx')
            ptx=ptx_path.read_text() if ptx_path.exists() else None
        else:
            binary=launch.__globals__['bin']
            cubin=binary.asm.get('cubin')
            ptx=binary.asm.get('ptx')
        result.append(dict(kwargs=cfg.kwargs,num_warps=cfg.num_warps,num_stages=cfg.num_stages,
            found_by_coordesc=getattr(cfg,'found_by_coordesc',False),cache_hash=launch.cache_hash,
            cubin_sha256=None if cubin is None else hashlib.sha256(cubin).hexdigest(),
            ptx_sha256=None if ptx is None else hashlib.sha256(ptx.encode()).hexdigest()))
    assert len(result)==1
    return result[0]


def main(replica,protocol_sha):
    root=R/('runs/waypoint_kernel_replay_37_r2_'+replica)
    assert not root.exists() and torch.is_inference_mode_enabled()
    pp=D/'Waypoint_Kernel_Replay_37_r2_protocol.json';assert sha(pp)==protocol_sha
    protocol=json.loads(pp.read_text())
    root.mkdir();(root/'sources').mkdir()
    state=dict(status='preflight_kernel37',pid=os.getpid(),created_utc=utc(),
               replica=replica,generated_model_blocks=0,performance_trial=False,sampler_pid=None)
    def save(**items):state.update(items,updated_utc=utc());write(root/'status.json',state)
    save()
    try:
        for name,h in protocol['sources'].items():
            p=D/name;assert sha(p)==h;shutil.copy2(p,root/'sources'/name)
        shutil.copy2(pp,root/'sources'/pp.name)
        for path,h in protocol['expected_files'].items():assert sha(Path(path))==h,path
        write(root/'source_manifest.json',dict(protocol_sha256=protocol_sha,files=protocol['expected_files']))
        torch.manual_seed(464);torch.cuda.manual_seed_all(464)
        save(status='loading_kernel37')
        engine=WorldEngine(str(A/'dit'),quant=None,device='cuda',dtype=torch.bfloat16,
            model_config_overrides={'ae_uri':str(A/'codec/taehv1_5.pth'),'auto_aspect_ratio':False})
        assert list(engine.model_cfg.scheduler_sigmas)==[1.,.9,.75,.3,0.]
        original_runtime=json.loads(Path(protocol['runtime_path']).read_text())
        assert tensor_sha(engine.model.denoise_step_emb.table)==original_runtime['cached_noise_table_sha256']
        assert [tensor_sha(b.cond_head.cache) for b in engine.model.transformer.blocks]==original_runtime['cached_cond_sha256']
        layer=engine.model.transformer.blocks[6]
        parameter_key='transformer.blocks.6.attn.qkv_proj.weight'
        expected_parameter=json.loads(Path(protocol['parameter_fingerprint_path']).read_text())[parameter_key]
        assert tree_signature(layer.attn.qkv_proj.weight)==expected_parameter
        original=[torch.load(Path(protocol['raw_paths'][k]),map_location='cpu',weights_only=False)[2] for k in ['a','b']]
        assert original[0]['kind']==original[1]['kind']=='segment'
        assert original[0]['start']==original[1]['start']==6
        assert tree_signature(original[0]['before'])==tree_signature(original[1]['before'])
        saved=original[0]['before']
        x=saved['x'].to('cuda',copy=True);cond=saved['cond'].to('cuda',copy=True)
        rope=[t.to('cuda',copy=True) for t in saved['rope']]
        assert list(x.shape)==[1,512,2048] and tuple(x.stride())==tuple(saved['x'].stride())
        assert list(layer.attn.qkv_proj.weight.shape)==[4096,2048]
        fingerprint=dict(x=tree_signature(x),cond=tree_signature(cond),rope=tree_signature(rope),
            qkv_weight=tree_signature(layer.attn.qkv_proj.weight),conditioning_buffers=tree_signature(dict(layer.cond_head.named_buffers())))
        write(root/'input_fingerprints.json',fingerprint)
        module=PyCodeCache.load_by_key_path('waypoint_kernel37_'+protocol['compiled_sha256'],protocol['compiled_path'])
        kernels={k:getattr(module,v) for k,v in protocol['kernel_names'].items()}
        stream=torch.cuda.current_stream().cuda_stream
        norm=torch.empty_strided((1,1,512,2048),(1048576,1,2048,1),device='cuda',dtype=torch.bfloat16)
        qkv=torch.empty_strided((512,4096),(4096,1),device='cuda',dtype=torch.bfloat16)
        k_float=torch.empty_strided((1,16,512,64),(524288,64,1024,1),device='cuda',dtype=torch.float32)
        records=[];raw=None
        for repeat in range(3):
            save(status='running_kernel37',repeat=repeat)
            kernels['norm'].run(x,cond,layer.cond_head.lut,layer.cond_head.oob,layer.cond_head.cache,norm,512,2048,stream=stream)
            kernels['qkv'].run(norm,layer.attn.qkv_proj.weight,qkv,512,1,1,stream=stream)
            kernels['k_transform'].run(qkv,rope[0],rope[1],k_float,8192,64,stream=stream)
            k=k_float.to(torch.bfloat16)
            torch.cuda.synchronize()
            assert torch.isfinite(norm).all().item() and torch.isfinite(qkv).all().item() and torch.isfinite(k).all().item()
            outputs=dict(norm=tensor_sha(norm),qkv=tensor_sha(qkv),k_float=tensor_sha(k_float),k=tensor_sha(k))
            configs={name:launcher_signature(kernel) for name,kernel in kernels.items()}
            matches={name:tensor_sha(original[j]['tails']['6'][0])==outputs['k'] for j,name in enumerate(['a','b'])}
            record=dict(repeat=repeat,outputs=outputs,launchers=configs,saved_K_exact=matches)
            if records:assert {k:v for k,v in record.items() if k!='repeat'}=={k:v for k,v in records[0].items() if k!='repeat'},'Kernel repeat differs'
            records.append(record)
            if repeat==0:
                path=root/'outputs.pt';torch.save(dict(norm=cpu(norm),qkv=cpu(qkv),k_float=cpu(k_float),k=cpu(k)),path)
                raw=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
        summary=dict(status='completed_kernel37' if any(records[0]['saved_K_exact'].values()) else 'stopped_kernel37_reference_not_reproduced',
            replica=replica,records=records,raw=raw,protocol_sha256=protocol_sha,
            reference_reproduced=any(records[0]['saved_K_exact'].values()),sameprocess_repeats_exact=True,
            input_fingerprint_sha256=sha(root/'input_fingerprints.json'),generated_model_blocks=0,performance_trial=False,
            note='Direct kernel replay is qualified only by savedK exact reproduction. Actuallauncher configs and cubin/PTX hashes captured; no historicalA/Bconfiguration inferred.')
        write(root/'summary.json',summary)
        save(status=summary['status'],reference_reproduced=summary['reference_reproduced'],saved_K_exact=records[0]['saved_K_exact'],sameprocess_repeats_exact=True)
    except BaseException:
        save(status='failed_kernel37',error=traceback.format_exc())
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replica',choices=['a','b'],required=True);p.add_argument('--protocol-sha',required=True)
    a=p.parse_args()
    with torch.inference_mode():main(a.replica,a.protocol_sha)
