"""CPU audit of qualified kernel replay, raw results and selected binaries."""
import hashlib
import json
from pathlib import Path
import shutil

import torch

R=Path('/home/ws/work/kv_video_exp')
OUT=R/'reports/Waypoint_Kernel_Replay_37'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def ts(x):
    data=x.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data).cast('B')).hexdigest()


def main():
    assert not OUT.exists() and not torch.cuda.is_initialized()
    roots=[R/('runs/waypoint_kernel_replay_37_r2_'+k) for k in ['a','b']]
    records={};manifest=[];binaries=[];fingerprints=[]
    for root in roots:
        replica=root.name[-1]
        if not root.exists():
            assert replica=='b' and not records['a']['reference_reproduced']
            continue
        state=json.loads((root/'status.json').read_text())
        assert state['status'] in ['completed_kernel37','stopped_kernel37_reference_not_reproduced']
        assert not Path('/proc',str(state['pid'])).exists()
        p=root/'sources/Waypoint_Kernel_Replay_37_r2_protocol.json';protocol=json.loads(p.read_text())
        s=json.loads((root/'summary.json').read_text());assert s['protocol_sha256']==sha(p)
        assert s['generated_model_blocks']==0 and not s['performance_trial']
        assert len(s['records'])==3 and s['sameprocess_repeats_exact']
        assert all({k:v for k,v in item.items() if k!='repeat'}=={k:v for k,v in s['records'][0].items() if k!='repeat'} for item in s['records'])
        raw=s['raw'];q=Path(raw['path']);assert q.stat().st_size==raw['bytes'] and sha(q)==raw['sha256']
        payload=torch.load(q,map_location='cpu',weights_only=False)
        assert {k:ts(v) for k,v in payload.items()}==s['records'][0]['outputs']
        assert all(torch.isfinite(v).all().item() for v in payload.values())
        refs={k:torch.load(path,map_location='cpu',weights_only=False)[2]['tails']['6'][0] for k,path in protocol['raw_paths'].items()}
        matched={k:ts(v)==ts(payload['k']) for k,v in refs.items()}
        numerical={}
        for name,value in refs.items():
            d=payload['k'].float()-value.float()
            numerical[name]=dict(changed_elements=int((d!=0).sum()),elements=d.numel(),
                MAE=float(d.abs().mean()),max_absolute=float(d.abs().max()),
                relative_L2=float(torch.linalg.vector_norm(d)/torch.linalg.vector_norm(value.float())))
        assert matched==s['records'][0]['saved_K_exact']
        assert any(matched.values())==s['reference_reproduced']
        fp=root/'input_fingerprints.json';assert sha(fp)==s['input_fingerprint_sha256'];fingerprints.append(json.loads(fp.read_text()))
        for role,item in s['records'][0]['launchers'].items():
            kernel=protocol['kernel_names'][role]
            path=R/'cache/triton-waypoint-official-01'/item['cache_hash']/(kernel+'.cubin')
            assert path.is_file() and sha(path)==item['cubin_sha256']
            binaries.append(dict(path=str(path),sha256=sha(path),role=role,replica=replica))
        for name,h in protocol['sources'].items():assert sha(root/'sources'/name)==h
        records[replica]=dict(**s,reference_numerical_differences=numerical)
        manifest += [dict(path=str(q),sha256=sha(q)) for q in [root/'status.json',root/'summary.json',p,fp]]+[raw]
    if len(fingerprints)==2:assert fingerprints[0]==fingerprints[1]
    cross=None
    if len(records)==2:
        a,b=[records[k]['records'][0] for k in ['a','b']]
        cross=dict(output_exact={k:a['outputs'][k]==b['outputs'][k] for k in a['outputs']},
            launcher_exact={k:a['launchers'][k]==b['launchers'][k] for k in a['launchers']})
    OUT.mkdir();(OUT/'binaries').mkdir()
    for item in binaries:
        target=OUT/'binaries'/(item['sha256']+'.cubin')
        if not target.exists():shutil.copy2(item['path'],target)
        item['frozen_copy']=str(target)
    result=dict(status='completed_kernel37_CPU_audit',replicas={k:dict(reference_reproduced=v['reference_reproduced'],record=v['records'][0],raw_bytes=v['raw']['bytes'],reference_numerical_differences=v['reference_numerical_differences']) for k,v in records.items()},
        crossprocess=cross,model_generated_blocks=0,sameprocess_repeats_exact=True,CUDA_initialized=False,
        binaries_verified_and_frozen=len(binaries),new_media_transfer_bytes=0,
        interpretation='Kernelreplay qualifies by savedK identity; actual selectedlaunchers andbinarySHA recorded. A matchinghistorical output doesnot recover that historicalprocess config. Any configcounterfactual needs directly observed differences, no grid.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (OUT/'manifest.json').write_text(json.dumps(dict(files=manifest,binaries=binaries),indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
