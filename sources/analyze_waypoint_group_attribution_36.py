"""Audit paired process/operator evidence onCPU; no automatic cause/Q assignment."""
import hashlib
import json
from pathlib import Path

import torch

R=Path('/home/ws/work/kv_video_exp')
OUT=R/'reports/Waypoint_Group_Attribution_36'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def tensor_sha(x):
    a=x.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def signature(x):
    if torch.is_tensor(x):return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=tensor_sha(x))
    if isinstance(x,dict):return {k:signature(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [signature(v) for v in x]
    return x


def differences(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        assert a.keys()==b.keys(),path
        return [r for k in a for r in differences(a[k],b[k],path+'.'+str(k))]
    if isinstance(a,list) and isinstance(b,list):
        assert len(a)==len(b),path
        return [r for i,(x,y) in enumerate(zip(a,b)) for r in differences(x,y,path+f'[{i}]')]
    return [] if a==b else [path]


def numeric(a,b,path=''):
    if torch.is_tensor(a):
        assert a.shape==b.shape and a.dtype==b.dtype
        if torch.equal(a,b):return []
        x,y=a.double(),b.double();d=(x-y).abs()
        return [dict(path=path,shape=list(a.shape),dtype=str(a.dtype),MAE=float(d.mean()),
                     max_absolute=float(d.max()),relative_L2=float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(x).clamp_min(1e-30)))]
    if isinstance(a,dict):return [r for k in a for r in numeric(a[k],b[k],path+'.'+str(k))]
    if isinstance(a,list):return [r for i,(x,y) in enumerate(zip(a,b,strict=True)) for r in numeric(x,y,path+f'[{i}]')]
    assert a==b,path
    return []


def main():
    assert not torch.cuda.is_initialized() and not OUT.exists()
    torch.set_num_threads(4)
    runs={};raw={};manifest=[];catalogs={}
    for replica in ['a','b']:
        root=R/('runs/waypoint_group_attribution_36_'+replica)
        status=json.loads((root/'status.json').read_text())
        assert status['status']=='completed_group36' and status['sampler_pid'] is None
        assert not Path('/proc',str(status['pid'])).exists()
        assert status['total_generated_blocks']==92 and len(status['runs'])==4
        pp=root/'sources/Waypoint_Group_Attribution_36_protocol.json';p=json.loads(pp.read_text())
        for name,h in p['sources'].items():assert sha(root/'sources'/name)==h
        records=[json.loads((root/f'run{i}.json').read_text()) for i in range(4)]
        for spec,x in zip(p['windows'],records,strict=True):
            assert all(x[k]==v for k,v in spec.items()) and x['protocol_sha256']==sha(pp)
            assert x['new_graphs']==0 and x['tasks_drained'] and not x['performance_trial']
            assert [r['index'] for r in x['rows']]==list(range(164,172))
            assert sum(r['maintenance']['clean_units'] for r in x['rows'])==4
        comparable=lambda x:{k:x[k] for k in ['rows','final_state_signature','events']}
        assert comparable(records[1])==comparable(records[2])==comparable(records[3])
        assert records[2]['trace']==records[3]['trace']
        spec=records[2]['raw'];rawpath=Path(spec['path'])
        assert sha(rawpath)==spec['sha256'] and rawpath.stat().st_size==spec['bytes']
        payload=torch.load(rawpath,map_location='cpu',weights_only=False)
        assert len(payload)==5
        for item,event in zip(payload,records[2]['trace'],strict=True):
            assert item['kind']==event['kind']
            assert signature(item['before'])==event['before'] and signature(item['after'])==event['after']
            if item['kind']=='segment':assert signature(item['tails'])==event['tails']
        catalogs[replica]=json.loads((root/'compiled_catalog.json').read_text())
        for item in catalogs[replica]:assert sha(Path(item['frozen_copy']))==item['sha256']
        extra={n:json.loads((root/n).read_text()) for n in ['parameter_fingerprints.json','runtime.json','backend_flags.json']}
        runs[replica]=dict(records=records,extra=extra);raw[replica]=payload
        paths=[root/'status.json',pp,root/'compiled_catalog.json']+[root/f'run{i}.json' for i in range(4)]+[root/n for n in extra]
        manifest += [dict(path=str(q),sha256=sha(q)) for q in paths]+[spec]
    assert runs['a']['extra']==runs['b']['extra']
    assert len({x['prefix_state_sha256'] for replica in runs.values() for x in replica['records']})==1
    output_comparison={}
    for i in [0,1]:
        a,b=runs['a']['records'][i],runs['b']['records'][i]
        output_comparison[a['arm']]={k:[r['index'] for r,s in zip(a['rows'],b['rows'],strict=True) if r[k]!=s[k]] for k in ['rgb_sha256','latent_sha256','noise_sha256']}
    stages=[]
    for i,(a,b) in enumerate(zip(runs['a']['records'][2]['trace'],runs['b']['records'][2]['trace'],strict=True)):
        fields=['before','after']+(['cache_before','frozen_before','tails','masks_after'] if a['kind']=='segment' else [])
        stages.append(dict(ordinal=i,kind=a['kind'],start=a.get('start'),
            difference_paths={k:differences(a[k],b[k]) for k in fields},
            tensor_differences=numeric(raw['a'][i],raw['b'][i])))
    hashes={k:{x['sha256'] for x in v} for k,v in catalogs.items()}
    summary=dict(status='completed_paired_group36_CPU_audit',total_generated_blocks=184,
        sameprocess_observer_output_exact=True,sameprocess_group_repeat_exact=True,
        parameter_fingerprints_equal=True,runtime_and_backendflags_equal=True,common_prefix=True,
        crossprocess_output=output_comparison,group_stages=stages,
        compiled_sources=dict(common_count=len(hashes['a']&hashes['b']),
            only_a=[x for x in catalogs['a'] if x['sha256'] not in hashes['b']],
            only_b=[x for x in catalogs['b'] if x['sha256'] not in hashes['a']]),
        CUDA_initialized=False,performance_trial=False,human_quality_inferred=False,
        interpretation='First differing boundary distinguishes differing true inputs from differing compiled-operation outputs. Source-code identity/difference alone is not proof of numerical rootcause; inspect implicated modules before attribution.')
    OUT.mkdir()
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'manifest.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['group_stages','compiled_sources']}))
    print(json.dumps(dict(group_differences=[dict(kind=x['kind'],start=x['start'],paths=x['difference_paths']) for x in stages],compiled_common=summary['compiled_sources']['common_count'],only_a=len(summary['compiled_sources']['only_a']),only_b=len(summary['compiled_sources']['only_b']))))


if __name__=='__main__':main()
