"""Independent CPU check of the bounded continuous budget comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def tensor_sha(t):
    v=t.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(v).cast('B')).hexdigest()


def expected_groups(arm,frame):
    if arm=='full_P4':return int(frame>=164)
    if arm=='full_P8':return 4*int(frame%8==0)
    if arm=='half_immediate_P4':return 2*int(frame%4==0)
    if arm=='half_progressive_P4':return int(frame>=164 and frame%4 in [0,1])
    raise ValueError(arm)


def main(root,report):
    assert not torch.cuda.is_initialized()
    assert not report.exists()
    report.mkdir(parents=True)
    state=json.loads((root/'status.json').read_text())
    assert state['status']=='completed_fixed_budget31'
    assert state['total_generated_blocks']==2090 and len(state['runs'])==14
    qual=json.loads((root/'half_qualification.json').read_text())
    assert [x['parent'] for x in qual['checks']]==[164,168]
    for q in qual['checks']:
        assert all(q[k] for k in ['all_finite','no_pending_task','RNG_unchanged','upper_provisional_published'])
        assert q['eager_outer_prefix_exact'] and q['eager_outer_hashes']['full']==q['eager_outer_hashes']['prefix']
    manifest=[dict(path=str(root/'status.json'),sha256=sha(root/'status.json'))]
    all_records={}
    totals=dict(raw_blocks_verified=0,raw_RGB_frames_verified=0,raw_bytes=0)
    summaries=[]
    for entry in state['runs']:
        p=Path(entry['record']);r=json.loads(p.read_text())
        manifest.append(dict(path=str(p),sha256=sha(p)))
        assert r['tasks_drained']
        end=179 if r['warm'] else 195 if r['repeat'] and r['arm']=='half_immediate_P4' else 379
        assert [x['index'] for x in r['rows']]==list(range(161,end+1))
        assert all(x['clean_groups']==expected_groups(r['arm'],x['index']) for x in r['rows'])
        assert sum(x['clean_groups'] for x in r['rows'])==r['total_clean_groups']
        if r['warm']:continue
        assert r['new_graphs']==0
        all_records[r['name']]=r
        if r['repeat']:continue
        raw=r['raw'];p=Path(raw['path'])
        assert p.stat().st_size==raw['bytes'] and sha(p)==raw['sha256']
        manifest.append(raw)
        tensors=torch.load(p,map_location='cpu',weights_only=False)
        assert tensors['rgb'].shape==(876,512,1024,3) and tensors['rgb'].dtype==torch.uint8
        assert tensors['latents'].shape[0]==219 and torch.isfinite(tensors['latents']).all().item()
        for index,row in enumerate(r['rows']):
            assert tensor_sha(tensors['rgb'][index*4:(index+1)*4])==row['rgb_sha256']
            assert tensor_sha(tensors['latents'][index])==row['latent_sha256']
        totals['raw_blocks_verified']+=219
        totals['raw_RGB_frames_verified']+=876
        totals['raw_bytes']+=raw['bytes']
        del tensors
        assert r['total_clean_groups']==(216 if r['arm']=='full_P4' else 108)
        if r['arm']=='half_progressive_P4':
            retired=[x for x in r['events'] if x['event']=='retire_group']
            cancelled=[x for x in r['events'] if x['event']=='cancel_remaining']
            assert [(x['parent'],x['part'],x['at']) for x in retired]==[(p,k,p+k) for p in range(164,377,4) for k in [0,1]]
            assert [(x['parent'],x['at'],x['visible_prefix_groups']) for x in cancelled]==[(p,p+1,2) for p in range(164,377,4)]
            assert all(m['owned_bytes']==0 for m in r['memory'] if m['index']%4 in [1,2,3])
        if r['arm'] in ['full_P8','half_immediate_P4']:
            assert not r['events'] and r['sampled_private_owned_peak_bytes']==0
        summaries.append({k:r[k] for k in ['name','episode','arm','normal_start_sha256','total_clean_groups','sampled_private_owned_peak_bytes','sampled_scratch_peak_bytes','raw']})
    for ep in [466,467]:
        records=[r for r in all_records.values() if r['episode']==ep and not r['repeat']]
        assert len(records)==4 and len({r['normal_start_sha256'] for r in records})==1
        admitted=lambda r:[{k:x[k] for k in ['index','input','noise_sha256','rng_before','rng_after']} for x in r['rows']]
        prefix=lambda r:[{k:v for k,v in x.items() if k!='clean_groups'} for x in r['rows'][:4]]
        assert all(admitted(r)==admitted(records[0]) and prefix(r)==prefix(records[0]) for r in records)
    assert all_records['466_half_immediate_P4_repeat']['rows']==all_records['466_half_immediate_P4']['rows'][:35]
    for k in ['rows','events','final_state_signature']:
        assert all_records['466_full_P4_repeat'][k]==all_records['466_full_P4'][k]
    assert totals['raw_blocks_verified']==1752 and totals['raw_RGB_frames_verified']==7008
    assert not torch.cuda.is_initialized()
    result=dict(status='completed_fixed_budget31_independent_CPU_analysis',checks=totals,
        generated_blocks=2090,primary_branches=8,matched_normal_starts=2,
        common_input_noise=True,common_first4_blocks_exact=True,exact_repeat_prefix_blocks=35,exact_full_reference_repeat_blocks=219,
        all_tasks_drained=True,no_new_graphs_after_warmup=True,CUDA_initialized=False,
        half_qualification=qual,arms=summaries,quality_received=False,
        interpretation='Measured maintenance group count halves for each budget arm. New continuous acceptability is pending. Diagnostics are not deployment FPS or realtime evidence; ordinary same-budget baselines receive full credit.')
    (report/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (report/'manifest.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],checks=totals,CUDA_initialized=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('/home/ws/work/kv_video_exp/runs/waypoint_fixed_budget_31_r4'))
    p.add_argument('--report',type=Path,default=Path('/home/ws/work/kv_video_exp/reports/Waypoint_Fixed_Budget_31'))
    a=p.parse_args();main(a.root,a.report)
