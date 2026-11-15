"""Independent CPU raw-output audit; Q and information value remain unlabelled."""
import hashlib
import json
from pathlib import Path
import subprocess
import torch

R=Path('/home/ws/work/kv_video_exp')
B=R/'runs/waypoint_value_choice_29_r1'
O=R/'reports/Waypoint_Value_Choice_29'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def ts(x):
    b=x.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(b).cast('B')).hexdigest()


def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')


def main():
    status=json.loads((B/'status.json').read_text())
    assert status['status']=='completed_value_choice29' and status['sampler_closed']
    assert status['total_generated_blocks']==385 and len(status['runs'])==11
    O.mkdir(exist_ok=False)
    files=[]
    for p in [B/'status.json',B/'source_manifest.json',B/'runtime.json',B/'CPU_check.json']:
        files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
    records={}
    common_future=None
    checked_raw_blocks=0
    unique_bytes=0
    for entry in status['runs']:
        p=Path(entry['record']);d=json.loads(p.read_text());records[d['name']]=d
        files.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
        assert d['tasks_drained'] and len(d['rows'])==35
        assert [x['index'] for x in d['rows']]==list(range(161,196))
        assert d['total_clean_groups']==sum(x['clean_groups'] for x in d['rows'])
        assert d['total_clean_groups']==(32 if d['action']=='F' else 30)
        assert len(d['corrections'])==d['total_clean_groups']
        assert d['cancellation']['physical_unchanged'] and d['cancellation']['published_groups_preserved']==2
        if d['action']=='S':assert d['cancellation']['private_after']==0
        f=[{k:x[k] for k in ['index','input','noise_sha256','rng_before','rng_after']} for x in d['rows'][5:]]
        if common_future is None:common_future=f
        assert f==common_future
        if not d['warm']:assert d['new_graphs']==0
        if d['raw']:
            p=Path(d['raw']['path']);assert sha(p)==d['raw']['sha256'] and p.stat().st_size==d['raw']['bytes']
            raw=torch.load(p,map_location='cpu',weights_only=True)
            assert tuple(raw['rgb'].shape)==(140,512,1024,3) and len(raw['latents'])==35
            for j,row in enumerate(d['rows']):
                assert ts(raw['rgb'][j*4:(j+1)*4])==row['rgb_sha256']
                assert ts(raw['latents'][j])==row['latent_sha256']
                checked_raw_blocks+=1
            files.append(d['raw']);unique_bytes+=p.stat().st_size
            del raw
    comparisons=[]
    repeats=0
    for episode in [466,467]:
        for context in ['neutral','mouse_plus12']:
            a=records[f'{episode}_{context}_F'];b=records[f'{episode}_{context}_S']
            assert a['decision']==b['decision'] and a['rows'][:5]==b['rows'][:5]
            assert a['rows'][5]['rgb_sha256']==b['rows'][5]['rgb_sha256']
            assert a['rows'][5]['latent_sha256']==b['rows'][5]['latent_sha256']
            for i in range(168,196):
                assert a['rows'][i-161]['clean_groups']==b['rows'][i-161]['clean_groups']==1
            if context=='neutral':
                repeat=records[f'{episode}_{context}_F_repeat']
                for k in ['rows','decision','corrections','events','final_state_signature','final_state_sha256']:
                    assert a[k]==repeat[k],(episode,k)
                repeats+=1
            ra=torch.load(a['raw']['path'],map_location='cpu',weights_only=True)
            rb=torch.load(b['raw']['path'],map_location='cpu',weights_only=True)
            differences=[]
            for j in range(5,35):
                x=ra['rgb'][4*j:4*(j+1)].float();y=rb['rgb'][4*j:4*(j+1)].float()
                la=ra['latents'][j].float();lb=rb['latents'][j].float()
                differences.append(dict(index=161+j,rgb_MAE_255=float((x-y).abs().mean()),
                    latent_relative_L2=float(torch.linalg.vector_norm(la-lb)/torch.linalg.vector_norm(la).clamp_min(1e-12)),
                    rgb_exact=a['rows'][j]['rgb_sha256']==b['rows'][j]['rgb_sha256']))
            # At165 the raw memory observation precedes the decision. Use the
            # separately observed post-decision ownership for that boundary.
            def boundary_bytes(d):
                result={x['index']:x['live_owned_bytes'] for x in d['memory'] if x['index']>=165}
                result[165]=d['cancellation']['private_after']
                return result
            ma,mb=boundary_bytes(a),boundary_bytes(b)
            comparisons.append(dict(episode=episode,context=context,decision_sha256=a['decision']['sha256'],
                common_predecision_blocks=5,first_postdecision_block_exact=True,
                total_clean_groups=dict(F=32,S=30),target_parent_groups=dict(F=4,S=2),
                continuation_groups=dict(F=30,S=28),later_parent_groups=dict(F=28,S=28),
                postdecision_owned_bytes=dict(F=a['cancellation']['private_after'],S=b['cancellation']['private_after']),
                sampled_private_peak_bytes=dict(F=a['sampled_private_owned_peak_bytes'],S=b['sampled_private_owned_peak_bytes']),
                boundary_private_byte_blocks_saved=sum(ma[i]-mb[i] for i in ma),
                ownership_scope='Boundary samples with165 postdecision observation; byte-blocks, not bytes*milliseconds or allocator VRAM.',
                numerical_differences=differences,quality=None,acceptability=None))
            del ra,rb
    assert checked_raw_blocks==280 and repeats==2 and len(comparisons)==4
    result=dict(status='completed_value_choice29_independent_CPU_audit',
        protocol_sha256=json.loads((B/'source_manifest.json').read_text())['protocol_sha256'],
        checks=dict(total_generated_blocks=385,warmup_blocks=35,main_and_repeat_blocks=350,
                    paired_contexts=4,primary_raw_blocks_verified=280,raw_RGB_frames_verified=1120,
                    predecision_exact_pairs=4,exact_finish_repeats=2,common_future_controls_noise_all11=True,
                    primary_raw_files=8,all_tasks_drained=True,no_new_graphs_after_warmup=True,CUDA_initialized=torch.cuda.is_initialized()),
        comparisons=comparisons,raw_artifact_bytes=unique_bytes,
        question_answer='unknown_pending_this_batch_acceptability; no numeric proxy substituted',
        information_gain=None,oracle_gain=None,new_quality_scores=0,
        scope='Local single-decision mechanism diagnostic, no continuous adaptive policy, deploymentFPS or native60 claim.')
    write(O/'summary.json',result);write(O/'manifest.json',dict(files=files))
    print(json.dumps(dict(status=result['status'],checks=result['checks'],raw_artifact_bytes=unique_bytes,
        owned_bytes=[x['postdecision_owned_bytes'] for x in comparisons],
        peak_bytes=[x['sampled_private_peak_bytes'] for x in comparisons])))


if __name__=='__main__':main()
