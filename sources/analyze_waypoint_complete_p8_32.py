"""Independent CPU audit of complete-P8 outputs, publication and repeats."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def tensor_sha(tensor):
    array=tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


def visible(rows):
    return [{k:v for k,v in row.items() if k!='clean_groups'} for row in rows]


def expected_groups(arm,index):
    if arm in ['native_P8','private_progressive_P8']:return 4*int(index%8==0)
    if arm=='progressive_P8':return int(index>=168 and index%8<4)
    raise ValueError(arm)


def main(root,report):
    assert not torch.cuda.is_initialized() and not report.exists()
    state=json.loads((root/'status.json').read_text())
    assert state['status']=='completed_completeP8_32' and state['sampler_pid'] is None
    assert not Path('/proc',str(state['pid'])).exists()
    assert state['total_generated_blocks']==1809 and len(state['runs'])==11
    protocol_path=root/'sources/Waypoint_Complete_P8_32_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    source_manifest=json.loads((root/'source_manifest.json').read_text())
    assert source_manifest['protocol_sha256']==sha(protocol_path)
    manifest=[dict(path=str(root/'status.json'),sha256=sha(root/'status.json')),
              dict(path=str(protocol_path),sha256=sha(protocol_path))]
    for name,expected in protocol['sources'].items():
        path=root/'sources'/name
        assert sha(path)==expected
        manifest.append(dict(path=str(path),sha256=expected))
    records={}
    totals=dict(raw_blocks_verified=0,raw_RGB_frames_verified=0,raw_bytes=0)
    arms=[]
    for entry in state['runs']:
        path=Path(entry['record']);record=json.loads(path.read_text())
        manifest.append(dict(path=str(path),sha256=sha(path)))
        end=179 if record['warm'] else 379
        assert [x['index'] for x in record['rows']]==list(range(161,end+1))
        assert [x['index'] for x in record['memory']]==list(range(161,end+1))
        assert record['tasks_drained']
        assert all(x['clean_groups']==expected_groups(record['arm'],x['index']) for x in record['rows'])
        assert sum(x['clean_groups'] for x in record['rows'])==record['total_clean_groups']
        if record['warm']:continue
        assert record['new_graphs']==0 and record['total_clean_groups']==108
        records[record['name']]=record
        parents=list(range(168,377,8))
        if record['arm']=='native_P8':
            assert not record['events'] and record['sampled_private_owned_peak_bytes']==0
            assert all(x['parent'] is None and x['owned_bytes']==0 for x in record['memory'])
        else:
            assert [x['event'] for x in record['events']]==['retire_group']*108
            assert [(x['parent'],x['part'],x['at']) for x in record['events']]==[(p,k,p+k) for p in parents for k in range(4)]
            for x in record['memory']:
                pending=x['index']>=168 and x['index']%8 in [0,1,2]
                assert (x['parent'] is not None)==pending
                if pending:assert x['parent']==x['index']-x['index']%8
                else:assert x['owned_bytes']==0
        if record['repeat']:continue
        if record['arm']=='private_progressive_P8':
            assert record['raw'] is None
        else:
            raw=record['raw'];path=Path(raw['path'])
            assert path.stat().st_size==raw['bytes'] and sha(path)==raw['sha256']
            manifest.append(raw)
            tensors=torch.load(path,map_location='cpu',weights_only=False)
            assert tuple(tensors['rgb'].shape)==(876,512,1024,3) and tensors['rgb'].dtype==torch.uint8
            assert tensors['latents'].shape[0]==219 and torch.isfinite(tensors['latents']).all().item()
            for index,row in enumerate(record['rows']):
                assert tensor_sha(tensors['rgb'][4*index:4*(index+1)])==row['rgb_sha256']
                assert tensor_sha(tensors['latents'][index])==row['latent_sha256']
            totals['raw_blocks_verified']+=219
            totals['raw_RGB_frames_verified']+=876
            totals['raw_bytes']+=raw['bytes']
            del tensors
        arms.append({k:record[k] for k in ['name','episode','arm','normal_start_sha256','total_clean_groups',
            'sampled_private_owned_peak_bytes','sampled_scratch_peak_bytes','max_correction_payload_bytes','raw','old31_bridge']})
    bridges=[]
    for episode in [466,467]:
        primary=[records[f'{episode}_{arm}'] for arm in ['native_P8','private_progressive_P8','progressive_P8']]
        assert len({r['normal_start_sha256'] for r in primary})==1
        inputs=lambda r:[{k:x[k] for k in ['index','input','noise_sha256','rng_before','rng_after']} for x in r['rows']]
        assert all(inputs(r)==inputs(primary[0]) and visible(r['rows'][:8])==visible(primary[0]['rows'][:8]) for r in primary)
        a,b=primary[1:]
        assert visible(a['rows'])==visible(b['rows'])
        assert a['events']==b['events'] and a['final_state_signature']==b['final_state_signature']
        oldpath=root.parent/f'waypoint_fixed_budget_31_r4/{episode}_full_P8.json'
        assert sha(oldpath)==protocol['metadata_sha256'][str(oldpath)]
        old=json.loads(oldpath.read_text());new=primary[0]
        differences={k:sum(x[k]!=y[k] for x,y in zip(old['rows'],new['rows'])) for k in new['rows'][0]}
        assert differences==new['old31_bridge']['mismatched_rows']
        assert all(differences[k]==0 for k in ['index','input','noise_sha256','rng_before','rng_after','clean_groups'])
        exact=all(value==0 for value in differences.values())
        assert exact==new['old31_bridge']['original31_output_exact']
        bridges.append(dict(episode=episode,original31_output_exact=exact,mismatched_rows=differences,
            old31_acceptability_reusable=exact))
        manifest.append(dict(path=str(oldpath),sha256=sha(oldpath)))
    for arm in ['native_P8','progressive_P8']:
        for key in ['rows','events','final_state_signature']:
            assert records[f'466_{arm}'][key]==records[f'466_{arm}_repeat'][key]
    assert totals['raw_blocks_verified']==876 and totals['raw_RGB_frames_verified']==3504
    assert not torch.cuda.is_initialized()
    result=dict(status='completed_completeP8_32_independent_CPU_analysis',checks=totals,
        protocol_sha256=sha(protocol_path),generated_blocks=1809,primary_trajectories=6,raw_trajectories=4,
        matched_normal_starts=2,common_input_noise=True,common_first8_blocks_exact=True,
        exact_same_publication_blocks=438,exact_same_process_repeat_blocks=438,
        all_tasks_drained=True,no_new_graphs_after_warmup=True,CUDA_initialized=False,
        old31_bridges=bridges,arms=arms,new_candidate_quality_received=False,
        interpretation='Complete coverage and108groups per trajectory are shared. Same-publication reference isolates execution semantics; no FPS inferred from instrumented run. Native old31 labels transfer only for exact outputs; new progressiveP8 needs its own quality.')
    report.mkdir(parents=True)
    (report/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (report/'manifest.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],checks=totals,old31_bridges=bridges,CUDA_initialized=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/home/ws/work/kv_video_exp/runs/waypoint_complete_p8_32'))
    parser.add_argument('--report',type=Path,default=Path('/home/ws/work/kv_video_exp/reports/Waypoint_Complete_P8_32'))
    args=parser.parse_args();main(args.root,args.report)
