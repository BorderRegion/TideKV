"""Independent CPU audit and frozen information-value screening, not human Q."""
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_consumer_value_61'
OUT=R/'reports/TideKV_Matrix_Consumer_Value_61'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def tensor_digest(t):
    t=t.contiguous()
    return dict(shape=list(t.shape),dtype=str(t.dtype),sha256=hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def main():
    assert not OUT.exists() and not torch.cuda.is_initialized()
    torch.set_num_threads(8)
    p=read(B/'protocol.json');batch=read(B/'status.json')
    assert batch['status']=='completed_consumer_value61_batch'
    assert sha(Path(__file__))==p['research_source_sha256'][Path(__file__).name]
    for n,h in p['research_source_sha256'].items():assert sha(B/'sources'/n)==h,n
    results=[];costs=[];files=0
    for scene in p['scenes']:
        state=read(B/scene/'status.json');assert state['status']=='completed_consumer_value61'
        assert len(state['cases'])==8 and len(state['anchors'])==2
        assert all(x['restores']==16 for x in state['anchors'])
        for anchor in p['parent_chunks']:
            for shift in p['successor_source_shifts']:
                source=anchor+1+shift;case=B/scene/f'parent_{anchor:03}'/f'source_{source:03}'
                meta=read(case/'case.json');assert meta['complete'] and meta['query_inputs_equal_across_interventions']
                assert [x['mode'] for x in meta['modes']]==p['modes']
                proof={m:read(case/m/'proof.json') for m in p['modes']}
                for row in meta['modes']:assert sha(case/row['mode']/'proof.json')==row['proof_sha256']
                assert proof['query_full']==proof['native_full']
                assert proof['query_skip_upper']==proof['native_partial']
                arrays={};latents={}
                for mode in ('native_full','native_partial'):
                    artifact=read(case/mode/'artifacts.json')
                    for key in ('RGB','latents'):
                        assert sha(Path(artifact[key]['path']))==artifact[key]['sha256']
                        files+=1
                    rgb=np.load(artifact['RGB']['path'],mmap_mode='r')
                    latent=torch.load(artifact['latents']['path'],map_location='cpu',weights_only=True)
                    assert rgb.shape==(96,480,864,3) and rgb.dtype==np.uint8
                    assert tuple(latent.shape)==(24,1,1,48,30,54)
                    for i,row in enumerate(proof[mode]['outputs']):
                        assert row['chunk']==anchor+1+i and row['source_chunk']==source+i
                        assert tensor_digest(latent[i])==row['latent']
                        # A bounded copy avoids exporting a writable view of the mmap.
                        assert tensor_digest(torch.from_numpy(np.array(rgb[4*i:4*(i+1)])))==row['rgb']
                    arrays[mode]=rgb;latents[mode]=latent.float().numpy()
                per=[];total_squared=0;total_count=0
                for i in range(24):
                    diff=arrays['native_partial'][4*i:4*(i+1)].astype(np.float32)-arrays['native_full'][4*i:4*(i+1)].astype(np.float32)
                    squared=float(np.square(diff).sum(dtype=np.float64));total_squared+=squared;total_count+=diff.size
                    ldiff=latents['native_partial'][i]-latents['native_full'][i]
                    lden=float(np.square(latents['native_full'][i]).sum(dtype=np.float64))
                    per.append(dict(offset=i,rgb_rmse=math.sqrt(squared/diff.size)/255,
                        latent_relative_rmse=math.sqrt(float(np.square(ldiff).sum(dtype=np.float64))/(lden+1e-12))))
                qraw=[]
                for mode in ('query_full','query_skip_upper'):
                    rec=read(case/mode/'query.json');assert rec['query_exact'] and rec['full_continuation_exact']
                    assert sha(case/mode/'query_samples.pt')==rec['raw_sha256'];files+=1
                    raw=torch.load(case/mode/'query_samples.pt',map_location='cpu',weights_only=True)
                    q=raw['query'].double().numpy();k=raw['keys'].double().numpy()
                    assert q.shape==(16,24,128) and k.shape==(304,24,128)
                    logits=np.einsum('qhd,khd->hqk',q,k)/math.sqrt(128)
                    exp=np.exp(logits-logits.max(axis=-1,keepdims=True))
                    value=float((exp[:,:,-16:].sum(axis=-1)/exp.sum(axis=-1)).mean())
                    assert abs(value-rec['score'])<=2e-6 and raw['score']==rec['score']
                    assert 0<=rec['score']<=1
                    qraw.append(raw);costs.append(dict(scene=scene,anchor=anchor,source=source,mode=mode,gpu_ms=rec['gpu_ms'],wall_ms=rec['wall_ms']))
                assert torch.equal(qraw[0]['query'],qraw[1]['query']) and torch.equal(qraw[0]['keys'],qraw[1]['keys'])
                assert qraw[0]['score']==qraw[1]['score']==meta['query_score']
                results.append(dict(scene=scene,anchor=anchor,source=source,source_shift=shift,
                    query_score=meta['query_score'],features=meta['features'],
                    rgb_rmse=math.sqrt(total_squared/total_count)/255,per_block=per,
                    raw_proof_sha256={mode:sha(case/mode/'proof.json') for mode in p['modes']}))
    groups=[]
    for scene in p['scenes']:
        for anchor in p['parent_chunks']:
            rows=[x for x in results if x['scene']==scene and x['anchor']==anchor]
            assert len(rows)==4
            choose=lambda fn:min(rows,key=lambda x:(fn(x),x['source_shift']))
            selected=dict(query=choose(lambda x:x['query_score']),
                input_delta=choose(lambda x:x['features']['input_delta']),
                input_rms=choose(lambda x:x['features']['input_rms']),
                fixed_first=choose(lambda x:x['source_shift']),
                oracle=choose(lambda x:x['rgb_rmse']))
            loss={name:row['rgb_rmse'] for name,row in selected.items()}
            loss['random_expectation']=statistics.mean(x['rgb_rmse'] for x in rows)
            baseline=min(loss[n] for n in ('input_delta','input_rms','fixed_first','random_expectation'))
            groups.append(dict(scene=scene,anchor=anchor,loss=loss,
                selected_source={name:row['source'] for name,row in selected.items()},
                query_beats_best_simple=loss['query']<baseline,
                skip_loss_min=min(x['rgb_rmse'] for x in rows),skip_loss_max=max(x['rgb_rmse'] for x in rows)))
    means={name:statistics.mean(g['loss'][name] for g in groups) for name in groups[0]['loss']}
    best=min(('input_delta','input_rms','fixed_first','random_expectation'),key=lambda n:means[n])
    wins=sum(g['query_beats_best_simple'] for g in groups)
    passed=means['query']<.99*means[best] and wins>=3
    summary=dict(schema='matrix_consumer_value61/v1',status='passed_independent_counterfactual_audit',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(B/'protocol.json'),auditor_sha256=sha(Path(__file__)),
        scenes=p['scenes'],parents=4,conditions=16,full_rollouts=64,generated_counterfactual_blocks=1536,
        prefix_blocks=180,hashchecked_raw_artifacts=files,
        query_full_and_partial_references_exact=True,query_samples_equal_before_intervention=True,
        numeric_screen_passed=passed,groups=groups,matched_budget_mean_rgb_deviation=means,
        strongest_simple_screen=best,query_better_groups=wins,
        decision='Proceed to minimum quality/online-value qualification.' if passed else 'Stop this fixed query-affinity selector; no threshold/grid followup on these outcomes.',
        scorer_diagnostic_cost=dict(gpu_ms_median=statistics.median(x['gpu_ms'] for x in costs),
            wall_ms_median=statistics.median(x['wall_ms'] for x in costs),
            scope='Unoptimized witness gather and synchronized scalar, not a deployment timing or end-to-end benefit.'),
        limitations=[
            'Recorded-condition replacement after a common prefix is a controlled counterfactual, not a natural interactive trajectory.',
            'One omitted parent upper maintenance per independently restored branch; not repeated adaptive omission.',
            'Four conditions per fixed parent are ranked offline under one-of-four skip budget. This tests discrimination, not an online rule with access to future conditions.',
            'RGB/latent distance from a full-maintenance reference is not human Q or acceptability.',
            'Four fixed parent groups; no population significance or general query-information bound.',
            'Scorer excludes sink and new-child keys and samples history; it is not actual full-window Sage attention mass.',
        ],new_model_download_bytes=0,media_or_tensor_transfer_bytes=0)
    assert files==96 and not torch.cuda.is_initialized()
    OUT.mkdir();write(OUT/'analysis.json',dict(summary=summary,conditions=results,scorer_costs=costs))
    write(OUT/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
