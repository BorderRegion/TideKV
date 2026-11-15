"""Independent CPU compatibility audit and retrospective frozen-score screening."""
import datetime,hashlib,json,statistics
from pathlib import Path
import numpy as np
import torch
from matrix_direct_change_64 import direct_change
from matrix_consumer_value_61 import SAMPLE_POSITIONS

R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_direct_change_64'
OLD=R/'runs/matrix_consumer_value_61';OUT=R/'reports/TideKV_Matrix_Direct_Change_64'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def td(t):
    return dict(shape=list(t.shape),dtype=str(t.dtype),sha256=hashlib.sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def independent_torch_score(raw):
    q,k,v,nk,nv=[raw[n].double().permute(1,0,2) for n in ['query','keys','values','new_parent_k','new_parent_v']]
    updated_k=torch.cat([k[:,:-16],nk],dim=1);updated_v=torch.cat([v[:,:-16],nv],dim=1)
    y=torch.softmax(torch.einsum('hqd,hkd->hqk',q,k)/(128**.5),-1)@v
    yn=torch.softmax(torch.einsum('hqd,hkd->hqk',q,updated_k)/(128**.5),-1)@updated_v
    return float((yn-y).square().mean().sqrt())


def main():
    assert not OUT.exists() and not torch.cuda.is_initialized();torch.set_num_threads(8)
    p=read(B/'protocol.json');assert read(B/'status.json')['status']=='completed_direct_change64_batch'
    for n,h in p['research_source_sha256'].items():assert sha(B/'sources'/n)==h,n
    assert sha(Path(__file__))==p['research_source_sha256'][Path(__file__).name]
    for n,h in p['reference_metadata_sha256'].items():assert sha(OLD/n)==h,n
    for n,h in p['prior_report_sha256'].items():assert sha(R/n)==h,n
    prior=read(R/'reports/TideKV_Matrix_Consumer_Value_61/analysis.json')
    original={(x['scene'],x['anchor'],x['source']):x for x in prior['conditions']}
    results=[];files=0;tensors=0
    for scene in p['scenes']:
        state=read(B/scene/'status.json');assert state['status']=='completed_direct_change64'
        assert len(state['cases'])==8 and len(state['anchors'])==2
        assert all(x['restores']==8 and x['complete_fork_matches61'] for x in state['anchors'])
        for anchor in p['parent_chunks']:
            folder=B/scene/f'parent_{anchor:03}';old_parent=OLD/scene/folder.name
            f=read(folder/'fork_proof.json');old=read(old_parent/'fork_proof.json')
            assert all(f[n]==old[n] for n in f)
            meta=read(folder/'native_parent_KV.json');assert sha(folder/'native_parent_KV.pt')==meta['sha256']
            native=torch.load(folder/'native_parent_KV.pt',map_location='cpu',weights_only=True);files+=1
            for n,t in native.items():assert td(t)==meta['digests'][n];tensors+=1
            for shift in p['successor_source_shifts']:
                source=anchor+1+shift;case=folder/f'source_{source:03}';old_case=old_parent/case.name
                c=read(case/'case.json');assert c['complete'] and c['inputs_equal_before_intervention']
                assert [x['mode'] for x in c['modes']]==p['modes'];raws=[]
                for row in c['modes']:
                    out=case/row['mode'];assert sha(out/'proof.json')==row['proof_sha256']
                    proof=read(out/'proof.json');m=read(out/'samples.json')
                    ref=read(old_case/m['reference_mode']/'proof.json')
                    assert proof['output']==ref['outputs'][0] and proof['after_first_child']==ref['after_first_child'] and proof['forward_rows']==ref['forward_rows'][:3]
                    assert m['native_KV_exact'] and m['query_samples_exact61'] and m['complete_first_child_exact61']
                    assert sha(out/'samples.pt')==m['sha256']==row['samples_sha256']
                    raw=torch.load(out/'samples.pt',map_location='cpu',weights_only=True);files+=1
                    assert set(raw)=={'query','keys','values','new_parent_k','new_parent_v'}
                    for n,t in raw.items():assert td(t)==m['digests'][n];tensors+=1
                    qmode='query_full' if m['reference_mode']=='native_full' else 'query_skip_upper'
                    oldq=read(old_case/qmode/'query.json');qpath=old_case/qmode/'query_samples.pt'
                    assert sha(qpath)==oldq['raw_sha256'];oldraw=torch.load(qpath,map_location='cpu',weights_only=True)
                    assert m['indices']==oldq['history_key_indices']
                    assert all(torch.equal(raw[n],oldraw[n]) for n in ['query','keys'])
                    for n in ['k','v']:assert torch.equal(raw['new_parent_'+n],native['clean_'+n][0,list(SAMPLE_POSITIONS)])
                    raws.append(raw)
                assert all(torch.equal(raws[0][n],raws[1][n]) for n in raws[0])
                raw=raws[0];metrics=direct_change(*[raw[n].float().numpy() for n in ['query','keys','values','new_parent_k','new_parent_v']])
                assert abs(metrics['score']-independent_torch_score(raw))<1e-10
                previous=original[scene,anchor,source]
                results.append(dict(scene=scene,anchor=anchor,source=source,source_shift=shift,
                    direct_change=metrics,features=previous['features'],old_affinity=previous['query_score'],rgb_rmse=previous['rgb_rmse']))
    assert files==36 and tensors==168 and len(results)==16
    groups=[];controls=['input_delta','input_rms','fixed_first','random_expectation']
    for scene in p['scenes']:
        for anchor in p['parent_chunks']:
            rows=[x for x in results if x['scene']==scene and x['anchor']==anchor]
            choose=lambda fn:min(rows,key=lambda x:(fn(x),x['source_shift']))
            selected=dict(direct_change=choose(lambda x:x['direct_change']['score']),
                old_affinity=choose(lambda x:x['old_affinity']),input_delta=choose(lambda x:x['features']['input_delta']),
                input_rms=choose(lambda x:x['features']['input_rms']),fixed_first=choose(lambda x:x['source_shift']),
                oracle=choose(lambda x:x['rgb_rmse']))
            loss={n:r['rgb_rmse'] for n,r in selected.items()};loss['random_expectation']=statistics.mean(x['rgb_rmse'] for x in rows)
            groups.append(dict(scene=scene,anchor=anchor,loss=loss,selected_source={n:r['source'] for n,r in selected.items()},direct_change_beats_best_simple=loss['direct_change']<min(loss[n] for n in controls)))
    means={n:statistics.mean(g['loss'][n] for g in groups) for n in groups[0]['loss']}
    best=min(controls,key=lambda n:means[n]);wins=sum(g['direct_change_beats_best_simple'] for g in groups)
    passed=means['direct_change']<.99*means[best] and wins>=3
    summary=dict(schema='matrix_direct_change64/v1',status='passed_independent_compatibility_and_score_audit',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(B/'protocol.json'),auditor_sha256=sha(Path(__file__)),
        conditions=16,parents=4,prefix_blocks=180,first_child_blocks=32,native_parent_clean_references=4,
        raw_artifacts_checked=files,raw_tensors_checked=tensors,complete_fork_and_first_child_match61=True,
        samples_equal_across_maintenance_arms=True,numpy_torch_score_match=True,
        retrospective_screen_passed=passed,groups=groups,matched_budget_mean_rgb_deviation=means,strongest_simple=best,direct_change_better_groups=wins,
        direct_change_vs_best_simple_percent=(means['direct_change']/means[best]-1)*100,
        decision='Freeze separate-condition confirmation before any positive information or online claim.' if passed else 'Stop this sampled direct-change score on these outcomes; no threshold/grid followup.',
        limitations=['61 outcomes were already inspected: retrospective mechanism screening, not held-out validation.',
            'Sampled ordinary-softmax history only: sink/self excluded; not native full-window quantized Sage or Q bound.',
            'Actual first omitted layer update alone does not cover all ten omitted layers or long-term propagation.',
            'Same offline one-of-four budget; not a future-aware online policy, safe skip rate, repeated omission or FPS result.',
            'CPU float64 score and evidence copies are untimed diagnostics; deployment scorer cost not measured.',
            'Reference RGB deviation lower means closer to native full maintenance, not higher human acceptability.'],
        new_model_download_bytes=0,media_or_tensor_transfer_bytes=0)
    assert not torch.cuda.is_initialized();OUT.mkdir();write(OUT/'summary.json',summary);write(OUT/'analysis.json',dict(summary=summary,conditions=results))
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
