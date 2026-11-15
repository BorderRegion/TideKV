"""Independent CPU recheck and paired cost attribution; no new GPU work."""
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import torch

R=Path('/home/ws/work/kv_video_exp');B=R/'runs/matrix_consumer_query_59_r1'
OUT=R/'reports/TideKV_Matrix_Consumer_Query_59_r1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(values=v,min=min(v),median=statistics.median(v),max=max(v))
def digest(t):return dict(shape=list(t.shape),dtype=str(t.dtype),sha256=hashlib.sha256(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())


def main():
    batch=read(B/'status.json');p=read(B/'protocol.json')
    assert batch['status']=='completed_consumer_query59_batch'
    for n,h in p['research_source_sha256'].items():assert sha(B/'sources'/n)==h
    scenes=[];raw_queries=0
    for scene in p['scenes']:
        folder=B/scene;status=read(folder/'status.json');refs=read(folder/'references.json')
        job=next(j for j in batch['jobs'] if j['scene']==scene)
        assert job['returncode']==0 and job['result_sha256']==sha(folder/'status.json')
        assert status['status']=='completed_consumer_query59' and read(folder/'protocol.json')==p
        old=read(R/'runs/matrix_causal_wavefront_02'/scene/'capture.json')
        assert refs['full']==old['expected'] and refs['partial']!=refs['full']
        assert len(status['qualifications'])==len(status['warmups'])==4
        for row in status['qualifications']:
            proof=read(folder/(row['mode']+'_qualification.json'))
            assert proof['proof']==refs[row['reference']] and row['exact']
            if row['mode'].startswith('query_'):
                raw=Path(row['raw_query_path']);assert sha(raw)==row['raw_query_sha256']
                tensors=torch.load(raw,map_location='cpu',weights_only=True)
                assert torch.equal(tensors['early'],tensors['actual'])
                assert digest(tensors['early'])==row['query_digest'];raw_queries+=2
                if row['mode']=='query_full':
                    q=next(x for x in row['rows'] if x['role']=='query')
                    a=next(x for x in row['rows'] if x['role']=='A' and x['group']==2)
                    assert q['end_ms']<=a['begin_ms']
            assert not row['mode']=='query_skip_upper' or not any(x['role']=='A' and x['group']==2 for x in row['rows'])
        runs={(r['repeat'],r['mode']):r for r in status['runs']}
        assert set(runs)=={(i,m) for i in range(3) for m in p['modes']}
        captures=set()
        for r in runs.values():
            assert r['exact'] and r['wall_ms']>0 and r['gpu_event_ms']>0
            assert r['reference']==('partial' if r['mode']=='query_skip_upper' else 'full')
            h=hashlib.sha256(json.dumps(refs[r['reference']],sort_keys=True).encode()).hexdigest()
            assert r['proof_sha256']==h;captures.add(tuple(r['captures']))
        assert len(captures)==1
        pairs=[]
        for i in range(3):
            base=runs[i,'wavefront_full']['wall_ms'];defer=runs[i,'deferred_full']['wall_ms']
            full=runs[i,'query_full']['wall_ms'];skip=runs[i,'query_skip_upper']['wall_ms']
            denominator=full-skip
            pairs.append(dict(repeat=i,wavefront_full_ms=base,deferred_full_ms=defer,query_full_ms=full,
                query_skip_upper_ms=skip,deferral_penalty_ms=defer-base,query_extraction_extra_ms=full-defer,
                full_query_penalty_ms=full-base,optimistic_skip_saving_ms=base-skip,
                full_query_wall_change_percent=100*(full/base-1),
                optimistic_skip_wall_change_percent=100*(skip/base-1),
                conditional_break_even_skip_fraction=(full-base)/denominator if denominator>0 else None))
        numeric=[k for k in pairs[0] if k!='repeat' and all(r[k] is not None for r in pairs)]
        scenes.append(dict(scene=scene,pairs=pairs,statistics={k:stats([r[k] for r in pairs]) for k in numeric},
            cell_wall_ms={m:stats([runs[i,m]['wall_ms'] for i in range(3)]) for m in p['modes']},
            allocated_peaks={m:max(runs[i,m]['peak_allocated'] for i in range(3)) for m in p['modes']},
            exact_full_modes=True,early_query_matches_original=True,
            skip_matches_partial_reference=True,raw_query_tensors_checked=4))
    assert raw_queries==8 and not torch.cuda.is_initialized()
    result=dict(schema='matrix_consumer_query_result/v1',status='passed_independent_query_and_cost_audit',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(B/'protocol.json'),
        auditor_sha256=sha(Path(__file__)),scenes=scenes,raw_query_tensors_checked=raw_queries,
        timed_pair_executions=24,total_pair_executions_including_reference_qualification_warmup=42,
        prefix_initialization_blocks=64,new_model_download_bytes=0,media_or_tensor_transfer_bytes=0,
        limits=['Two fixed actual parent/child pairs and three technical timing repeats per mode.',
            'All work in the pair is charged; initial CPU snapshot restore, subsequent hashing, RGB codec and live arrival are outside this diagnostic.',
            'Query prefix is recomputed against owned scratch; full child still runs original arithmetic. A fused reuse implementation could have a different cost.',
            'Skip-upper is a fixed optimistic omission control with changed downstream flow; it is not a quality-qualified decision or measured acceptance probability.',
            'Break-even fraction assumes unchanged measured pair costs, a zero-extra-cost selector and a linear mixture of these two branches; not a policy performance prediction.',
            'Shared resident graph pools affect allocator peaks; no isolated-deployment minimum or general ROB bound.'])
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'summary.json').exists()
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],scenes=[dict(scene=s['scene'],median={k:s['statistics'][k]['median'] for k in ['full_query_penalty_ms','optimistic_skip_saving_ms','conditional_break_even_skip_fraction']}) for s in scenes])))


if __name__=='__main__':main()
