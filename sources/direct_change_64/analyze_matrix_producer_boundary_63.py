"""Independent raw native-KV/query audit and matched pair cost recomputation."""
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import torch

R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_producer_boundary_63'
OUT=R/'reports/TideKV_Matrix_Producer_Boundary_63'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def td(t):
    t=t.contiguous();return dict(shape=list(t.shape),dtype=str(t.dtype),sha256=hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
def stats(xs):return dict(values=xs,min=min(xs),median=statistics.median(xs),max=max(xs))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def main():
    assert not OUT.exists() and not torch.cuda.is_initialized()
    torch.set_num_threads(8)
    p=read(B/'protocol.json');batch=read(B/'status.json')
    assert batch['status']=='completed_producer_boundary63_batch'
    assert sha(Path(__file__))==p['research_source_sha256'][Path(__file__).name]
    for n,h in p['research_source_sha256'].items():assert sha(B/'sources'/n)==h,n
    scenes=[];tensors=0;files=0
    for scene in p['scenes']:
        root=B/scene;state=read(root/'status.json');assert state['status']=='completed_producer_boundary63'
        assert len(state['runs'])==15 and len(state['warmups'])==5 and all(x['exact'] for x in state['warmups'])
        ref_meta=read(root/'native_parent_KV.json');assert sha(Path(ref_meta['path']))==ref_meta['sha256']
        ref=torch.load(ref_meta['path'],map_location='cpu',weights_only=True)
        assert set(ref)=={'clean_k','clean_v','old_k','old_v'}
        for name,t in ref.items():
            assert tuple(t.shape)==(1,405,24,128) and td(t)==ref_meta['digests'][name]
            tensors+=1
        files+=1
        references=read(root/'references.json');assert references['exact59_reuse']
        qualified={}
        for mode in p['modes']:
            row=read(root/(mode+'_qualification.json'));assert row['exact']
            assert read(root/(mode+'_raw_proof.json'))==references[row['reference']]
            if mode!='wavefront_full':
                assert row['child_query_exact'] and sha(Path(row['raw_path']))==row['raw_sha256']
                raw=torch.load(row['raw_path'],map_location='cpu',weights_only=True);files+=1
                for name,t in raw.items():assert td(t)==row['raw_digests'][name];tensors+=1
                assert torch.equal(raw['early_query'],raw['actual_query'])
                if mode.startswith('producer_'):
                    assert row['producer_KV_exact'] and row['producer_KV_owned']
                    assert torch.equal(raw['producer_k'],ref['clean_k']) and torch.equal(raw['producer_v'],ref['clean_v'])
                    assert row['producer_KV_bytes']==4976640
            qualified[mode]=row
        assert len(state['event_witnesses'])==2
        witnesses=[]
        for row in state['event_witnesses']:
            assert row['exact']
            events={(v['role'],v['group']):v for v in row['events']}
            assert len(events)==len(row['events'])
            edges=[(('A',0),('B',0)),(('A',0),('A',1)),(('A',1),('B',1)),
                   (('B',0),('B',1)),(('A',1),('producer',20)),(('B',1),('query',20)),
                   (('producer',20),('B',2)),(('query',20),('B',2))]
            if row['mode']=='producer_query_full':
                edges += [(('producer',20),('A',2)),(('query',20),('A',2)),(('A',2),('B',2))]
            for first,second in edges:
                assert events[first]['end_ms']<=events[second]['begin_ms']+.001,(scene,row['mode'],first,second)
            parent=events['producer',20];query=events['query',20]
            witnesses.append(dict(mode=row['mode'],all_required_edges_observed=True,
                producer_span_ms=parent['end_ms']-parent['begin_ms'],
                child_query_span_ms=query['end_ms']-query['begin_ms'],
                producer_ready_before_query_by_ms=query['end_ms']-parent['end_ms'],
                scope='Separate warm event witness, includes stream contention; not SM occupancy or isolated kernel timing.'))
        pairs=[]
        for repeat in range(p['measured_repeats']):
            rows={r['mode']:r for r in state['runs'] if r['repeat']==repeat}
            assert set(rows)==set(p['modes']) and all(r['exact'] for r in rows.values())
            assert len({tuple(r['captures']) for r in rows.values()})==1
            values={mode:row['wall_ms'] for mode,row in rows.items()}
            full=values['producer_query_full'];skip=values['producer_query_skip_upper'];base=values['wavefront_full']
            row=dict(repeat=repeat,wall_ms=values,
                producer_full_increment_ms=full-values['query_full'],
                producer_skip_increment_ms=skip-values['query_skip_upper'],
                full_penalty_vs_wavefront_ms=full-base,
                fixed_skip_saving_vs_wavefront_ms=base-skip,
                query_only_full_penalty_ms=values['query_full']-base,
                conditional_zero_score_cost_break_even_fraction=(full-base)/(full-skip) if full>skip else None)
            assert row['conditional_zero_score_cost_break_even_fraction'] is not None
            pairs.append(row)
        keys=[k for k in pairs[0] if k not in ('repeat','wall_ms')]
        changes={}
        for name in ('k','v'):
            old=ref['old_'+name].float();new=ref['clean_'+name].float()
            changes[name]=dict(exactly_equal=torch.equal(old,new),
                relative_rms=float((new-old).square().mean().sqrt()/(new.square().mean().sqrt()+1e-12)))
        scenes.append(dict(scene=scene,pairs=pairs,statistics={k:stats([r[k] for r in pairs]) for k in keys},
            cell_wall_ms={mode:stats([r['wall_ms'][mode] for r in pairs]) for mode in p['modes']},
            parent_clean_vs_old=changes,native_clean_KV_exact=True,all_continuations_exact=True,
            child_query_exact=True,warm_dependency_witnesses=witnesses,
            producer_KV_bytes=qualified['producer_query_full']['producer_KV_bytes'],
            producer_retained_entry_storage_bytes=qualified['producer_query_full']['producer_retained_entry_storage_bytes'],
            memory_scope=qualified['producer_query_full']['memory_scope']))
    assert tensors==32 and files==10
    positive=all(r['fixed_skip_saving_vs_wavefront_ms']>0 for s in scenes for r in s['pairs'])
    summary=dict(schema='matrix_producer_boundary63_result/v1',status='passed_independent_native_KV_and_cost_audit',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(B/'protocol.json'),auditor_sha256=sha(Path(__file__)),
        scenes=scenes,raw_tensors_checked=tensors,raw_artifacts_checked=files,timed_pairs=30,
        total_pairs_including_reference_qualification_warmup_and_events=58,prefix_initialization_blocks=64,
        producer_clean_KV_exact=True,all_continuations_exact=True,child_query_exact=True,
        fixed_omission_opportunity_positive_all_pairs=positive,
        decision='Producer boundary exactness/cost qualification passed; next freeze a direct-change information test, not a deployment claim.' if positive else 'Stop this producer cut at this working point because the fixed omission opportunity is exhausted.',
        limits=['Two fixed parent/child pairs with three technical timing repeats; not new scenes or a population speedup.',
            'Pair includes parent clean, child first denoise, both probes and waits/drain; snapshot restore, later denoise, codec, score and live arrivals excluded.',
            'Parent prologue runs on A stream while B prefix can execute; exposed pair difference is not isolated kernel cost or proof of free work.',
            'Fixed omission is not quality-qualified. Break-even assumes measured fixed branch costs and no additional scorer cost.',
            'Retained entry storage excludes graph intermediates, allocator and other resident graph pools; not total added GPU memory.',
            'Actual layer20cleanK/V is only the first omitted layer. No predictor, Sage attention difference or humanQ has been evaluated.'],
        model_download_bytes=0,media_or_tensor_transfer_bytes=0)
    assert not torch.cuda.is_initialized()
    OUT.mkdir();write(OUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
