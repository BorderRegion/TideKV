"""Audit the finite published-history screen; never infer FPS from its wall time."""
import argparse
import hashlib
import json
import statistics as st
from pathlib import Path


def analyze(s):
    assert s['status']=='completed_paper_window'
    p=s['protocol'];assert p['window_frames']==18 and p['sink_frames']==6
    assert p['latent_frames_per_chunk']==4
    assert [r['arm'] for r in s['runs']]==p['arms']==['native_merged','tf_merged','prefix1_merged']
    assert s['cache_layout']['k_shape']==s['cache_layout']['v_shape']==[1,37440,12,128]
    for mode in ['native','serial']:
        q=s['qualification'][mode]
        assert q['RGB']['equal'] and q['latent']['equal'] and q['full_cache_digest_equal'] and q['rng_equal']
    q=s['qualification']['batched']
    assert q['RGB']['finite'] and q['latent']['finite'] and q['rng_equal']
    assert all(d['forbidden_bench_calls']==0 for d in s['attention_dispatch'])
    assert {31200,37440}.issubset(s['hardware_profiles']['full_query_key_lengths'])
    assert len({r['rng_after'] for r in s['runs']})==1
    result=dict(schema='external95_published_history_analysis/v1',arms={},
        qualification=s['qualification'],cache_layout=s['cache_layout'],actual_sampler=s['actual_sampler'],
        application_FPS=False,human_quality_accepted=False,recovery_qualified=False,
        scope='One 24-latent-history local configuration and fixed current-yaw trajectory; independent TF adaptation, not author runtime or causal isolation of arithmetic/layout effects.')
    for r in s['runs']:
        assert len(r['chunks'])==16 and sum(c['frames'] for c in r['chunks'])==253
        assert [c['index'] for c in r['chunks']]==list(range(16))
        assert [c['yaw'] for c in r['chunks']]==p['yaw_by_chunk']
        assert r['merged_pairs']==15 and r['final_drains']==1
        assert r['initial_noise_sha256']==p['initial_noise_sha256'] and r['image_sha256']==p['image_sha256']
        assert len(r['final_metadata'])==30 and all(x[0]==15 and x[1] is None for x in r['final_metadata'])
        out=dict(chunks=16,frames=253,merged_pairs=15,final_drains=1)
        if r['arm']!='native_merged':
            assert all(c['verifier_history_frames']==min(4*(c['index']+1),24) for c in r['chunks'])
            for c in r['chunks']:
                a=c['policy']['active_tokens'];e=c['policy']['executed_tokens']
                assert len(a)==len(e)==4 and a[0]==e[0]==6240
                assert all(x>=y for x,y in zip(a,a[1:]))
                assert all(x<=y<=6240 for x,y in zip(a,e))
                assert abs(sum(a)/6240-c['policy']['mean_steps'])<1e-12
                assert abs(sum(e)/6240-c['policy']['mean_executed_steps'])<1e-12
            if r['arm']=='prefix1_merged':
                assert all(c['policy']['active_tokens']==[6240,0,0,0] for c in r['chunks'])
            for label,chunks in [('full',r['chunks']),('steady',r['chunks'][8:])]:
                counts=[c['policy']['active_tokens'] for c in chunks]
                histogram=[sum(a[k]-(a[k+1] if k<3 else 0) for a in counts) for k in range(4)]
                out[label]=dict(mean_steps=st.mean(c['policy']['mean_steps'] for c in chunks),
                    mean_executed_steps=st.mean(c['policy']['mean_executed_steps'] for c in chunks),
                    commit_step_histogram=histogram,early_fraction=sum(histogram[:3])/sum(histogram))
                scores=[]
                for k in range(3):
                    items=[z for c in chunks for z in c['policy']['score_summary'] if z['step']==k]
                    if items:
                        scores.append(dict(step=k,observed_chunks=len(items),
                            minimum_over_chunk_minima=min(z['minimum'] for z in items),
                            median_of_chunk_medians=st.median(z['median'] for z in items),
                            threshold=items[0]['threshold']))
                out[label]['scores']=scores
        result['arms'][r['arm']]=out
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    raw=a.input.read_bytes();s=json.loads(raw);r=analyze(s)
    r['raw_status_sha256']=hashlib.sha256(raw).hexdigest();r['protocol_sha256']=s['protocol_sha256']
    a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(r['arms']))
