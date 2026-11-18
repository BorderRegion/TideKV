"""Aggregate locally on the 5080; archive small summaries and row digests only."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path
from lingbot_grid97_protocol import MOTIONS, TIMES, SCENES

ARMS=('ordinary','observe','row','tide')
PAIRS=(('ordinary','observe'),('observe','row'),('row','tide'))
ms=1_000_000


def q95(values):
    if not values:return None
    values=sorted(values)
    idx=.95*(len(values)-1)
    return values[math.floor(idx)]*(1-idx%1)+values[math.ceil(idx)]*(idx%1)


def mean(values):return statistics.mean(values) if values else None


def summarize(row):
    origin=row['clock_origin_ns']
    chunks=row['chunks'][18:]
    events=row['events']
    assert [e['input_id'] for e in events]==list(range(6))
    assert [(e['scheduled_ns']-origin)/1e9 for e in events]==list(TIMES[row['timing']])
    assert len(chunks)==30 and len(row['input_responses'])==5
    cancelled=[a for a in row['attempts'] if a['cancelled']]
    assert len(cancelled)==len({a['index'] for a in cancelled})
    clock_gaps=[(c['released_ns']-p)/ms for p,c in zip([origin]+[c['released_ns'] for c in chunks[:-1]],chunks,strict=True)]
    waits,service,latencies,dispatch=[],[],[],[]
    for response in row['input_responses']:
        e=events[response['input_id']]
        latency=response['arrival_to_conditioned_host_frame_ms']
        dispatch.append((e['arrived_ns']-e['scheduled_ns'])/ms)
        if latency is None:continue
        c=row['chunks'][response['first_block']]
        assert c['input']['input_id']==e['input_id']
        latency2=(c['released_ns']-e['arrived_ns'])/ms
        assert abs(latency2-latency)<1e-7
        waits.append((c['input']['admitted_ns']-e['arrived_ns'])/ms)
        service.append((c['released_ns']-c['input']['admitted_ns'])/ms)
        latencies.append(latency)
    misses=sum(e['arrival_budget_exceeded'] for e in row['input_responses'])
    recovery=[(a['recovered_ns']-a['gate_ns'])/ms for a in cancelled]
    replacements=[(row['chunks'][a['index']]['released_ns']-a['gate_ns'])/ms for a in cancelled]
    winner_ids=[c['input']['input_id'] for c in chunks]
    assert winner_ids==sorted(winner_ids)
    peak=row['peak_allocated_bytes']/2**20
    copies=sum(s['new_KV_copy_bytes'] for s in row['snapshots'])/2**20
    return dict(frames_3s=row['frames_3s'],misses=misses,events=5,missing=5-len(latencies),
                cancellations=len(cancelled),peak_allocated_MiB=peak,
                protective_and_retention_KV_copies_MiB=copies if row['arm']!='ordinary' else None,
                gap_max_ms=max(clock_gaps),gap_p95_ms=q95(clock_gaps),
                latency_ms=latencies,accepted_admission_wait_ms=waits,accepted_admission_to_ready_ms=service,
                dispatch_lag_ms=dispatch,recovery_ms=recovery,replacement_ms=replacements,
                physical_final_pose=chunks[-1]['pose_end'],
                graphs=row['new_graphs'],triton=row['new_triton_kernels'])


def catalog(rows, by):
    grouped={}
    for key,r in rows.items():
        rowkey=tuple(key[i] for i in by)
        grouped.setdefault(rowkey,[]).append(r)
    result=[]
    for k,rs in grouped.items():
        rollups={}
        for name in ['latency_ms','accepted_admission_wait_ms','accepted_admission_to_ready_ms',
                     'dispatch_lag_ms','recovery_ms','replacement_ms']:
            v=list(itertools.chain.from_iterable(r[name] for r in rs))
            rollups[name+'_mean']=mean(v)
            rollups[name+'_p95']=q95(v)
        result.append(dict(**dict(zip([('scene','motion','timing','arm','repeat')[i] for i in by],k)),
                     runs=len(rs),events=sum(r['events'] for r in rs),misses=sum(r['misses'] for r in rs),
                     missing=sum(r['missing'] for r in rs),cancel=sum(r['cancellations'] for r in rs),
                     frames_3s_mean=mean([r['frames_3s'] for r in rs]),worst_gap_ms=max(r['gap_max_ms'] for r in rs),
                     mean_run_gap_P95_ms=mean([r['gap_p95_ms'] for r in rs]),
                     peak_MiB_mean=mean([r['peak_allocated_MiB'] for r in rs]),
                     kv_copy_MiB_per_run=mean([r['protective_and_retention_KV_copies_MiB'] for r in rs
                         if r['protective_and_retention_KV_copies_MiB'] is not None]),**rollups))
    return sorted(result,key=lambda r:tuple(str(r[('scene','motion','timing','arm','repeat')[i]]) for i in by))


def shared(a,b):
    ca,cb=a['chunks'],b['chunks']
    assert all(x['sha256']==y['sha256'] for x,y in zip(ca[:18],cb[:18],strict=True))
    assert a['initial_rng']==b['initial_rng'] and a['final_rng']==b['final_rng']
    matched,recover=[],[]
    aa={x['index']:x for x in a['attempts'] if x['cancelled']}
    ab={x['index']:x for x in b['attempts'] if x['cancelled']}
    for x,y in zip(ca[18:],cb[18:],strict=True):
        i=x['index']
        if x['input']['input_id']!=y['input']['input_id']:break
        assert x['pose_end']==y['pose_end']
        assert x['sha256']==y['sha256'],('matched prefix mismatch',a['scene'],a['motion'],a['timing'],a['repeat'],i)
        matched.append(i)
        if i not in aa or i not in ab:continue
        u,v=aa[i],ab[i]
        if (u['input_id'],u['gate_input_id'])!=(v['input_id'],v['gate_input_id']):continue
        recover.append(dict(index=i,refresh=(i-18)%4==0,
            row_recovery_ms=(u['recovered_ns']-u['gate_ns'])/ms,
            tide_recovery_ms=(v['recovered_ns']-v['gate_ns'])/ms,
            row_replacement_ms=(x['released_ns']-u['gate_ns'])/ms,
            tide_replacement_ms=(y['released_ns']-v['gate_ns'])/ms))
    return len(matched),recover


def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        if not rows:return
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyze(root,out,partial):
    raw,summaries,manifest,qualification={},{},{},{}
    for scene in SCENES:
        p=root/f'scene{scene}/qualification.json'
        if p.exists():
            qualification[scene]=json.loads(p.read_text())
            assert qualification[scene]['passed']
        for f in sorted((root/f'scene{scene}').glob('formal_*.json')):
            data=f.read_bytes()
            r=json.loads(data)
            k=(scene,r['motion'],r['timing'],r['arm'],r['repeat'])
            assert k not in raw and r['scene']==scene and r['arm'] in ARMS and r['repeat'] in (1,2,3)
            assert not r['qualification'] and r['new_graphs']==r['new_triton_kernels']==0
            raw[k]=r
            summaries[k]=summarize(r)
            manifest[str(f.relative_to(root))]=hashlib.sha256(data).hexdigest()
    expected=set(itertools.product(SCENES,MOTIONS,TIMES,ARMS,[1,2,3]))
    if not partial:assert set(raw)==expected and len(qualification)==3
    pairs,matched=[],[]
    for scene,m,t,rep in itertools.product(SCENES,MOTIONS,TIMES,(1,2,3)):
        term=(scene,m,t)
        for a,b in PAIRS:
            ka=(*term,a,rep)
            kb=(*term,b,rep)
            if not all(k in raw for k in [ka,kb]):continue
            left,right=summaries[ka],summaries[kb]
            pair=dict(scene=scene,motion=m,timing=t,repeat=rep,baseline=a,variant=b)
            for name in ['misses','frames_3s','cancellations','peak_allocated_MiB','gap_max_ms','gap_p95_ms']:
                pair['delta_'+name]=right[name]-left[name]
            if (a,b)==('row','tide'):
                n,records=shared(raw[ka],raw[kb])
                pair['shared_accepted_prefix_blocks']=n
                for record in records:matched.append(dict(scene=scene,motion=m,timing=t,repeat=rep,**record))
            else:pair['shared_accepted_prefix_blocks']=None
            pairs.append(pair)
    out.mkdir(exist_ok=True,parents=True)
    catalogues={n:catalog(summaries,g) for n,g in {'by_arm':(3,),'by_timing':(2,3),'by_motion':(1,3),'cells':(0,1,2,3)}.items()}
    for n,rows in catalogues.items():csvwrite(out/(n+'.csv'),rows)
    csvwrite(out/'pairs.csv',pairs)
    csvwrite(out/'matched_cancellations.csv',matched)
    detail=[dict(scene=k[0],motion=k[1],timing=k[2],arm=k[3],repeat=k[4],**s) for k,s in summaries.items()]
    (out/'compact_rows.json').write_text(json.dumps(detail,separators=(',',':')))
    result=dict(completed_runs=len(raw),expected_runs=len(expected),qualification=qualification,
                confirmed_prefix_blocks=sum(x['shared_accepted_prefix_blocks'] or 0 for x in pairs),
                shared_cancellations=len(matched),primary_pairs=sum(p['baseline']=='row' for p in pairs),
                complete=(set(raw)==expected),**catalogues)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k in ['completed_runs','primary_pairs','shared_cancellations','confirmed_prefix_blocks','by_arm']}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    analyze(a.root,a.out,a.partial)
