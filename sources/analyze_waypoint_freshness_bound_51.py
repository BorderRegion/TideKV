"""Conditional same-deadline attribution on existing49 durations; no GPU work."""
import datetime
import hashlib
import json
from pathlib import Path
import statistics

from analyze_waypoint_deadline_headroom_23 import latest_starts
from analyze_lingbot_continuous_playout_01 import replay
from waypoint_freshness_calendar_49 import target_ns, release_ns, deadline_ns

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_freshness_calendar_49'
O = R / 'reports/Waypoint_Freshness_Bound_51'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def describe(xs):
    return dict(count=len(xs), min=min(xs), mean=statistics.mean(xs),
                median=statistics.median(xs), max=max(xs))


def durations(data):
    rows = data['rows']; n = len(rows)
    generation = [r['host_ns'] - r['wait_end_ns'] for r in rows]
    maintenance = [r['maintenance_end_ns'] - r['host_ns'] for r in rows]
    housekeeping = [r['end_ns'] - r['maintenance_end_ns'] +
                    (rows[j+1]['wait_start_ns'] - r['end_ns'] if j+1<n else 0)
                    for j,r in enumerate(rows)]
    admission = [r['input']['admitted_ns'] - r['wait_end_ns'] for r in rows]
    assert all(g >= a >= 0 and m >= 0 and h >= 0
               for g,a,m,h in zip(generation,admission,maintenance,housekeeping,strict=True))
    return generation, maintenance, housekeeping, admission


def equal_work_split(rows, maintenance):
    """Ideal relocation only: no extra protection cost and no skipped work."""
    result = list(maintenance)
    for j,row in enumerate(rows):
        if row['index'] % 8:
            continue
        assert j+3 < len(rows)
        q, rem = divmod(maintenance[j], 4)
        result[j] = 0
        for k in range(4):
            result[j+k] += q + (k < rem)
    assert sum(result) == sum(maintenance)
    return result


def solve(generation, maintenance, housekeeping):
    n = len(generation)
    ds = [deadline_ns(0,j) for j in range(n)]
    cycle = [g+m+h for g,m,h in zip(generation,maintenance,housekeeping,strict=True)]
    starts = latest_starts(ds,generation,cycle)
    # Independently identify the binding future deadline by exhaustive suffixes.
    binding = []
    for j in range(n):
        elapsed=0; candidates=[]
        for k in range(j,n):
            candidates.append((ds[k]-generation[k]-elapsed,k))
            elapsed += cycle[k]
        value,k = min(candidates)
        assert value == starts[j]
        binding.append(k)
    ready = [s+g for s,g in zip(starts,generation,strict=True)]
    published = [max(t,release_ns(0,j)) for j,t in enumerate(ready)]
    # Same actual49 one-batch CPU stage and both-phase release window.
    assert all(p<=d for p,d in zip(published,ds,strict=True))
    assert all(p<=nxt for p,nxt in zip(published,ready[1:]))
    chunks=[dict(index=136,released_ns=-1,frames=1,input={})]+[
        dict(index=137+j,released_ns=p,frames=4,input={}) for j,p in enumerate(published)]
    phases=[]
    for phase in (0,1/120):
        outputs,drops,peak=replay(chunks,0,'fifo4',phase,26,60)
        window=[x for x in outputs if 9e9<=x['released_ns']<24e9]
        keys=[x['key'] for x in window]
        expected=[(137+j,k) for j in range(134,359) for k in range(4)]
        assert len(window)==900 and keys==expected
        assert not any(x['repeated'] for x in window)
        assert not any(9e9<=x['at_ns']<24e9 for x in drops) and peak<=4
        phases.append(dict(phase=phase,slots=900,repeated=0,dropped=0,peak_FIFO=peak))
    return dict(starts=starts,ready=ready,published=published,binding=binding,
                cycle=cycle,phases=phases)


def main():
    protocol_path=R/'research/Waypoint_Freshness_Bound_51_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    for name,expected in protocol['analysis_sources'].items():
        assert sha(R/'research'/name)==expected,name
    prior=R/'reports/Waypoint_Freshness_Calendar_49'
    assert sha(prior/'summary.json')==protocol['source_summary_sha256']
    assert sha(prior/'manifest.json')==protocol['source_manifest_sha256']
    summary=json.loads((prior/'summary.json').read_text())
    assert summary['status']=='completed_freshness49_analysis'
    manifest=json.loads((prior/'manifest.json').read_text())
    pinned={a['path']:a['sha256'] for a in manifest['files']}
    sources=[protocol_path,prior/'summary.json',prior/'manifest.json']
    data={}
    for ordinal in range(4):
        path=B/f'run{ordinal}.json';assert sha(path)==pinned[str(path)];sources.append(path)
        d=json.loads(path.read_text());assert len(d['rows'])==375 and d['new_live_graphs']==0
        assert d['tasks_drained'] and d['protocol_sha256']==protocol['source_protocol_sha256']
        assert sum(r['maintenance']['parts'] for r in d['rows'])==184
        data[(d['episode'],d['policy'])]=d
    results=[];details=[]
    ids=list(range(134,359))
    assert len(ids)==225 and all(9e9<=deadline_ns(0,j)<24e9 for j in ids)
    for ep in (466,467):
        normal=data[(ep,'ordinary')];rob=data[(ep,'rob')]
        gn,mn,hn,an=durations(normal);gr,mr,hr,ar=durations(rob)
        ms=equal_work_split(normal['rows'],mn)
        configurations={
            'ordinary_own_cost_oracle':(gn,mn,hn,an),
            'zero_overhead_equal_work_split':(gn,ms,hn,an),
            'ROB_maintenance_on_ordinary_generation':(gn,mr,hn,an),
            'ROB_own_cost_oracle':(gr,mr,hr,ar),
            'ordinary_zero_maintenance_ceiling':(gn,[0]*len(gn),hn,an),
        }
        solved={}; admissions={}
        for name,(g,m,h,a) in configurations.items():
            v=solve(g,m,h);solved[name]=v
            admissions[name]=[s+x for s,x in zip(v['starts'],a,strict=True)]
            assert all(v['binding'][j]<374 for j in ids),'Finite-horizon end affected steady bound'
        actual={policy:[r['input']['admitted_ns']-d['origin_ns'] for r in d['rows']]
                for policy,d in [('ordinary',normal),('rob',rob)]}
        scheduled={policy:[r['scheduled_admission_ns']-d['origin_ns'] for r in d['rows']]
                   for policy,d in [('ordinary',normal),('rob',rob)]}
        for policy in ('ordinary','rob'):
            assert scheduled[policy]==[target_ns(0,j,policy) for j in range(375)]
        # Exact additive accounting, in input-admission time at matched slots.
        N=admissions['ordinary_own_cost_oracle'];S=admissions['zero_overhead_equal_work_split']
        H=admissions['ROB_maintenance_on_ordinary_generation'];T=admissions['ROB_own_cost_oracle']
        Z=admissions['ordinary_zero_maintenance_ceiling']
        A=actual['ordinary'];C=actual['rob']
        differences={
            'actual_ROB_minus_actual_ordinary': [C[j]-A[j] for j in ids],
            'frozen_guard_ROB_minus_ordinary': [scheduled['rob'][j]-scheduled['ordinary'][j] for j in ids],
            'ideal_equal_work_relocation': [S[j]-N[j] for j in ids],
            'actual_ROB_maintenance_cost_vs_ideal_split': [H[j]-S[j] for j in ids],
            'generation_housekeeping_and_admission_difference': [T[j]-H[j] for j in ids],
            'own_cost_oracle_ROB_minus_ordinary': [T[j]-N[j] for j in ids],
            'ordinary_oracle_minus_actual_ordinary': [N[j]-A[j] for j in ids],
            'ROB_oracle_minus_actual_ROB': [T[j]-C[j] for j in ids],
            'actual_ROB_minus_ordinary_oracle': [C[j]-N[j] for j in ids],
            'ordinary_zero_maintenance_minus_ordinary_oracle': [Z[j]-N[j] for j in ids],
        }
        for k,j in enumerate(ids):
            pure=differences['ideal_equal_work_relocation'][k]
            cost=differences['actual_ROB_maintenance_cost_vs_ideal_split'][k]
            other=differences['generation_housekeeping_and_admission_difference'][k]
            ordinary_slack=N[j]-A[j];rob_slack=T[j]-C[j]
            assert pure+cost+other==T[j]-N[j]
            assert pure+cost+other+ordinary_slack-rob_slack==C[j]-A[j]
            assert Z[j]>=N[j] and Z[j]>=S[j]
        row=dict(episode=ep,matched_display_blocks=225,matched_display_frames=900,
            differences_ms={k:describe([x/1e6 for x in v]) for k,v in differences.items()},
            maintenance_work_ms=dict(ordinary_total=sum(mn)/1e6,ideal_split_total=sum(ms)/1e6,ROB_total=sum(mr)/1e6),
            configurations={name:dict(max_binding_lookahead_blocks=max(v['binding'][j]-j for j in ids),
                first_start_ms=v['starts'][0]/1e6,phases=v['phases'],mean_first_frame_input_age_ms=
                statistics.mean((deadline_ns(0,j)-admissions[name][j])/1e6 for j in ids)) for name,v in solved.items()})
        # The measured position gain must reproduce49's frame-age result.
        paired=next(p for p in summary['pairs'] if p['episode']==ep)
        for phase in paired['phases']:
            assert abs(row['differences_ms']['actual_ROB_minus_actual_ordinary']['mean']+
                       phase['rob_minus_ordinary_mean_admission_age_ms'])<1e-9
        results.append(row)
        details.append(dict(episode=ep,indices=ids,admissions=admissions,actual=actual,scheduled=scheduled,
                            generation=dict(ordinary=gn,rob=gr),maintenance=dict(ordinary=mn,ideal_split=ms,rob=mr),
                            housekeeping=dict(ordinary=hn,rob=hr),binding={k:v['binding'] for k,v in solved.items()}))
    report=dict(status='completed_freshness_bound51_CPU_audit',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(protocol_path),source_summary_sha256=sha(prior/'summary.json'),results=results,
        new_GPU_runs=0,new_generated_frames=0,new_media_transfer_bytes=0,new_Q=0,
        interpretation='Fixed-duration conditional envelopes and exact additive accounting, not executable schedules, actual counterfactual outputs, or new quality/latency measurements.',scope=protocol['scope'])
    O.mkdir(exist_ok=False)
    (O/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    (O/'details.json').write_text(json.dumps(details,indent=2)+'\n')
    sources += [R/'research'/n for n in protocol['analysis_sources']]
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sources]),indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
