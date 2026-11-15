"""Conditional trace bounds only: no new generated frames or human Q."""
import datetime
import hashlib
import json
from pathlib import Path
import statistics

from analyze_lingbot_continuous_playout_01 import replay

R=Path('/home/ws/work/kv_video_exp')
B=R/'runs/waypoint_extended_history_38'
O=R/'reports/Waypoint_History_Headroom_38'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def stats(x):
    return dict(count=len(x),min=min(x),mean=statistics.mean(x),max=max(x))


def latest_starts(deadlines,generation,cycles):
    assert len(deadlines)==len(generation)==len(cycles)>0
    assert all(c>=g>0 for c,g in zip(cycles,generation))
    starts=[0]*len(deadlines)
    for j in range(len(starts)-1,-1,-1):
        starts[j]=deadlines[j]-generation[j]
        if j+1<len(starts):starts[j]=min(starts[j],starts[j+1]-cycles[j])
    assert all(s+g<=d for s,g,d in zip(starts,generation,deadlines))
    assert all(s+c<=n for s,c,n in zip(starts,cycles,starts[1:]))
    return starts


def main():
    # Exact integer fixtures: once every four batches,70ms work in a67ms period.
    ds=[100+67*j for j in range(12)];gs=[54]*12
    cs=[70 if j%4==3 else 54 for j in range(12)]
    a=latest_starts(ds,gs,cs);b=latest_starts(ds,gs,gs)
    assert [y-x for x,y in zip(a,b)]==[3 if j in (3,7) else 0 for j in range(12)]
    assert latest_starts(ds,gs,gs)==[d-g for d,g in zip(ds,gs)]
    try:latest_starts([10],[11],[9])
    except AssertionError:pass
    else:raise AssertionError('Uncharged generation accepted')
    report=R/'reports/Waypoint_Extended_History_38'
    summary=json.loads((report/'summary.json').read_text())
    assert summary['status']=='completed_history38_analysis'
    manifest=json.loads((report/'manifest.json').read_text())
    pinned={x['path']:x for x in manifest['files']}
    rows_out=[];files=[report/'summary.json',report/'manifest.json',Path(__file__)]
    for ordinal in (0,1):
        p=B/f'run{ordinal}.json';assert sha(p)==pinned[str(p)]['sha256'];files.append(p)
        d=json.loads(p.read_text());rows=d['rows'];origin=d['origin_ns']
        first=origin+9*10**9;last=origin+24*10**9
        gen=[r['host_ns']-r['wait_end_ns'] for r in rows]
        overhead=[r['end_ns']-r['maintenance_end_ns']+(rows[j+1]['wait_start_ns']-r['end_ns'] if j+1<len(rows) else 0) for j,r in enumerate(rows)]
        cycles=[r['maintenance_end_ns']-r['wait_end_ns']+o for r,o in zip(rows,overhead)]
        free_cycles=[g+o for g,o in zip(gen,overhead)]
        # No maintenance, no wake-up jitter. Preserve measured generation duration.
        ready=[];end=origin
        for j,r in enumerate(rows):
            start=max(r['scheduled_admission_ns'],end)
            ready.append(start+gen[j]);end=start+free_cycles[j]
        seed=dict(index=136,released_ns=origin-1,frames=1,input={})
        baseline=[seed]+[dict(index=r['index'],released_ns=r['host_ns'],frames=4,input={}) for r in rows]
        optimistic=[seed]+[dict(index=r['index'],released_ns=h,frames=4,input={}) for r,h in zip(rows,ready)]
        for phase in (0,1/120):
            horizon=(rows[-1]['end_ns']-origin)/1e9+4/60
            base,bd,bp=replay(baseline,origin,'fifo4',phase,horizon,60)
            ideal,zd,zp=replay(optimistic,origin,'fifo4',phase,horizon,60)
            steady_b=[x for x in base if first<=x['released_ns']<last]
            steady_z=[x for x in ideal if first<=x['released_ns']<last]
            assert len(steady_b)==len(steady_z)==900
            # Compare batch identifiers and output-frame position, no reassigned input labels.
            unchanged=sum(a['key']==b['key'] for a,b in zip(steady_b,steady_z))
            deadlines={}
            for x in base:deadlines.setdefault(x['key'][0],x['released_ns'])
            assert all(r['index'] in deadlines for r in rows)
            ds=[deadlines[r['index']] for r in rows]
            native=latest_starts(ds,gen,cycles)
            free=latest_starts(ds,gen,free_cycles)
            ids=[j for j,r in enumerate(rows) if first<=r['host_ns']<last]
            saved=[(free[j]-native[j])/1e6 for j in ids];assert min(saved)>=0
            rows_out.append(dict(ordinal=ordinal,episode=d['episode'],phase=phase,
                slots=900,identical_batch_and_frame_slots=unchanged,
                ordinary_repeated_slots=sum(x['repeated'] for x in steady_b),
                free_maintenance_repeated_slots=sum(x['repeated'] for x in steady_z),
                ordinary_dropped_frames=sum(first<=x['at_ns']<last for x in bd),
                free_maintenance_dropped_frames=sum(first<=x['at_ns']<last for x in zd),
                latest_feasible_admission_bound_gain_ms=stats(saved),
                blocks_with_nonzero_latest_admission_gain=sum(x>0 for x in saved),
                ordinary_host_to_first_presentation_margin_ms=stats([(ds[j]-rows[j]['host_ns'])/1e6 for j in ids]),
                gen_duration_held_fixed=True,real_ROB_cost_included=False))
    result=dict(status='completed_conditional_deadline_headroom38',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        results=rows_out,new_GPU_runs=0,new_Q_scores=0,synthetic_solver_fixtures=3,
        scope=['Frozen original60Hz/FIFO4/two phases; no phase or deadline search.',
               'Removing all maintenance and wakeup jitter is a timing counterfactual with measured generation durations held fixed, not executable ROB performance.',
               'Only frame identifiers compared. Actual RGB and input response would change if admissions changed; no Q or visible-response inference.',
               'Latest feasible serial starts solved backward using known future durations: an oracle comparison, not a deployable policy or universal hardware bound.',
               'Compares an equally deadline-optimized native schedule against zero-maintenance. Current early pacing is not assumed to be the strongest admission policy.',
               'Any measured gain must pay real ROB cost and meet same Q. This is an opportunity screen only.'])
    result['opportunity_gate_passed']=bool(summary['potential_ROB_window']) and all(
        r['free_maintenance_repeated_slots']<=r['ordinary_repeated_slots'] and
        r['free_maintenance_dropped_frames']<=r['ordinary_dropped_frames'] and (
        r['free_maintenance_repeated_slots']<r['ordinary_repeated_slots'] or
        r['free_maintenance_dropped_frames']<r['ordinary_dropped_frames']) for r in rows_out)
    result['decision']='freeze_same_policy_ROB_pair' if result['opportunity_gate_passed'] else 'stop_fixed_history256_candidate'
    O.mkdir(exist_ok=False)
    (O/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files]),indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
