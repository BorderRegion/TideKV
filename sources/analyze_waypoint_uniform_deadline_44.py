"""Stronger ordinary timing bounds on identical, loss-free display deadlines.

Existing traces only. Changed admissions imply different inputs/pixels: these
are conditional time calculations, never measured policy performance or Q.
"""
import datetime
import hashlib
import json
from pathlib import Path
import statistics

from analyze_lingbot_continuous_playout_01 import replay
from analyze_waypoint_deadline_headroom_23 import latest_starts

R=Path('/home/ws/work/kv_video_exp');B=R/'runs/waypoint_compact_history_43'
O=R/'reports/Waypoint_Uniform_Deadline_44'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def stats(xs):
    return dict(count=len(xs),mean=statistics.mean(xs),min=min(xs),max=max(xs))


def outputs(rows,origin,phase,deadlines,starts,generation,end_seconds):
    ready=[s+g for s,g in zip(starts,generation,strict=True)]
    # Ordinary output staging: never overwrite a prior batch's final display.
    # At most one already-produced CPU batch is held; this does not delay GPU
    # maintenance or increase FIFO4 capacity. Costs are not newly measured.
    released=[max(h,origin+round(((4*(j+1)-1)/60+phase)*1e9)+1)
        for j,h in enumerate(ready)]
    assert all(h<=d for h,d in zip(released,deadlines,strict=True))
    assert all(a<=b for a,b in zip(released,ready[1:]))
    chunks=[dict(index=136,released_ns=origin-1,frames=1,input={})]+[
        dict(index=r['index'],released_ns=t,frames=4,input={}) for r,t in zip(rows,released,strict=True)]
    out,drops,peak=replay(chunks,origin,'fifo4',phase,end_seconds,60)
    first,last=origin+9*10**9,origin+24*10**9
    steady=[x for x in out if first<=x['released_ns']<last]
    assert len(steady)==900
    for j,r in enumerate(rows):
        presented=[x for x in out if x['key']==(r['index'],0)]
        assert len(presented)>=1 and presented[0]['released_ns']==deadlines[j]
    ids=[j for j,t in enumerate(deadlines) if first<=t<last]
    return dict(slots=len(steady),repeated_slots=sum(x['repeated'] for x in steady),
        dropped_frames=sum(first<=x['at_ns']<last for x in drops),peak_FIFO_frames=peak,
        output_staging_delay_ms=stats([(released[j]-ready[j])/1e6 for j in ids]),
        first_frame_age_from_admission_ms=stats([(deadlines[j]-starts[j])/1e6 for j in ids]),
        keys=[x['key'] for x in steady]),ids


def main():
    protocol=json.loads((R/'research/Waypoint_Uniform_Deadline_44_protocol.json').read_text())
    summary=json.loads((R/'reports/Waypoint_Compact_History_43/summary.json').read_text())
    assert summary['status']=='completed_history43_analysis' and summary['potential_ROB_window']
    manifest=json.loads((R/'reports/Waypoint_Compact_History_43/manifest.json').read_text())
    pinned={x['path']:x['sha256'] for x in manifest['files']}
    # Independent small integer recurrence: every eighth cycle is longer.
    ds=[100+67*j for j in range(24)];g=[61]*24;c=[79 if j%8==7 else 61 for j in range(24)]
    a=latest_starts(ds,g,c);z=latest_starts(ds,g,g)
    assert max(y-x for x,y in zip(a,z))==12
    assert min(y-x for x,y in zip(a,z))==0
    rows_out=[];files=[Path(__file__),R/'research/Waypoint_Uniform_Deadline_44_protocol.json']
    for ordinal in (0,1):
        p=B/f'run{ordinal}.json';assert sha(p)==pinned[str(p)];files.append(p)
        d=json.loads(p.read_text());rows=d['rows'];origin=d['origin_ns'];n=len(rows)
        g=[r['host_ns']-r['wait_end_ns'] for r in rows]
        h=[r['end_ns']-r['maintenance_end_ns']+(rows[j+1]['wait_start_ns']-r['end_ns'] if j+1<n else 0) for j,r in enumerate(rows)]
        m=[r['maintenance_end_ns']-r['host_ns'] for r in rows]
        c=[x+y+z for x,y,z in zip(g,m,h,strict=True)]
        free=[x+y for x,y in zip(g,h,strict=True)]
        guard=protocol['fixed_guard_ms']
        gg=[round(guard['generation']*1e6)]*n
        gc=[gg[j]+round((guard['bookkeeping']+(guard['full_maintenance'] if r['index']%8==0 else guard['provisional']))*1e6) for j,r in enumerate(rows)]
        bound_checks=dict(generation=all(x<=gg[j] for j,x in enumerate(g)),
            complete_work=all(x<=gc[j] for j,x in enumerate(c)),
            minimum_generation_slack_ms=min((gg[j]-x)/1e6 for j,x in enumerate(g)),
            minimum_complete_slack_ms=min((gc[j]-x)/1e6 for j,x in enumerate(c)))
        for phase in (0,1/120):
            # Uniform deadlines are prescribed. They do not inherit the
            # ordinary trace's missed/dropped-frame presentation times.
            deadlines=[origin+round((4*(j+1)/60+phase)*1e9) for j in range(n)]
            native=latest_starts(deadlines,g,c);zero=latest_starts(deadlines,g,free)
            assert min(native)>=origin and min(zero)>=origin
            horizon=(deadlines[-1]-origin)/1e9+4/60
            normal,ids=outputs(rows,origin,phase,deadlines,native,g,horizon)
            ideal,_=outputs(rows,origin,phase,deadlines,zero,g,horizon)
            assert normal['keys']==ideal['keys'];normal.pop('keys');ideal.pop('keys')
            assert normal['repeated_slots']==normal['dropped_frames']==ideal['repeated_slots']==ideal['dropped_frames']==0
            guarded=None
            if bound_checks['generation'] and bound_checks['complete_work']:
                scheduled=latest_starts(deadlines,gg,gc)
                assert all(s+x<=t for s,x,t in zip(scheduled,c,scheduled[1:]))
                guarded,_=outputs(rows,origin,phase,deadlines,scheduled,g,horizon)
                guarded.pop('keys')
                guarded['earlier_admission_vs_free_oracle_ms']=stats([(zero[j]-scheduled[j])/1e6 for j in ids])
            rows_out.append(dict(episode=d['episode'],phase=phase,ordinary_uniform=normal,
                free_uniform=ideal,oracle_admission_difference_ms=stats([(zero[j]-native[j])/1e6 for j in ids]),
                guarded_ordinary=guarded,guard_checks=bound_checks))
    result=dict(status='completed_uniform_deadline44_CPU_audit',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),results=rows_out,
        new_GPU_runs=0,new_generated_frames=0,new_Q_scores=0,
        interpretation='At fixed measured durations, ordinary serial work can satisfy the same uniform loss-free deadlines as zero maintenance, with earlier input admission. This is a stronger baseline question than the original fixed pacing.',
        scope=protocol['scope'])
    O.mkdir(exist_ok=False)
    (O/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files]),indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
