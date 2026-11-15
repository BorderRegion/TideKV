"""CPU contracts for fixed ordinary/ROB calendars and complete trace accounting."""
import json
from waypoint_freshness_calendar_49 import target_ns,cost_ns,deadline_ns,release_ns,expected_parts,GENERATION_NS,PART_GUARDS_MS
from waypoint_ordinary_calendar_45 import target_ns as ordinary_target
from analyze_waypoint_segmented_fp8_47_r1 import calendar
from analyze_lingbot_continuous_playout_01 import replay
from check_waypoint_compact_history_43 import fixture
from waypoint_timed_inputs_08 import ArrivalBuffer,planned_events,audit_admissions
from analyze_waypoint_freshness_calendar_49 import metrics,PROTOCOL_SHA


def simulate(policy,disturbance=0):
    end=published=0;misses=[];chunks=[dict(index=136,released_ns=-1,frames=1,input={})]
    for j in range(375):
        start=max(target_ns(0,j,policy),end)+(disturbance if j==160 else 0)
        ready=max(start+GENERATION_NS,published)
        if ready>deadline_ns(0,j):misses.append(j)
        previous=published;published=max(ready,release_ns(0,j))
        # Prefix136 already has complete maintenance: no pending ROB groups137..139.
        charged=63_400_000 if policy=='rob' and 137+j<144 else cost_ns(j,policy)
        end=ready+charged-GENERATION_NS
        assert ready>=previous
        chunks.append(dict(index=137+j,released_ns=published,frames=4,input={}))
    playback=[]
    for phase in (0,1/120):
        out,drops,peak=replay(chunks,0,'fifo4',phase,25,60)
        window=[x for x in out if 9e9<=x['released_ns']<24e9]
        playback.append(dict(phase=phase,repeat=sum(x['repeated'] for x in window),drop=sum(9e9<=x['at_ns']<24e9 for x in drops),peak=peak))
    return dict(missed_deadlines=len(misses),playback=playback)


def build(policy):
    d=fixture();d.update(protocol_sha256=PROTOCOL_SHA,policy=policy,publisher_peak_pending=1,publication_count=375,
        arm='native_P8' if policy=='ordinary' else 'liveness_P8',private_tasks_created=0 if policy=='ordinary' else 46,
        dead_tail_advances=0 if policy=='ordinary' else 184,elided_tail_scratch_bytes=0 if policy=='ordinary' else 46*48*2**20,
        pool_events=[] if policy=='ordinary' else [dict(parent=p,at=p+k,part=k) for p in range(144,505,8) for k in range(4)],
        max_owned_bytes=0,max_scratch_bytes=0)
    buffer=ArrivalBuffer();schedule=planned_events(466);cursor=0;spans=[];rows=[];end=published=0
    for j in range(375):
        target=target_ns(0,j,policy);start=max(target,end)
        while cursor<len(schedule) and schedule[cursor]['offset_ns']+15000<=start:
            e=schedule[cursor];a=e['offset_ns']+10000
            buffer.push(dict(e,source_pid=17,received_ns=a+5000),e['offset_ns'],a)
            spans.append(dict(id=e['id'],send_begin_ns=a,send_end_ns=a+20000));cursor+=1
        inp=buffer.admit(start);i=137+j;host=max(start+60_000_000,published)
        part=expected_parts(i,policy)
        maintenance_end=host+({0:200_000,1:5_700_000,4:18_000_000}[part])
        pub=dict(index=i,ready_ns=host,earliest_ns=release_ns(0,j),submit_begin_ns=host,submitted_ns=host+5000,published_ns=max(host+10000,release_ns(0,j)))
        row=dict(index=i,input=inp,frames=4,host_ns=host,maintenance_end_ns=maintenance_end,maintenance={'parts':part},
            scheduled_admission_ns=target,wait_start_ns=end,wait_end_ns=start,output_wait_start_ns=start+59_000_000,
            output_wait_end_ns=host-500,publisher_submit_end_ns=host+6000,publication=pub,frame_idx=i,frame_timestamp=i,
            end_ns=maintenance_end+100000,generation_host_ms=(host-start)/1e6,generation_total_host_ms=(host-start)/1e6,
            maintenance_ms=(maintenance_end-host)/1e6,bookkeeping_ms=.1,active_cycle_ms=(maintenance_end+100000-start)/1e6,
            scheduler_wait_ms=(start-end)/1e6,admission_lateness_ms=(start-target)/1e6)
        rows.append(row);end=row['end_ns']+(7_000_000 if i==256 else 0);published=pub['published_ns']
    assert cursor==1094
    d.update(rows=rows,events=buffer.events,emission_intervals=spans,input_audit=audit_admissions(buffer.events,rows),measured_wall_seconds=end/1e9)
    return d


def main():
    checks=[];contracts={}
    reference=calendar(PART_GUARDS_MS+[.3]*4)
    assert reference['feasible']
    for j in range(375):
        assert target_ns(0,j,'ordinary')==ordinary_target(0,j,'calendar')
        assert target_ns(0,j,'rob')==reference['latest'][j]
        for policy in ('ordinary','rob'):
            assert target_ns(0,j,policy)+GENERATION_NS<=deadline_ns(0,j)
            if j<374:assert target_ns(0,j,policy)+cost_ns(j,policy)<=target_ns(0,j+1,policy)
    gpu=[dict(unix_ns=10*10**9,active=80.,board_MiB=4000.,watts=250.,sm_MHz=2800.)]
    for policy in ('ordinary','rob'):
        good=simulate(policy);late=simulate(policy,30_000_000)
        assert good['missed_deadlines']==0 and all(p['repeat']==p['drop']==0 and p['peak']<=4 for p in good['playback'])
        assert late['missed_deadlines']>0 and any(p['repeat']>0 for p in late['playback'])
        d=build(policy);out,_=metrics(d,gpu)
        assert sum(r['maintenance']['parts'] for r in d['rows'])==184
        assert all(p['repeated_slots']==p['dropped_frames']==0 for p in out['playback'])
        assert out['guards']['complete_over_budget_all'][0]['index']==256
        contracts[policy]=dict(guard=good,disturbance=late)
        checks.append(policy+'_full_cost_375blocks_184parts_1094events_bothphase_FIFO4')
    for name,edit in [
        ('missing_part',lambda d:d['rows'][143]['maintenance'].update(parts=0)),
        ('wrong_retirement',lambda d:d['pool_events'][0].update(at=145)),
        ('publication_before_ready',lambda d:d['rows'][100]['publication'].update(published_ns=d['rows'][100]['host_ns']-1)),
        ('unaccounted_submit',lambda d:d['rows'][100].update(publisher_submit_end_ns=d['rows'][100]['maintenance_end_ns']+1))]:
        d=build('rob');edit(d)
        try:metrics(d,gpu)
        except AssertionError:checks.append(name+'_rejected')
        else:raise AssertionError(name)
    print(json.dumps(dict(status='passed_freshness49_CPU_contract',checks=checks,contracts=contracts,GPU_runs=0,future_input_access=False),indent=2))


if __name__=='__main__':main()
