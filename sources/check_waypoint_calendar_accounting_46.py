"""Synthetic complete traces check the new causal publication/latency analyzer."""
import json
from copy import deepcopy
from check_waypoint_compact_history_43 import fixture
from waypoint_timed_inputs_08 import ArrivalBuffer, planned_events, audit_admissions
from waypoint_ordinary_calendar_45 import target_ns, release_ns
from analyze_waypoint_ordinary_calendar_46 import metrics, PROTOCOL_SHA


def build(policy):
    d=fixture();d.update(protocol_sha256=PROTOCOL_SHA,policy=policy,publisher_peak_pending=1,publication_count=375)
    buffer=ArrivalBuffer();schedule=planned_events(466);cursor=0;spans=[];rows=[];end=0;published=0
    for j in range(375):
        target=target_ns(0,j,policy);start=max(target,end,published)
        while cursor<len(schedule) and schedule[cursor]['offset_ns']+15000<=start:
            e=schedule[cursor];a=e['offset_ns']+10000
            buffer.push(dict(e,source_pid=17,received_ns=a+5000),e['offset_ns'],a)
            spans.append(dict(id=e['id'],send_begin_ns=a,send_end_ns=a+20000));cursor+=1
        inp=buffer.admit(start);i=137+j;host=start+60_000_000
        maintenance_end=host+(18_000_000 if i%8==0 else 200_000)
        pub=dict(index=i,ready_ns=host,earliest_ns=release_ns(0,j),submit_begin_ns=host,submitted_ns=host+5000,published_ns=max(host+10000,release_ns(0,j)))
        row=dict(index=i,input=inp,frames=4,host_ns=host,maintenance_end_ns=maintenance_end,maintenance={'parts':4 if i%8==0 else 0},scheduled_admission_ns=target,wait_start_ns=end,wait_end_ns=start,output_wait_start_ns=host-1000,output_wait_end_ns=host-500,publisher_submit_end_ns=host+6000,publication=pub,frame_idx=i,frame_timestamp=i,end_ns=maintenance_end+100000,generation_host_ms=60.,generation_total_host_ms=60.,maintenance_ms=(maintenance_end-host)/1e6,bookkeeping_ms=.1,active_cycle_ms=(maintenance_end+100000-start)/1e6,scheduler_wait_ms=(start-end)/1e6,admission_lateness_ms=(start-target)/1e6)
        rows.append(row);end=row['end_ns']+(7_000_000 if i==256 else 0);published=pub['published_ns']
    assert cursor==1094
    d.update(rows=rows,events=buffer.events,emission_intervals=spans,input_audit=audit_admissions(buffer.events,rows),measured_wall_seconds=end/1e9)
    return d


def main():
    gpu=[dict(unix_ns=10*10**9,active=80.,board_MiB=4000.,watts=250.,sm_MHz=2800.)]
    checked=[]
    for policy in ('paced','calendar'):
        d=build(policy);out,_=metrics(d,gpu)
        assert out['guards']['complete_over_budget_all'][0]['index']==256
        if policy=='calendar':assert all(p['repeated_slots']==p['dropped_frames']==0 for p in out['playback'])
        else:assert out['playback'][0]['repeated_slots']>0
        checked.append(policy+'_1094causal_events_375complete_rows_and_retained_history_audit')
    for name,edit in [('publication_before_ready',lambda r:r['publication'].update(published_ns=r['host_ns']-1)),('missing_submit_cost',lambda r:r.update(publisher_submit_end_ns=r['maintenance_end_ns']+1))]:
        d=build('calendar');edit(d['rows'][100])
        try:metrics(d,gpu)
        except AssertionError:checked.append(name+'_rejected')
        else:raise AssertionError(name)
    print(json.dumps(dict(status='passed_calendar46_accounting',checks=checked),indent=2))
if __name__=='__main__':main()
