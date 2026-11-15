"""Counterexamples for an exposed-maintenance opportunity; synthetic clocks."""
from copy import deepcopy
import json

from analyze_waypoint_extended_history_38 import metrics, PROTOCOL_SHA
from waypoint_timed_inputs_08 import planned_events, ArrivalBuffer, audit_admissions


def fixture(generation_ms=54, full_maintenance_ms=20, bookkeeping_ms=.1, episode=466):
    b=ArrivalBuffer();schedule=planned_events(episode);cursor=0;rows=[];last_end=0;spans=[]
    for j in range(375):
        target=500000+round(j*4/60*10**9);admit=max(target,last_end)
        while cursor<len(schedule) and schedule[cursor]['offset_ns']+15000<=admit:
            e=schedule[cursor];a=e['offset_ns']+10000
            b.push(dict(e,source_pid=17,received_ns=a+5000),e['offset_ns'],a)
            spans.append(dict(id=e['id'],send_begin_ns=a,send_end_ns=a+20000));cursor+=1
        inp=b.admit(admit);i=137+j;host=admit+round(generation_ms*10**6)
        m=round((full_maintenance_ms if i%8==0 else .2)*10**6);maintenance_end=host+m;end=maintenance_end+round(bookkeeping_ms*1e6)
        rows.append(dict(index=i,input=inp,host_ns=host,maintenance_end_ns=maintenance_end,end_ns=end,frames=4,frame_idx=i,frame_timestamp=i,
                         maintenance={'parts':4 if i%8==0 else 0},scheduled_admission_ns=target,
                         wait_start_ns=last_end,wait_end_ns=admit,generation_host_ms=(host-admit)/1e6,generation_total_host_ms=(host-admit)/1e6,bookkeeping_ms=(end-maintenance_end)/1e6,
                         maintenance_ms=m/1e6,active_cycle_ms=(end-admit)/1e6,
                         scheduler_wait_ms=(admit-last_end)/1e6,admission_lateness_ms=(admit-target)/1e6))
        last_end=end
    assert cursor==len(schedule)
    return dict(arm='native_P8',global_window=256,ordinal=0,episode=episode,effective_sigmas=[1.,.75,.30078125,0.],denoise_model_calls_per_block=3,cached_conditioning_unchanged=True,model_fps=60,ts_mult=1,quant='fp8w8a8',finite_latent_checks=len(rows),final_KV_finite=True,
                new_live_graphs=0,tasks_drained=True,private_tasks_created=0,
                source_pid=17,consumer_pid=19,protocol_sha256=PROTOCOL_SHA,origin_ns=0,rows=rows,events=b.events,
                emission_intervals=spans,input_audit=audit_admissions(b.events,rows),final_frame_ts=512,
                clock_anchor={'unix_ns':0,'perf_ns':0},measured_wall_seconds=last_end/1e9,
                peak_allocated_GiB=1.,peak_reserved_GiB=2.,drain_after_producer_ms=max(0,last_end-25*10**9)/1e6)


def main():
    gpu=[dict(unix_ns=10*10**9,active=80.,board_MiB=6000.,watts=200.,sm_MHz=2800.)]
    checks=[]
    for episode in (466,467):
        d=fixture(episode=episode)
        out,events=metrics(d,gpu)
        assert out['nominal_time_within1percent'] and out['opportunity']['decision']=='potential_ROB_window_only'
        assert out['opportunity']['full_maintenance_blocked_next_targets']>0
        assert len(events)==1094 and out['eligible']['count']==1086
        assert out['opportunity']['bookkeeping_ms']['mean']>.09
        checks.append(f'episode{episode}_complete_inputs_and_exposed_maintenance')
    for name, data, expected in [
        ('ordinary_has_slack',fixture(43,14),'ordinary_already_fits'),
        ('generation_overload',fixture(70,16),'too_slow'),
        ('amortized_overload',fixture(64,32),'too_slow'),
        ('journal_only_lateness_not_maintenance',fixture(54,12,2),'ordinary_already_fits'),
    ]:
        out,_=metrics(data,gpu)
        assert out['opportunity']['decision']==expected,(name,out['opportunity'])
        checks.append(name)
    base=fixture()
    cases=[]
    bad=deepcopy(base);bad['effective_sigmas']=[1.,.9,.75,.30078125,0.];cases.append(('wrong_schedule',bad))
    bad=deepcopy(base);bad['cached_conditioning_unchanged']=False;cases.append(('conditioning_changed',bad))
    bad=deepcopy(base);bad['source_pid']=bad['consumer_pid'];cases.append(('future_source_not_separate',bad))
    bad=deepcopy(base);bad['rows'][5]['active_cycle_ms']-=.1;cases.append(('uncharged_bookkeeping',bad))
    bad=deepcopy(base);bad['new_live_graphs']=1;cases.append(('live_compilation',bad))
    bad=deepcopy(base);bad['rows'][5]['frame_timestamp']*=2;cases.append(('wrong_model_time',bad))
    for name,bad in cases:
        try:metrics(bad,gpu)
        except AssertionError:pass
        else:raise AssertionError(name)
        checks.append(name)
    print(json.dumps(dict(status='passed_history38_CPU_accounting',checks=checks,
        synthetic_clocks_only=True,new_GPU_runs=0),indent=2))


if __name__=='__main__':main()

