"""Check the combined calendar + CPU-slot gate, including45's counterexample."""
import json
from waypoint_ordinary_calendar_45 import GENERATION_NS, cost_ns, target_ns, deadline_ns, release_ns
from check_waypoint_ordinary_calendar_45 import main as base_main
from analyze_lingbot_continuous_playout_01 import replay
import contextlib,io


def simulate(placement, disturbance=0):
    end=published=0;misses=[];chunks=[dict(index=136,released_ns=-1,frames=1,input={})]
    for j in range(375):
        start=max(target_ns(0,j,'calendar'),end)+(disturbance if j==160 else 0)
        if placement=='before_generation':start=max(start,published)
        generation_end=start+GENERATION_NS
        ready=max(generation_end,published) if placement=='before_CPU_copy' else generation_end
        if ready>deadline_ns(0,j):misses.append(j)
        previous_publication=published
        published=max(ready,release_ns(0,j))
        end=ready+cost_ns(j)-GENERATION_NS
        if placement=='before_CPU_copy':assert ready>=previous_publication
        chunks.append(dict(index=137+j,released_ns=published,frames=4,input={}))
    playback=[]
    for phase in (0,1/120):
        output,drops,peak=replay(chunks,0,'fifo4',phase,25,60)
        window=[x for x in output if 9e9<=x['released_ns']<24e9]
        playback.append(dict(phase=phase,repeat=sum(x['repeated'] for x in window),drop=sum(9e9<=x['at_ns']<24e9 for x in drops),peak=peak))
    return dict(placement=placement,missed_generation_deadlines=len(misses),first_misses=misses[:12],playback=playback)


def main():
    stdout=io.StringIO()
    with contextlib.redirect_stdout(stdout):base_main()
    inherited=json.loads(stdout.getvalue());old=simulate('before_generation');fixed=simulate('before_CPU_copy');late=simulate('before_CPU_copy',30_000_000)
    assert old['missed_generation_deadlines']==92
    assert not fixed['missed_generation_deadlines']
    assert all(p['repeat']==p['drop']==0 and p['peak']<=4 for p in fixed['playback'])
    assert late['missed_generation_deadlines']>0 and any(p['repeat']>0 for p in late['playback'])
    print(json.dumps(dict(status='passed_calendar46_CPU_contract',checks=inherited['checks']+['full_combined_guard_costs_and_CPU_slot_placement','45_pre_generation_gate_counterexample_retained_92misses','46_gate_before_CPU_copy_zero_misses_and_one_batch_bound','late_wakeups_still_charged'],prior45_counterexample=old,corrected46=fixed,disturbance=late,GPU_runs=0,future_input_access=False),indent=2))
if __name__=='__main__':main()
