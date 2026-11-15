"""Report fixed49/52 paired results together; never treat frames as IID trials."""
import json
import hashlib
from pathlib import Path

R=Path('/home/ws/work/kv_video_exp')


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    protocol=json.loads((R/'research/Waypoint_Freshness_Repeat_52_protocol.json').read_text())
    old_path=R/'reports/Waypoint_Freshness_Calendar_49/summary.json'
    new_path=R/'reports/Waypoint_Freshness_Repeat_52/summary.json'
    assert sha(old_path)==protocol['initial49_summary_sha256']
    old=json.loads(old_path.read_text());new=json.loads(new_path.read_text())
    assert old['status']=='completed_freshness49_analysis' and new['status']=='completed_repeat52_analysis'
    for s in [old,new]:
        assert s['raw_RGB_frames_hashchecked']==6000 and s['exact_input_accounting_checks']==4376
        assert s['complete_P8_work_per_run']==[184]*4
    assert [(r['episode'],r['policy']) for r in new['runs']]==[tuple(x) for x in protocol['order']]
    paired=[]
    for stage,summary in [(49,old),(52,new)]:
        for pair in summary['pairs']:
            paired.append(dict(stage=stage,**pair))
    phases=[p for pair in paired for p in pair['phases']]
    smooth=all(p['ordinary_repeat']==p['ordinary_drop']==p['rob_repeat']==p['rob_drop']==0 for p in phases)
    direction=all(p['rob_minus_ordinary_mean_admission_age_ms']<0 and
                  p['rob_minus_ordinary_mean_arrival_to_carrying_frame_ms']<0 for p in phases)
    result=dict(status='completed_fixed_replication52_joint_summary',source_summaries=[dict(path=str(p),sha256=sha(p)) for p in [old_path,new_path]],
        paired_trajectory_observations=4,distinct_trajectories=2,independent_GPU_processes=2,
        paired_results=paired,all_observations_same_steady_smoothness=smooth,
        all_paired_mean_freshness_directions_positive=direction,
        frozen_direction_and_smoothness_replicated=smooth and direction,
        verdict='fixed_workpoint_effect_reproduced' if smooth and direction else 'fixed_workpoint_effect_not_consistently_reproduced',
        scope=['Both rounds retained regardless of sign. No parameter, guard, history, phase, or quality-policy selection.',
               'Four paired trajectory observations on two repeated input trajectories and two GPU processes; frame/event counts are not independent samples.',
               'No statistical significance, arbitrary-workload stability, physical visible-action latency, or throughput improvement follows from direction consistency.',
               'Review50 acceptance grade retained independently; no new numerical Q or perfect perceptual-equivalence claim.'])
    output=R/'reports/Waypoint_Freshness_Repeat_52/joint49_52_summary.json'
    with output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
