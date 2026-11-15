"""Independent small exhaustive solver test and conserved-work fixtures."""
import itertools
import json
from analyze_waypoint_freshness_bound_51 import latest_starts,equal_work_split


def main():
    checked=0;feasible=0;deadlines=[3,6,9]
    for generation in itertools.product((1,2),repeat=3):
        for maintenance in itertools.product((0,3),repeat=3):
            cycles=[g+m for g,m in zip(generation,maintenance,strict=True)]
            calculated=latest_starts(deadlines,generation,cycles)
            maximum=[-100]*3
            for start in itertools.product(range(-4,10),repeat=3):
                if any(s+g>d for s,g,d in zip(start,generation,deadlines,strict=True)):continue
                if any(start[j]+cycles[j]>start[j+1] for j in range(2)):continue
                assert all(a<=b for a,b in zip(start,calculated,strict=True))
                maximum=[max(a,b) for a,b in zip(maximum,start,strict=True)]
                feasible+=1
            assert maximum==calculated;checked+=1
    rows=[dict(index=i) for i in range(137,160)]
    maintenance=[19 if r['index']%8==0 else 1 for r in rows]
    result=equal_work_split(rows,maintenance)
    assert result[:7]==maintenance[:7]
    for parent in (144,152):
        j=parent-137;assert result[j:j+4]==[5,6,6,5]
    assert sum(result)==sum(maintenance)
    for bad in [([1],[2],[1]),([1,2],[1],[2]),([1],[0],[1])]:
        try:latest_starts(*bad)
        except AssertionError:pass
        else:raise AssertionError('Invalid service input accepted')
    print(json.dumps(dict(status='passed_freshness_bound51_CPU_contract',exhaustive_cost_configurations=checked,
        feasible_integer_schedules_checked=feasible,componentwise_latest_proved_on_fixture=True,
        ideal_split_preserves_total=True,negative_inputs_rejected=3,new_GPU_runs=0),indent=2))


if __name__=='__main__':main()
