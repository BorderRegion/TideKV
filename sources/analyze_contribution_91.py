"""Recompute contribution/application contrasts from frozen evidence only."""
import argparse, csv, hashlib, json, math, statistics
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repository',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();M=a.repository;E=M/'evidence';sources={}
    def read(n):
        p=E/n;sources[n]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text())
    s8=read('Waypoint_Confirmation_08_summary.json');s21=read('Waypoint_Continuation_21_summary.json')
    s22=read('Waypoint_Cost_22_summary.json');s29=read('Waypoint_Review_29_Verbal_01_summary.json')
    s81=read('TideKV_Transfer_81_summary.json');s82=read('TideKV_Browser_82_summary.json')
    s91=read('TideKV_Contribution_91_backup_search.json')
    deadlines=[]
    for episode in (466,467):
        b=next(r for r in s8['groups'] if (r['episode'],r['arm'])==(episode,'native_P4'))
        c=next(r for r in s8['groups'] if (r['episode'],r['arm'])==(episode,'maskedROB_P4'))
        assert b['eligible']['count']==c['eligible']['count']==2172
        for d in (100,150,200,250):
            n=2172;bm=b['eligible']['over_deadline'][str(d)];cm=c['eligible']['over_deadline'][str(d)]
            deadlines.append(dict(episode=episode,deadline_ms=d,eligible_inputs=n,baseline_misses=bm,candidate_misses=cm,
                baseline_miss_percent=100*bm/n,candidate_miss_percent=100*cm/n,
                miss_reduction_percentage_points=100*(bm-cm)/n,
                relative_miss_reduction_percent=100*(bm-cm)/bm if bm else None,
                baseline_host_p95_ms=b['eligible']['host_ms']['p95'],candidate_host_p95_ms=c['eligible']['host_ms']['p95'],
                service_fps_change_percent=100*(c['service_fps_mean']/b['service_fps_mean']-1)))
    timing=[]
    for r in s22['comparisons']:
        c=next(x for x in s22['metrics'] if x['ordinal']==r['candidate_ordinal'])
        b=next(x for x in s22['metrics'] if x['ordinal']==r['reference_ordinal'])
        fps=100*(c['offline_service_fps']/b['offline_service_fps']-1)
        gap=100*(1-c['host_batch_gap_ms']['p95']/b['host_batch_gap_ms']['p95'])
        assert abs(fps-r['offline_fps_gain_percent'])<1e-10
        assert abs(gap-r['host_gap_p95_reduction_percent'])<1e-10
        timing.append(dict(episode=r['episode'],repeat=r['repeat'],baseline=r['reference'],
            fps_change_percent=fps,p95_gap_reduction_percent=gap,
            baseline_p95_ms=b['host_batch_gap_ms']['p95'],candidate_p95_ms=c['host_batch_gap_ms']['p95']))
    memory=[]
    for e in (466,467):
        c=next(r for r in s21['memory'] if (r['episode'],r['arm'])==(e,'progressive_P4'))
        for arm in ('private_progressive_P4','atomic_P4'):
            b=next(r for r in s21['memory'] if (r['episode'],r['arm'])==(e,arm))
            memory.append(dict(episode=e,baseline=arm,owned_before_bytes=b['sampled_owned_highwater_bytes'],
                owned_after_bytes=c['sampled_owned_highwater_bytes'],
                owned_reduction_percent=100*(1-c['sampled_owned_highwater_bytes']/b['sampled_owned_highwater_bytes']),
                scratch_before_bytes=b['sampled_scratch_highwater_bytes'],scratch_after_bytes=c['sampled_scratch_highwater_bytes'],
                joint_peak_known=False,diagnostic_allocator_excluded='Includes capture/audits, not a controlled production-capacity comparison.'))
    runs=[r for r in s81['rows'] if r['timing_eligible']];assert len(runs)==48
    gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
    contrasts=[];group={}
    for arm in ('ordinary','wavefront','borrowed_eager','live_eager'):
        rr=[r for r in runs if r['arm']==arm];assert len(rr)==12
        group[arm]=dict(fps=gm(r['output_frames']*1e9/(r['ended_ns']-r['started_ns']) for r in rr),
            mean_ms_per_4frame_block=statistics.mean((r['ended_ns']-r['started_ns'])/57e6 for r in rr),
            journal_bytes=max(r['peak_journal_bytes'] for r in rr),
            peak_allocated_bytes_range=[min(r['peak_allocated'] for r in rr),max(r['peak_allocated'] for r in rr)])
    for arm in ('ordinary','wavefront','borrowed_eager'):
        ratios=[];allocation=[]
        for c in [r for r in runs if r['arm']=='live_eager']:
            b=next(r for r in runs if (r['scene'],r['repeat'],r['arm'])==(c['scene'],c['repeat'],arm))
            ratios.append((b['ended_ns']-b['started_ns'])/(c['ended_ns']-c['started_ns']))
            allocation.append(b['peak_allocated']-c['peak_allocated'])
        contrasts.append(dict(baseline=arm,geomean_fps_change_percent=100*(gm(ratios)-1),positive_pairs=sum(x>1 for x in ratios),pairs=12,
            paired_allocated_bytes_saved_range=[min(allocation),max(allocation)]))
    old=group['borrowed_eager']['mean_ms_per_4frame_block']-group['wavefront']['mean_ms_per_4frame_block']
    new=group['live_eager']['mean_ms_per_4frame_block']-group['wavefront']['mean_ms_per_4frame_block']
    matrix=dict(aggregates=group,contrasts=contrasts,old_protection_difference_ms=old,new_protection_difference_ms=new,
        protection_difference_reduction_percent=100*(1-new/old),
        remaining_protection_only_speedup_bound_percent=100*(group['live_eager']['mean_ms_per_4frame_block']/group['wavefront']['mean_ms_per_4frame_block']-1),
        bound_scope='Conditional on unchanged work/schedule and measured pure-wavefront mean; not a bound on other models or new work elimination.',
        journal_reduction_percent=100*(1-group['live_eager']['journal_bytes']/group['borrowed_eager']['journal_bytes']),
        logical_KV_checkpoint_bytes_removed_per57blocks=57*3*74649600,
        arbitrary_physical_checkpoint=False,natural_quality_rejection_benefit_established=False)
    assert s29['maintenance_group_reduction_percent']==100*(1-s29['all_stop_total_clean_groups']/s29['all_finish_total_clean_groups'])
    assert s91['exhaustive_subset_checks']==2584
    result=dict(schema='tidekv_contribution91_analysis/v1',status='passed',sources_sha256=sources,
        host_deadlines08=deadlines,waypoint21_memory=memory,waypoint22_timing=timing,matrix81=matrix,
        cancellation29=dict(accepted_clips=s29['accepted_clips'],groups_before=s29['all_finish_total_clean_groups'],groups_after=s29['all_stop_total_clean_groups'],
            reduction_percent=s29['maintenance_group_reduction_percent'],increment_over_best_simple=s29['clean_groups_saved_over_best_simple'],scope=s29['interpretation']),
        full_deadline_table_interpretation='200ms was the original08 target.100/150/250 also retained;150ms is not improved in both episodes. Host eligible-event counts are not independent statistical samples.',
        same_input_retry_quality='For exact deterministic retries with the same state/input/noise, outputs and their deterministic quality scores are unchanged. Recovery capability alone cannot improve an already rejected image.',
        application_status='Real host-deadline and finite cancellation evidence exists; original60FPS plus onlineQ closure and capacity-expanded deployment remain unestablished.',
        new_GPU_jobs=0,new_human_labels=0)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status='passed',deadline_rows=len(deadlines),same_function_pairs=12,
        minimum_search_checks=s91['exhaustive_subset_checks'],remaining_protection_only_percent=matrix['remaining_protection_only_speedup_bound_percent'])))

if __name__=='__main__':main()
