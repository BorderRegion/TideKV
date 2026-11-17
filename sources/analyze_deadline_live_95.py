"""Recompute finite fresh-protection metrics from raw host timestamps."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def pct(values,p):
    if not values:return None
    a=sorted(values);at=(len(a)-1)*p/100.;lo=math.floor(at);hi=math.ceil(at)
    return a[lo]+(a[hi]-a[lo])*(at-lo)


def median(values):return statistics.median(values) if values else None


def analyze(x):
    assert x['status']=='completed_deadline_live'
    assert x['protected_warmup_qualification_passed']
    protocol=x['protocol'];arms=protocol['arm_config'];seen=set();rows=[];excluded=[]
    from lingbot_deadline_policy_95 import choose
    for r in x['runs']:
        key=(r['round'],r['arm']);assert key not in seen;seen.add(key)
        start=r['input_origin_ns'];end=start+round(protocol['window_seconds']*1e9)
        live=[c for c in r['chunks'] if c['input'] is not None]
        window=[c for c in live if c['released_ns']<=end]
        for c in live:
            assert c['publication_fence_retired']
            assert c['released_ns'] <= c['clean_enqueue_started_ns'] <= c['clean_enqueue_finished_ns'] <= r['drained_ns']
            assert c['input']['arrived_ns']<=c['input']['admitted_ns']<=c['cpu_ready_ns']<=c['released_ns']<=r['drained_ns']
        fps=sum(c['frames'] for c in window)/protocol['window_seconds']
        cycle=sum(c['frames'] for c in live)/((r['drained_ns']-start)/1e9)
        assert math.isclose(fps,r['service_fps'],abs_tol=1e-10)
        assert math.isclose(cycle,r['complete_cycle_fps'],abs_tol=1e-10)
        responses=[];missing=misses=0
        for e in r['input_events'][1:]:
            matching=[c for c in live if c['input']['input_id']==e['input_id']]
            first=min((c['released_ns'] for c in matching),default=None)
            latency=(first-e['arrived_ns'])/1e6 if first is not None else None
            missing+=first is None
            misses+=first is None or latency>protocol['response_budget_ms']
            if latency is not None:responses.append(latency)
        assert misses==r['response_misses']
        gaps=[(b['released_ns']-a['released_ns'])/1e6 for a,b in zip(window,window[1:])]
        attempts=r['attempts'];rejected=[a for a in attempts if a['rejected']]
        prediction_rows=[]
        calibration=protocol['cost_calibration'][arms[r['arm']]['protection']]
        for attempt in attempts:
            latest=attempt['observed_latest_input']
            assert latest['arrived_ns'] <= latest['admitted_ns'] <= attempt['decision_observed_ns']
            samples=[(c['clean_wait_observed_ns']-c['clean_enqueue_started_ns'])/1e6
                     for c in r['chunks'] if 49<=c['index']<attempt['index'] and 'clean_wait_observed_ns' in c][-16:]
            decision=choose(mode=arms[r['arm']]['policy'],attempt=attempt['attempt'],
                current_input_id=attempt['input']['input_id'],latest_input_id=latest['input_id'],
                arrived_ns=latest['arrived_ns'],now_ns=attempt['decision_observed_ns'],
                deadline_ms=protocol['response_budget_ms'],
                current_attempt_ms=(attempt['cpu_ready_ns']-attempt['attempt_started_ns'])/1e6,
                clean_ms=median(samples) if samples else calibration['initial_clean_ms'],
                recovery_ms=calibration['recovery_ms'],retained_roll_saving_ms=calibration['retained_roll_saving_ms'])
            assert decision==attempt['decision'] and decision['reject']==attempt['rejected']
            if decision['reason']=='retry_predicted_to_rescue_deadline':
                accepted=next(c for c in live if c['index']==attempt['index'])
                matched=accepted['input']['input_id']==latest['input_id']
                actual=(accepted['released_ns']-latest['arrived_ns'])/1e6 if matched else None
                prediction_rows.append(dict(index=attempt['index'],input_id=latest['input_id'],same_input_after_recovery=matched,
                    predicted_response_ms=decision['predicted_retry_response_ms'],actual_response_ms=actual,
                    actual_on_time=actual<=protocol['response_budget_ms'] if matched else None))

        assert len(rejected)==r['observed_cancellations']
        assert max(a['private_KV_copy_bytes']+a['auxiliary_snapshot_bytes'] for a in attempts)==r['peak_private_snapshot_bytes']
        assert sum(a['private_KV_copy_bytes'] for a in attempts)==r['snapshot_KV_payload_bytes']
        assert sum(a.get('recovery_KV_copy_payload_bytes',0) for a in attempts)==r['undo_KV_payload_bytes']
        calls=sum(sum(n>0 for n in a['policy']['active_tokens']) for a in attempts)/len(live)
        assert math.isclose(calls,r['model_calls_per_accepted_chunk'],abs_tol=1e-12)
        for c in live:
            at=[a for a in attempts if a['index']==c['index']]
            assert len(at)==c['attempts'] and sum(not a['rejected'] for a in at)==1
            accepted=next(a for a in at if not a['rejected'])
            assert accepted['input']['input_id']==c['input']['input_id']
            assert len(at)<=2 and (not at[0]['rejected'] or at[0]['observed_new_input']['input_id']>at[0]['input']['input_id'])
        valid=(r['round']>0 and r['window_new_torch_graphs']==0 and r['window_new_triton_kernels']==0 and
               all(a['forbidden_bench_calls']==0 for a in r['window_attention_delta']))
        assert valid==r['timing_eligible']
        item=dict(round=r['round'],arm=r['arm'],timing_eligible=valid,fps=fps,complete_cycle_fps=cycle,
            output_gap_p95_ms=pct(gaps,95),output_gap_max_ms=max(gaps) if gaps else None,
            response_p95_ms=pct(responses,95),response_misses=misses,response_events=len(r['input_events'])-1,
            missing_outputs=missing,cancellations=len(rejected),accepted_chunks=len(live),
            GPU_peak_allocated_GiB=r['peak_allocated_bytes']/2**30,
            private_snapshot_MiB=r['peak_private_snapshot_bytes']/2**20,
            model_calls_per_accepted_chunk=r['model_calls_per_accepted_chunk'],
            snapshot_KV_payload_GiB=r['snapshot_KV_payload_bytes']/2**30,
            undo_KV_payload_GiB=r['undo_KV_payload_bytes']/2**30,
            snapshot_stream_mean_ms=statistics.mean(a['stream_interval_ms']['snapshot'] for a in attempts),
            recovery_stream_mean_ms=statistics.mean(a['stream_interval_ms']['recovery'] for a in rejected) if rejected else None,
            responses_nonmissing_ms=responses,predicted_deadline_rescues=prediction_rows,
            decision_reason_counts={reason:sum(a["decision"]["reason"]==reason for a in attempts) for reason in sorted({a["decision"]["reason"] for a in attempts})})
        rows.append(item)
        if r['round']>0 and not valid:
            excluded.append(dict(round=r['round'],arm=r['arm'],graphs=r['window_new_torch_graphs'],
                                 triton=r['window_new_triton_kernels'],attention=r['window_attention_delta']))
    expected={(rnd,arm) for rnd,order in enumerate(protocol['round_orders']) for arm in order}
    assert seen==expected
    summaries={}
    metrics=['fps','complete_cycle_fps','output_gap_p95_ms','output_gap_max_ms','response_p95_ms',
             'GPU_peak_allocated_GiB','private_snapshot_MiB','model_calls_per_accepted_chunk',
             'snapshot_KV_payload_GiB','undo_KV_payload_GiB','snapshot_stream_mean_ms','recovery_stream_mean_ms']
    for arm in arms:
        group=[r for r in rows if r['timing_eligible'] and r['arm']==arm]
        summaries[arm]=dict(valid_runs=len(group),median={k:median([r[k] for r in group if r[k] is not None]) for k in metrics},
            response_misses=sum(r['response_misses'] for r in group),response_events=sum(r['response_events'] for r in group),
            missing_outputs=sum(r['missing_outputs'] for r in group),observed_cancellations=sum(r['cancellations'] for r in group),
            predicted_deadline_rescue_attempts=sum(len(r['predicted_deadline_rescues']) for r in group),
            predicted_rescues_actually_on_time=sum(p['actual_on_time'] is True for r in group for p in r['predicted_deadline_rescues']),
            predicted_rescues_missed=sum(p['actual_on_time'] is False for r in group for p in r['predicted_deadline_rescues']),
            predicted_rescues_superseded=sum(not p['same_input_after_recovery'] for r in group for p in r['predicted_deadline_rescues']))
    pairs=[]
    for baseline,method,meaning in protocol['comparisons']:
        comparison=[]
        for rnd in range(1,len(protocol['round_orders'])):
            a=next(r for r in rows if r['round']==rnd and r['arm']==baseline)
            b=next(r for r in rows if r['round']==rnd and r['arm']==method)
            if not(a['timing_eligible'] and b['timing_eligible']):continue
            comparison.append(dict(round=rnd,complete_cycle_FPS_change_pct=(b['complete_cycle_fps']/a['complete_cycle_fps']-1)*100,
                gap_P95_change_pct=(b['output_gap_p95_ms']/a['output_gap_p95_ms']-1)*100 if a['output_gap_p95_ms'] and b['output_gap_p95_ms'] is not None else None,
                response_P95_change_pct=(b['response_p95_ms']/a['response_p95_ms']-1)*100 if a['response_p95_ms'] and b['response_p95_ms'] is not None else None,
                response_misses_change=b['response_misses']-a['response_misses'],
                GPU_peak_change_MiB=(b['GPU_peak_allocated_GiB']-a['GPU_peak_allocated_GiB'])*1024,
                private_snapshot_change_MiB=b['private_snapshot_MiB']-a['private_snapshot_MiB']))
        pairs.append(dict(baseline=baseline,method=method,meaning=meaning,matched_rounds=len(comparison),pairs=comparison,
            median={k:median([c[k] for c in comparison if c[k] is not None]) for k in comparison[0] if k!='round'} if comparison else {}))
    return dict(schema='external95_deadline_live_analysis/v1',status='complete_analysis',quality_accepted=False,
        external_author_implementation=False,baseline_origins=dict(native_four='Pinned official FlashDreams runtime plus shared measurement/input-admission harness',
        external_tf='Independent locally calibrated Speculative Forcing TF paper adaptation',
        row_greedy='Internal optimized evicted-row undo with blind cancel',tide_greedy='Read-set protection with same blind rule',row_deadline='Same optimized row undo with common deadline gate',tide_deadline='Same read-set protection with common deadline gate; information-equivalent minimum backup may match'),
        endpoint='Accepted CPU-RGB callback before clean enqueue, all arms; final clean drained for complete-cycleFPS. No physical display claim.',
        statistics='Three fixed technical rounds, common arrival schedule, different realized sampled-input trajectories; not pixel-paired timed outputs or population inference.',
        common_change_from_R42='Immediate accepted-RGB publication before clean enqueue for every arm; new predeclared aperiodic arrivals. Shared optimization, no cross-batch speed ratio.',
        all_timing_windows_eligible=not excluded,excluded_runs=excluded,arms=summaries,comparisons=pairs,rows=rows,
        source_sha256_by_file=x['source_sha256'],protocol_sha256=x['protocol_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();raw=a.source.read_bytes();out=analyze(json.loads(raw))
    out.update(source=str(a.source),source_sha256=hashlib.sha256(raw).hexdigest(),
               analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    assert not a.output.exists();a.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(status=out['status'],arms=out['arms'],excluded_runs=out['excluded_runs']),indent=2))
