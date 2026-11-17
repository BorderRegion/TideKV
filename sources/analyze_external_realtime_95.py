"""Summarize the preregistered live pilot without mixing baseline origins."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def summarize(state, source):
    assert state['status']=='completed_live_pilot', 'Incomplete/stopped runtime diagnostics are not final timing comparisons'
    arms=list(state['protocol']['arms'])
    result=dict(schema='tidekv_external95_live_summary/v1',source=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),status=state['status'],
        analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256_by_file=state['source_sha256'],quality_accepted=False,
        external_author_implementation=False,performance_scope='CPU RGB readiness in fixed8s interactive windows',
        physical_display_measured=False,arms={},comparisons={})
    eligible=[x for x in state['runs'] if x['timing_eligible']]
    for row in eligible:
        if 'window_new_torch_graphs' in row:
            assert row['window_new_torch_graphs']==0 and row['window_new_triton_kernels']==0
    result['runtime_counter_scope']=('Live input window through drain, with startup reported separately'
        if all('window_new_torch_graphs' in x for x in state['runs']) else
        'Whole arm, including warmup. Exclusion alone does not locate a kernel load inside the measurement window.')
    result['excluded_runs']=[dict(round=x['round'],arm=x['arm'],
        newly_compiled_graphs=x['newly_compiled_graphs'],
        newly_compiled_triton_kernels=x.get('newly_compiled_triton_kernels'),
        window_new_torch_graphs=x.get('window_new_torch_graphs'),
        window_new_triton_kernels=x.get('window_new_triton_kernels'),
        reason='warmup round or failed runtime gate; interpret counters using their stated scope')
        for x in state['runs'] if not x['timing_eligible']]
    result['attention_profile_sha256']=state.get('attention_profiles_sha256')
    result['runtime_checks']=[dict(round=x['round'],arm=x['arm'],
        torch_graphs=x['newly_compiled_graphs'],
        triton_kernel_loads=x.get('newly_compiled_triton_kernels'),
        window_torch_graphs=x.get('window_new_torch_graphs'),
        window_triton_kernel_loads=x.get('window_new_triton_kernels'),
        window_jit_load_ms=x.get('window_jit_load_ms'),
        attention=x.get('attention_dispatch_delta'),eligible=x['timing_eligible'])
        for x in state['runs']]
    # Reuse the existing static prefix to separate a changed input trajectory
    # from policy-dependent work. Warmup durations are never speed evidence.
    warmup=state['protocol'].get('warmup_chunks',0)
    if warmup>=30:
        result['controlled_static_prefix']=dict(indices=[warmup-12,warmup-1],
            scope='Last12pre-window chunks with identical held yaw0. Work decisions only, not timed performance or quality.',
            rng_rule='Same reset seed and full native RNG draw consumption even for accepted tokens; source and all-active qualification establish this rule.',arms={})
        for arm in arms:
            records=[]
            for row in state['runs']:
                if row['round']==0 or row['arm']!=arm:continue
                chunks=[c for c in row['chunks'] if warmup-12<=c['index']<warmup]
                assert len(chunks)==12 and all(c['input'] is None for c in chunks)
                records.append(dict(round=row['round'],rng_before=row['rng_before'],
                    mean_steps=statistics.mean(c['policy']['mean_steps'] for c in chunks),
                    calls=statistics.mean(sum(n>0 for n in c['policy']['active_tokens']) for c in chunks),
                    accepted_after_first_fraction=statistics.mean(1-c['policy']['active_tokens'][1]/c['policy']['active_tokens'][0] for c in chunks),
                    output_sequence_sha256=hashlib.sha256(''.join(c['sha256'] for c in chunks).encode()).hexdigest()))
            result['controlled_static_prefix']['arms'][arm]=dict(records=records,
                identical_output_sequences_across_repeats=len({r['output_sequence_sha256'] for r in records})==1)
    for arm in arms:
        rows=[x for x in eligible if x['arm']==arm]
        out=dict(description=state['protocol']['arms'][arm],eligible_rounds=[x['round'] for x in rows])
        if rows:
            def calls_per_chunk(row):
                end=row['input_origin_ns']+int(state['protocol']['window_seconds']*1e9)
                measured=[c for c in row['chunks'] if c['input'] is not None and c['released_ns']<=end]
                return statistics.mean(sum(n>0 for n in c['policy']['active_tokens']) for c in measured)
            metrics=dict(service_fps=[x['service_fps'] for x in rows],
                complete_cycle_fps_including_drain=[sum(c['frames'] for c in x['chunks'] if c['input'] is not None)/((x['drained_ns']-x['input_origin_ns'])/1e9) for x in rows],
                release_p95_ms=[x['release_gap_ms']['p95'] for x in rows],
                release_max_ms=[x['release_gap_ms']['max'] for x in rows],
                mean_steps=[x['mean_steps'] for x in rows],
                actual_denoising_forward_calls_per_chunk=[calls_per_chunk(x) for x in rows],
                allocated_GiB=[x['peak_allocated_bytes']/2**30 for x in rows],
                reserved_GiB=[x['peak_reserved_bytes']/2**30 for x in rows],
                private_version_MiB=[x.get('version_bank_bytes',0)/2**20 for x in rows],
                history_rescue_MiB=[x.get('history_rescue_bytes',0)/2**20 for x in rows],
                private_snapshot_MiB=[x.get('version_snapshot_bytes',0)/2**20 for x in rows])
            if all('mean_executed_steps' in x for x in rows):
                metrics['mean_executed_steps_including_padding']=[x['mean_executed_steps'] for x in rows]
                for key in ('input_preparation','generation','host_copy_interval','maintenance'):
                    metrics['stream_'+key+'_ms']=[x['component_mean_ms'][key] for x in rows]
                    metrics['complete_cycle_stream_'+key+'_ms']=[statistics.mean(c['stream_interval_ms'][key]
                        for c in x['chunks'] if c['input'] is not None) for x in rows]
                out['component_scope']='Stream elapsed intervals include host gaps; not pure kernel times.'
                out['cycle_scope']='Secondary complete-cycle service and component means include final drain; fixed8s throughput remains primary. Equal phase counts avoid attributing endpoint truncation to maintenance savings.'
                out['phase_breakdown']=[]
                for row in rows:
                    chunks=[c for c in row['chunks'] if c['input'] is not None]
                    for phase in range(4):
                        selected=[c for c in chunks if (c['index']-18)%4==phase]
                        if selected:
                            out['phase_breakdown'].append(dict(round=row['round'],phase=phase,chunks=len(selected),
                                mean_steps=statistics.mean(c['policy']['mean_steps'] for c in selected),
                                calls=statistics.mean(sum(n>0 for n in c['policy']['active_tokens']) for c in selected),
                                stream_interval_ms={key:statistics.mean(c['stream_interval_ms'][key] for c in selected)
                                    for key in ('input_preparation','generation','host_copy_interval','maintenance')}))
            out['metrics']={k:dict(median=statistics.median(v),minimum=min(v),maximum=max(v),per_round=v)
                            for k,v in metrics.items()}
            responses=[r for x in rows for r in x['responses']]
            out['input_responses']=dict(events=len(responses),missing=sum(r['missing_conditioned_output'] for r in responses),
                late=sum(r['arrival_budget_exceeded'] for r in responses),
                dispatch_lag_max_ms=max(r['input_dispatch_lag_ms'] for r in responses),budget_ms=200)
            latency=[r['arrival_to_conditioned_host_frame_ms'] for r in responses if not r['missing_conditioned_output']]
            if latency:
                out['input_responses']['observed_latency_ms']=dict(median=statistics.median(latency),
                    p95=statistics.quantiles(latency,n=100,method='inclusive')[94] if len(latency)>1 else latency[0],
                    maximum=max(latency))
        result['arms'][arm]=out
    for name,left,right,credit in [
        ('external_vs_native','native_four','external_tf','external tokenwise early commitment, not TideKV'),
        ('ordinary_p4_vs_external','external_tf','external_tf_p4_ordinary','shared maintenance frequency/history policy'),
        ('tide_vs_ordinary_p4','external_tf_p4_ordinary','external_tf_p4_tide','versioned maintenance scheduling with different publication age; quality unresolved'),
        ('combined_vs_external','external_tf','external_tf_p4_tide','combined ordinary policy and TideKV; not all ROB'),
        ('combined_vs_native','native_four','external_tf_p4_tide','external method plus shared policy plus TideKV'),
        ('completed_evidence_ordinary','external_tf_p4_ordinary','external_tf_p4_ordinary_completed','verifier evidence freshness under ordinary maintenance'),
        ('completed_evidence_tide','external_tf_p4_tide','external_tf_p4_tide_completed','verifier evidence freshness under TideKV maintenance'),
        ('tide_vs_ordinary_completed','external_tf_p4_ordinary_completed','external_tf_p4_tide_completed','TideKV increment with both arms sharing recent completed-output evidence'),
        ('ordinary_completed_vs_external','external_tf','external_tf_p4_ordinary_completed','ordinary maintenance plus completed-output evidence, not a ROB-only contribution'),
        ('tide_completed_vs_external','external_tf','external_tf_p4_tide_completed','full combination vs independent external TF adaptation'),
        ('tide_completed_vs_native','native_four','external_tf_p4_tide_completed','all components vs native same-scene runtime')]:
        if left not in arms or right not in arms:
            continue
        pairs=[]
        for i in range(1,4):
            a=next((x for x in eligible if x['round']==i and x['arm']==left),None)
            b=next((x for x in eligible if x['round']==i and x['arm']==right),None)
            if a and b and a['service_fps']>0:
                pairs.append(dict(round=i,fps_change_percent=100*(b['service_fps']/a['service_fps']-1),
                    p95_change_percent=100*(b['release_gap_ms']['p95']/a['release_gap_ms']['p95']-1),
                    late_count_change=b['response_misses']-a['response_misses']))
        result['comparisons'][name]=dict(baseline=left,method=right,attribution=credit,pairs=pairs,
            interpretation='Descriptive pilot only; no paired equal-quality claim or statistical significance from3rounds.')
    result['all_timing_rounds_complete']=all(len(x['eligible_rounds'])==3 for x in result['arms'].values())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();state=json.loads(args.input.read_text());out=summarize(state,args.input)
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
