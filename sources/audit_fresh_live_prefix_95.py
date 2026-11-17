"""Find identical recorded prefixes before online timing changes subsequent work."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def control(c):
    i=c['input']
    return None if i is None else dict(input_id=i['input_id'],yaw_radians=i['yaw_radians'])


def chunk_signature(c):
    return dict(index=c['index'],sha256=c['sha256'],policy=c['policy'],input=control(c))


def attempt_signature(a):
    return dict(index=a['index'],attempt=a['attempt'],rejected=a['rejected'],policy=a['policy'],input=control(a))


def audit(x):
    assert x['status']=='completed_fresh_live' and x['protected_warmup_qualification_passed']
    pairs=[];prefixes=[]
    for rnd in range(1,len(x['protocol']['round_orders'])):
        row=next(r for r in x['runs'] if r['round']==rnd and r['arm']=='row_cancel')
        tide=next(r for r in x['runs'] if r['round']==rnd and r['arm']=='tide_cancel')
        assert row['timing_eligible'] and tide['timing_eligible'] and row['rng_before']==tide['rng_before']
        assert row['window_new_torch_graphs']==tide['window_new_torch_graphs']==0
        assert row['window_new_triton_kernels']==tide['window_new_triton_kernels']==0
        accepted=[]
        for a,b in zip(row['chunks'],tide['chunks']):
            if chunk_signature(a)!=chunk_signature(b):break
            aa=[attempt_signature(v) for v in row['attempts'] if v['index']==a['index']]
            bb=[attempt_signature(v) for v in tide['attempts'] if v['index']==b['index']]
            if aa!=bb:break
            accepted.append(chunk_signature(a))
        assert accepted
        last=accepted[-1]['index']
        prefixes.append(dict(round=rnd,last_common_index=last,accepted_prefix_sha256=hashlib.sha256(json.dumps(accepted,sort_keys=True).encode()).hexdigest()))
        # Enumerate every rejected chunk inside the structural common prefix.
        indices=sorted({a['index'] for a in row['attempts'] if a['rejected'] and a['index']<=last})
        for index in indices:
            pair=dict(round=rnd,index=index)
            for name,r in [('row',row),('tide',tide)]:
                current=next(c for c in r['chunks'] if c['index']==index)
                following=next(c for c in r['chunks'] if c['index']==index+1)
                attempts=[a for a in r['attempts'] if a['index']==index]
                response=next(a for a in r['responses'] if a['input_id']==current['input']['input_id'])
                assert response['first_block']==index
                part=dict(complete_chunk_cycle_ms=(following['started_ns']-current['started_ns'])/1e6,
                          arrival_to_CPUready_ms=(current['cpu_ready_ns']-current['input']['arrived_ns'])/1e6,
                          arrival_to_recorded_release_ms=(current['released_ns']-current['input']['arrived_ns'])/1e6,
                          post_CPUready_to_release_ms=(current['released_ns']-current['cpu_ready_ns'])/1e6,
                          attempts=len(attempts),rejected_attempts=sum(a['rejected'] for a in attempts),
                          actual_model_calls=sum(sum(v>0 for v in a['policy']['active_tokens']) for a in attempts),
                          accepted_RGB_sha256=current['sha256'],input=control(current))
                for component in ['input','snapshot','generation','copy_wait','recovery','maintenance']:
                    part[component+'_stream_total_ms']=sum(a['stream_interval_ms'].get(component,0.) for a in attempts)
                pair[name]=part
            a,b=pair['row'],pair['tide']
            assert all(a[k]==b[k] for k in ['attempts','rejected_attempts','actual_model_calls','accepted_RGB_sha256','input'])
            pair.update(saved_chunk_cycle_ms=a['complete_chunk_cycle_ms']-b['complete_chunk_cycle_ms'],
                        chunk_time_change_pct=(b['complete_chunk_cycle_ms']/a['complete_chunk_cycle_ms']-1)*100,
                        saved_recorded_response_ms=a['arrival_to_recorded_release_ms']-b['arrival_to_recorded_release_ms'])
            pairs.append(pair)
    assert pairs
    return dict(schema='external95_structural_live_prefix_audit/v1',status='completed',selection='All rejected chunks in the longest matching recorded prefix of each same-round row_cancel/tide_cancel pair; selected by input/output/policy records, not timing gains.',
                scope='Same initial RNG, accepted RGB hashes, input sequence, active/executed-token counts and rejection decisions. Full intermediate KV and rejected RGB were not recorded in R42; full-state recovery qualification is separately R41. Technical repeats of one input schedule, not independent workloads.',
                endpoint='Chunk start through next start includes final clean completion; recorded release is after clean enqueue. CPU-ready timing is separately measured and is not the recorded publication endpoint.',
                source_protocol_sha256=x['protocol_sha256'],prefixes=prefixes,pairs=pairs,
                median_saved_chunk_cycle_ms=statistics.median(p['saved_chunk_cycle_ms'] for p in pairs),
                median_chunk_time_change_pct=statistics.median(p['chunk_time_change_pct'] for p in pairs),
                median_saved_recorded_response_ms=statistics.median(p['saved_recorded_response_ms'] for p in pairs),
                quality_accepted=False,new_GPU_experiments=0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();raw=args.source.read_bytes();result=audit(json.loads(raw))
    result.update(raw_source=str(args.source),raw_source_sha256=hashlib.sha256(raw).hexdigest(),
                  analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    assert not args.output.exists();args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
