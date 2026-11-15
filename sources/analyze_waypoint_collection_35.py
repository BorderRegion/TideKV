"""Independent CPU audit of the bounded collection-contract comparison."""
import hashlib
import json
from pathlib import Path

R = Path('/home/ws/work/kv_video_exp')
B = R/'runs/waypoint_collection_35_r1'
OUT = R/'reports/Waypoint_Collection_35_r1'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def comparable(record):
    return {k:record[k] for k in ['rows','final_state_signature','events']}


def main():
    assert not OUT.exists()
    status=json.loads((B/'status.json').read_text())
    assert status['status']=='completed_collection35' and status['sampler_pid'] is None
    assert not Path('/proc',str(status['pid'])).exists()
    pp=B/'sources/Waypoint_Collection_35_r1_protocol.json'
    protocol=json.loads(pp.read_text())
    assert protocol['budget']['total_generated_blocks']==status['total_generated_blocks']==156
    assert len(status['runs'])==len(protocol['windows'])==6
    manifest=[dict(path=str(p),sha256=sha(p)) for p in [pp,B/'status.json',B/'comparison.json']]
    for name,h in protocol['sources'].items():
        p=B/'sources'/name;assert sha(p)==h;manifest.append(dict(path=str(p),sha256=h))
    records=[]
    for spec in protocol['windows']:
        p=B/f"run{spec['ordinal']}.json";x=json.loads(p.read_text())
        assert all(x[k]==v for k,v in spec.items()) and x['protocol_sha256']==sha(pp)
        assert x['new_graphs']==0 and x['tasks_drained']
        assert [r['index'] for r in x['rows']]==list(range(164,180))
        assert sum(r['maintenance']['clean_units'] for r in x['rows'])==8
        if x['arm']=='native_P8':assert not x['events']
        else:
            assert [(r['parent'],r['part'],r['at']) for r in x['events']]==[(p,k,p+k) for p in [168,176] for k in range(4)]
        assert not any(v['noise_sha256'] for v in x['bridges'].values())
        records.append(x);manifest.append(dict(path=str(p),sha256=sha(p)))
    assert len({x['prefix_state_sha256'] for x in records})==1
    assert comparable(records[1])==comparable(records[5])
    assert comparable(records[2])==comparable(records[4])
    comparisons=[]
    for a,b in [(0,3),(1,2)]:
        x,y=records[a],records[b]
        comparisons.append(dict(arm=x['arm'],first_contract=x['capture_mode'],second_contract=y['capture_mode'],
            mismatched_indices={key:[r['index'] for r,s in zip(x['rows'],y['rows'],strict=True) if r[key]!=s[key]]
                for key in ['rgb_sha256','latent_sha256','noise_sha256']},
            final_state_exact=x['final_state_signature']==y['final_state_signature'],events_exact=x['events']==y['events']))
    generated=json.loads((B/'comparison.json').read_text())
    assert comparisons==generated['comparisons']
    result=dict(status='completed_collection35r1_CPU_audit',comparisons=comparisons,
        same_contract_repeats_exact=True,windows=6,compared_generated_blocks=96,
        total_generated_blocks=156,new_graphs_after_warmup=0,all_tasks_drained=True,
        common_prefix=True,performance_trial=False,human_quality_inferred=False,
        bridges=generated['bridges'],prior_failed_attempt_retained=True,
        interpretation='Compare two collection contracts within one process after sameprefix restoration. Equality here does not establish crossprocess determinism or transfer humanlabels to different outputs.')
    OUT.mkdir()
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (OUT/'manifest.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
