"""Audit archived real-model cancellation results independently of the probe."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root):
    batch=json.loads((root/'status.json').read_text())
    assert batch['status']=='completed_predecode_cancellation_batch' and len(batch['jobs'])==2
    cases=[]
    for scene in ['00','01']:
        path=root/f'scene{scene}'/'status.json'
        data=json.loads(path.read_text())
        job=next(j for j in batch['jobs'] if j['label']==f'scene{scene}')
        assert job['returncode']==0 and job['status_path']==str(path)
        assert job['result_status']==data['status']=='completed_predecode_cancellation_correctness'
        assert data['compiler_options']==dict(recompile_limit=32,fail_on_recompile_limit_hit=True,suppress_errors=False)
        for name,digest in data['source_sha256'].items():assert sha(path.parent/'sources'/name)==digest
        assert job['script_sha256']==data['source_sha256']['probe_lingbot_predecode_cancel_01.py']
        runs=data['policy_runs'];assert len(runs)==6
        assert {(r['round'],r['policy']) for r in runs}=={(i,p) for i in range(3) for p in ['one_retain_p4','one_retain_p8']}
        for policy,period in [('one_retain_p4',4),('one_retain_p8',8)]:
            selected=sorted([r for r in runs if r['policy']==policy],key=lambda r:r['round'])
            ref=selected[0]
            for rnd,row in enumerate(selected):
                assert row['mode']==['ordinary','snapshot_commit','predecode_cancel'][rnd]
                assert not row['timing_eligible'] and row['decoder_calls']==48
                if rnd:assert row['newly_compiled_graphs']==0
                for key in ['rng_before','rng_after','control_events','final_cache_sha256']:assert row[key]==ref[key]
                assert [c['sha256'] for c in row['chunks']]==[c['sha256'] for c in ref['chunks']]
                assert [c['index'] for c in row['chunks']]==list(range(48))
                assert [c['frames'] for c in row['chunks']]==[1]+[4]*47
                positions=[]
                for i,p in enumerate(row['policy_rows']):
                    refresh=i<18 or (i-18)%period==0
                    if refresh:
                        if len(positions)==18:positions.pop(6)
                        positions.append(i)
                    assert p['index']==i and p['steps']==(4 if i<18 else 1)
                    assert p['kv_transition']==('clean' if refresh else 'retain_prior_clean_history')
                    assert p['committed_key_positions']==positions
                checks=row['checks'];aborts=row['abort_rows']
                assert len(checks)==len(aborts)==(7 if rnd==2 else 0)
                if rnd==2:
                    assert [c['index'] for c in checks]==[18,19,22,23,26,31,47]
                    for c,a in zip(checks,aborts,strict=True):
                        assert c['index']==a['index']
                        assert c['cache_before']==c['cache_after'] and len(c['cache_before'])==64
                        assert c['private_rng_restored'] and c['different_conditioning_rejected']
                        assert c['decoder_calls_during_rejected_attempt']==0
                        assert a['decoder_skipped'] and not a['finalized'] and a['private_rng_restored']
                        assert a['would_refresh']==((a['index']-18)%period==0)
                        assert a['saved_bytes']>0
            cases.append(dict(scene=scene,policy=policy,rollouts=3,frames=567,
                full_cache_rng_output_history_exact=True,forced_cancellations=7,status_sha256=sha(path)))
    return dict(status='passed_independent_predecode_cancellation_audit',cases=cases,
        batch_status_sha256=sha(root/'status.json'),auditor_sha256=sha(Path(__file__)),goal_complete=False,
        limits=['Within persistent model exact-state recovery, not independently calibrated Q.',
                'Forced stale-conditioning faults are not online input scheduling or performance evidence.',
                'Single candidate, no multi-slot out-of-order throughput evidence.'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    d=audit(a.root);assert not a.output.exists();a.output.write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps(d))
