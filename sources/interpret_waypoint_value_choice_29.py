"""Finite-action quality-feasible work comparison; never impute human labels."""
import argparse
import hashlib
import json
from pathlib import Path


RULES=('always_finish','always_stop','finish_if_current_mouse_nonzero','finish_if_current_mouse_zero')


def evaluate(cases):
    if any(c['acceptable'][a] not in (True,False) for c in cases for a in ('F','S')):
        return dict(status='unknown_pending_definite_within_batch_acceptability',oracle_gain=None)
    policies=[]
    for rule in RULES:
        choices=[]
        for c in cases:
            moving=c['context']=='mouse_plus12'
            finish=(rule=='always_finish' or rule=='finish_if_current_mouse_nonzero' and moving
                    or rule=='finish_if_current_mouse_zero' and not moving)
            choices.append('F' if finish else 'S')
        policies.append(dict(rule=rule,choices=choices,
            feasible=all(c['acceptable'][a] for c,a in zip(cases,choices)),
            total_clean_groups=sum(c['groups'][a] for c,a in zip(cases,choices))))
    impossible=[c['id'] for c in cases if not any(c['acceptable'].values())]
    if impossible:
        return dict(status='no_quality_feasible_action_for_some_contexts',contexts=impossible,
                    policies=policies,oracle_gain=None)
    choices=[min((a for a in ('F','S') if c['acceptable'][a]),key=lambda a:c['groups'][a]) for c in cases]
    cost=sum(c['groups'][a] for c,a in zip(cases,choices))
    feasible=[p for p in policies if p['feasible']]
    best=min((p['total_clean_groups'] for p in feasible),default=None)
    return dict(status='finite_diagnostic_comparison_complete',policies=policies,
        hindsight_choices=choices,hindsight_total_clean_groups=cost,
        best_simple_total_clean_groups=best,
        clean_groups_saved_over_best_simple=None if best is None else best-cost,
        finite_selection_headroom=(best is None or best>cost),
        interpretation='Finite contexts/actions only. Work units are not FPS or latency. Positive hindsight headroom requires a later causal-signal test; per-case choices are not a valid stitched continuous rollout.')


def fixture():
    return [dict(id=f'{ep}_{ctx}',context=ctx,groups=dict(F=32,S=30),acceptable=dict(F=True,S=True))
            for ep in [466,467] for ctx in ['neutral','mouse_plus12']]


def self_check():
    x=fixture();assert evaluate(x)['clean_groups_saved_over_best_simple']==0
    x=fixture()
    for c in x:c['acceptable']['S']=False
    assert evaluate(x)['clean_groups_saved_over_best_simple']==0
    x=fixture()
    for c in x:c['acceptable']['S']=c['context']=='neutral'
    assert evaluate(x)['clean_groups_saved_over_best_simple']==0
    x=fixture()
    for c in x:c['acceptable']['S']=c['id'].startswith('466')
    assert evaluate(x)['clean_groups_saved_over_best_simple']==4
    for c in x:c['acceptable']['F']=not c['acceptable']['S']
    assert evaluate(x)['finite_selection_headroom'] and evaluate(x)['best_simple_total_clean_groups'] is None
    x[0]['acceptable']['F']=None
    assert evaluate(x)['oracle_gain'] is None
    x=fixture();x[0]['acceptable']=dict(F=False,S=False)
    assert evaluate(x)['status']=='no_quality_feasible_action_for_some_contexts'
    return dict(status='passed_value29_policy_interpreter_selfcheck',synthetic_cases=7,
                actual_human_labels_used=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main(labels,root):
    public=json.loads((root/'review_packages/Waypoint_Value_Choice_Review_29/review_manifest.json').read_text())
    private=json.loads((root/'review_packages/Waypoint_Value_Choice_Review_29_private_mapping.json').read_text())
    raw=labels.read_bytes();data=json.loads(raw)
    assert data['schema']=='waypoint_value_choice_review_29/v1'
    assert data['package_id']==public['package_id']==private['package_id']
    expected={x['id'] for x in public['cases']}
    assert len(data['cases'])==4 and {x['id'] for x in data['cases']}==expected
    answers={x['id']:x['answers'] for x in data['cases']}
    measured=json.loads((root/'reports/Waypoint_Value_Choice_29/summary.json').read_text())
    costs={(c['episode'],c['context']):c['total_clean_groups'] for c in measured['comparisons']}
    cases=[]
    for p in private['cases']:
        obs=answers[p['id']];accepted={};scores={}
        for side,action in p['mapping'].items():
            accept=obs.get(side+'_accept','')
            assert accept in ('yes','no','borderline','unjudgeable','')
            accepted[action]=True if accept=='yes' else False if accept=='no' else None
            scores[action]={axis:obs.get(side+'_'+axis,'') for axis in ['visual','temporal','response']}
            assert all(v in ('1','2','3','4','5','unjudgeable','') for v in scores[action].values())
        cases.append(dict(id=p['id'],context=p['context'],groups=costs[(p['episode'],p['context'])],
                          acceptable=accepted,scores=scores))
    result=evaluate(cases)
    result.update(package_id=data['package_id'],labels_sha256=hashlib.sha256(raw).hexdigest(),
        primary_quality_rule='Explicit yes/no acceptability; borderline/unjudgeable/unrated remain unresolved. Raw axes and weights retained, no numericQ threshold fitted.',
        original_weights=data.get('weights'),cases=cases,reviewer_batches=1)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true')
    p.add_argument('--labels',type=Path);p.add_argument('--root',type=Path,default=Path('/home/ws/work/kv_video_exp'))
    a=p.parse_args()
    if a.self_check:print(json.dumps(self_check()))
    elif a.labels:main(a.labels,a.root)
    else:p.error('Choose --self-check or --labels; no actual labels are assumed.')
