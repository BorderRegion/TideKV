"""Explain deadline outcomes using recorded decisions; no new model execution."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics


def audit(x):
    assert x['status']=='completed_deadline_live'
    budget=x['protocol']['response_budget_ms']
    rows=[]
    for r in x['runs']:
        if not r['timing_eligible'] or r['arm'] not in {'row_deadline','tide_deadline'}:
            continue
        live=[c for c in r['chunks'] if c['input'] is not None]
        outcomes=[]
        for e in r['input_events'][1:]:
            matching=[c for c in live if c['input']['input_id']==e['input_id']]
            first=min(matching,key=lambda c:c['released_ns']) if matching else None
            latency=(first['released_ns']-e['arrived_ns'])/1e6 if first else None
            decisions=[dict(index=a['index'],attempt=a['attempt'],decision=a['decision'])
                       for a in r['attempts']
                       if a['observed_latest_input']['input_id']==e['input_id']
                       and a['input']['input_id']!=e['input_id']
                       and (first is None or a['decision_observed_ns']<=first['released_ns'])]
            outcomes.append(dict(input_id=e['input_id'],response_ms=latency,
                                 on_time=latency is not None and latency<=budget,
                                 decisions=decisions))
        assert sum(not o['on_time'] for o in outcomes)==r['response_misses']
        rows.append(dict(round=r['round'],arm=r['arm'],outcomes=outcomes))
    summaries={}
    for arm in ['row_deadline','tide_deadline']:
        outcomes=[o for r in rows if r['arm']==arm for o in r['outcomes']]
        misses=[o for o in outcomes if not o['on_time']]
        reasons=Counter(d['decision']['reason'] for o in misses for d in o['decisions'])
        rescue_errors=[]
        for o in outcomes:
            for d in o['decisions']:
                if d['decision']['reason']=='retry_predicted_to_rescue_deadline':
                    rescue_errors.append(o['response_ms']-d['decision']['predicted_retry_response_ms'])
        summaries[arm]=dict(events=len(outcomes),misses=len(misses),
            missed_input_decision_reasons=dict(reasons),
            rescue_prediction_errors_ms=rescue_errors,
            rescue_prediction_error_median_ms=statistics.median(rescue_errors) if rescue_errors else None,
            rescue_prediction_error_min_ms=min(rescue_errors) if rescue_errors else None,
            rescue_prediction_error_max_ms=max(rescue_errors) if rescue_errors else None)
    return dict(schema='external95_deadline_outcomes/v1',arms=summaries,rows=rows,
        interpretation='Observed controller choices and outcomes only. A predicted infeasible retry is not an executed counterfactual. One fixed schedule, three technical repetitions; no guarantee of zero future misses.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();raw=a.source.read_bytes();result=audit(json.loads(raw))
    result.update(source=str(a.source),source_sha256=hashlib.sha256(raw).hexdigest(),
                  analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    assert not a.output.exists();a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['arms'],indent=2))
