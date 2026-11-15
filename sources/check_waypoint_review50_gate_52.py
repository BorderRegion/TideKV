"""Prevent old-batch, missing, rejected, or altered labels from enabling GPU work."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from waypoint_review50_gate_52 import validate,read_review50,PACKAGE_ID,NAME


def main():
    source=b'SYNTHETIC TEST ONLY: four sides borderline; this is not user feedback.\n'
    base=dict(schema='waypoint_review50_acceptance/v1',package_id=PACKAGE_ID,status='resolved',
              source_kind='user_verbal_feedback',cases={c:dict(A='borderline',B='yes') for c in ['case01','case02']},
              source_records=[dict(path='synthetic.txt',sha256=hashlib.sha256(source).hexdigest())])
    assert validate(base)==base
    rejected=[]
    mutations=[('wrong_package',lambda d:d.update(package_id='review32')),
               ('unresolved',lambda d:d.update(status='pending')),
               ('inferred',lambda d:d.update(source_kind='automatic_estimate')),
               ('missing_case',lambda d:d['cases'].pop('case02')),
               ('rejected_side',lambda d:d['cases']['case01'].update(A='no')),
               ('unjudgeable_side',lambda d:d['cases']['case01'].update(A='unjudgeable')),
               ('unrated_side',lambda d:d['cases']['case01'].update(A=None)),
               ('missing_source',lambda d:d.update(source_records=[]))]
    for name,change in mutations:
        d=copy.deepcopy(base);change(d)
        try:validate(d)
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    with tempfile.TemporaryDirectory(prefix='review50-gate-test-') as td:
        p=Path(td)
        try:read_review50(p)
        except FileNotFoundError:rejected.append('no_file')
        else:raise AssertionError('Missing evidence allowed')
        (p/'synthetic.txt').write_bytes(source);(p/NAME).write_text(json.dumps(base))
        result=read_review50(p);assert result['acceptance']==base
        (p/'synthetic.txt').write_bytes(b'altered test')
        try:read_review50(p)
        except ValueError:rejected.append('altered_source')
        else:raise AssertionError('Altered evidence allowed')
    print(json.dumps(dict(status='passed_review50_gate52_CPU_contract',accepted='explicit_yes_or_borderline_without_numeric_Q',
                         rejected=rejected,synthetic_only=True,new_GPU_runs=0),indent=2))


if __name__=='__main__':main()
