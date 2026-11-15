"""Accept review50 text transcriptions or exports without inventing numeric Q."""
import hashlib
import json
from pathlib import Path

PACKAGE_ID='9ab601c553103b6fac913ee6c67c35a2943ec0bdcac06198335d91e9d18105bd'
NAME='Waypoint_Review_50_Acceptance_52.json'


def validate(value):
    if value.get('schema')!='waypoint_review50_acceptance/v1' or value.get('package_id')!=PACKAGE_ID:
        raise ValueError('Acceptance must refer to the delivered review50 package')
    if value.get('status')!='resolved' or value.get('source_kind') not in ('user_verbal_feedback','user_export'):
        raise ValueError('Actual user feedback is required; no inferred acceptance')
    cases=value.get('cases',{})
    if set(cases)!={'case01','case02'}:
        raise ValueError('Both review50 cases must be resolved')
    for case in cases.values():
        if set(case)!={'A','B'} or any(v not in ('yes','borderline') for v in case.values()):
            raise ValueError('Both sides must meet the explicitly recorded acceptance level')
    sources=value.get('source_records',[])
    if not sources or any(not x.get('path') or len(x.get('sha256',''))!=64 for x in sources):
        raise ValueError('Feedback provenance is missing')
    return value


def read_review50(directory):
    directory=Path(directory);path=directory/NAME
    if not path.is_file():
        raise FileNotFoundError('Review50 acceptance is still pending; do not launch replication52')
    raw=path.read_bytes();value=validate(json.loads(raw))
    for source in value['source_records']:
        p=Path(source['path'])
        if not p.is_absolute():p=directory/p
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=source['sha256']:
            raise ValueError('Feedback provenance does not match its archived source')
    return dict(acceptance=value,acceptance_sha256=hashlib.sha256(raw).hexdigest())
