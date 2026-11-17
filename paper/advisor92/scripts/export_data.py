"""Export only frozen, small evidence; never launch an experiment."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE_COMMIT = '94469e24ca6b2e622385408c0cd5d54b7432daeb'
def source_bytes(name):
    return subprocess.check_output(['git', 'show', SOURCE_COMMIT+':'+name], cwd=ROOT)
OUT = Path(__file__).resolve().parents[1] / 'data'
OUT.mkdir(exist_ok=True)
sources = [
    'paper/submission/data/derived.json',
    'paper/submission/data/service_runs.csv',
    'paper/submission/data/waypoint_timing.csv',
    'paper/submission/data/waypoint_memory.csv',
    'paper/submission/data/browser_runs.csv',
    'paper/submission/data/quality21.csv',
    'evidence/TideKV_Contribution_91_analysis.json',
    'evidence/TideKV_Contribution_91_backup_search.json',
    'evidence/TideKV_Related_Work_89.json',
    'evidence/Lingbot_Shared_Prefix_01_summary.json',
    'evidence/Waypoint_Review_31_Resolved_01_summary.json',
    'evidence/Waypoint_Review_29_Verbal_01_summary.json',
    'evidence/Waypoint_Review_21_Verbal_01_summary.json',
    'evidence/TideKV_Dependency_02_summary.json',
    'evidence/Lingbot_Cancel_Irregular_Analysis_01.json',
    'sources/Lingbot_Cancel_Irregular_Protocol_01.json',
    'evidence/TideKV_History_93_audit.json',
    'evidence/Waypoint_Last_Reader_55_summary.json',
    'BEST_EVIDENCE_LEDGER.txt',
]
manifest = {}
for name in sources:
    data = source_bytes(name)
    manifest[name] = hashlib.sha256(data).hexdigest()
    if name.endswith('.csv'):
        (OUT / Path(name).name).write_bytes(data)
d = json.loads(source_bytes(sources[0]))
a = json.loads(source_bytes('evidence/TideKV_Contribution_91_analysis.json'))
payload = dict(derived=d, contribution=a,
              lingbot_shared=json.loads(source_bytes('evidence/Lingbot_Shared_Prefix_01_summary.json')),
              lingbot_cancel=json.loads(source_bytes('evidence/Lingbot_Cancel_Irregular_Analysis_01.json')),
              history_audit=json.loads(source_bytes('evidence/TideKV_History_93_audit.json')),
              audit=json.loads(source_bytes('evidence/TideKV_Contribution_91_backup_search.json')),
              references=json.loads(source_bytes('evidence/TideKV_Related_Work_89.json')))
(OUT / 'report_data.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
(OUT / 'provenance.json').write_text(json.dumps(dict(source_commit=SOURCE_COMMIT,source_sha256=manifest,
    note='Frozen experiments; technical repeats are not independent trajectories. No new labels.'),
    ensure_ascii=False, indent=2)+'\n')
assert len(d['service_runs']) == 72
assert len(d['waypoint_timing']) == 16
assert a['matrix81']['contrasts'][0]['pairs'] == 12
assert payload['audit']['exhaustive_subset_checks'] == 2584
print('Exported 72 service runs, 16 timing windows, 8 visits and finite CPU audit.')
