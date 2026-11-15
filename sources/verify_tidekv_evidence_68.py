"""Audit the assembled archive and its actual108 run records, without CUDA."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from analyze_matrix_borrowed_tail_58 import audit_run


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--package',type=Path,required=True)
    args=parser.parse_args();O=args.package
    receipt=read(O/'receipt.json');manifest=read(O/'manifest.json')
    assert sha(O/'manifest.json')==receipt['manifest_sha256']
    for name,item in manifest.items():
        p=O/name
        assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],name
    for item in read(O/'SOURCE_INDEX.json'):
        p=Path(item['remote_source']);assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256']
    for item in read(O/'RAW_RECORD_INDEX.json'):
        p=Path(item['path']);assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256']
    R=Path('/home/ws/work/kv_video_exp');B=R/'runs/matrix_transfer_67'
    batch=read(B/'status.json');assert batch['status']=='completed_transfer67_batch'
    p=read(B/'protocol.json');count=0
    for ep in p['episodes']:
        folder=B/ep['id'];s=read(folder/'status.json')
        job=next(x for x in batch['jobs'] if x['id']==ep['id'])
        assert sha(folder/'status.json')==job['status_sha256']
        reference=folder/'r-2_native_plain'
        outputs=read(reference/'outputs.json');state=read(reference/'final_state.json')
        for run in s['runs']:
            audit_run(folder,run,p,outputs,state);count+=1
    assert count==108==receipt['run_records']
    rows=list(csv.DictReader((O/'runs_67.csv').open()))
    assert len(rows)==108 and len({r['run_id'] for r in rows})==108
    pairs=list(csv.DictReader((O/'paired_episodes_67.csv').open()))
    assert len(pairs)==24 and len({r['episode'] for r in pairs})==6
    # Independently reconstruct gains from integer host-duration endpoints,
    # not the auditor's saved FPS or its stored per-episode log ratios.
    timings={}
    for row in rows:
        key=(row['episode_id'],int(row['repeat']),row['method'],row['arm'])
        timings[key]=int(row['ended_ns'])-int(row['started_ns'])
        assert timings[key]>0
    contrasts={name:(tuple(left),tuple(right)) for name,left,right in p['contrasts']}
    for row in pairs:
        left,right=contrasts[row['comparison']]
        gains=[100*(timings[(row['episode'],r,*right)]/timings[(row['episode'],r,*left)]-1)
               for r in range(3)]
        assert all(abs(a-b)<1e-10 for a,b in zip(gains,json.loads(row['technical_paired_percent'])))
        assert abs(statistics.median(gains)-float(row['episode_median_gain_percent']))<1e-10
        assert abs(math.log1p(statistics.median(gains)/100)-float(row['episode_median_log_ratio']))<1e-12
    assert read(O/'HISTORICAL_RESPONSE_INDEX.json')['current_response_rows_created']==0
    print(json.dumps(dict(status='passed_package_and_actual_run_audit',files=len(manifest),
                          raw_index_records=receipt['raw_index_records'],actual_runs=count,
                          independent_integer_time_contrasts=24,CUDA_initialized=False)))


if __name__=='__main__':main()
