"""Compare commanded inputs and actual published camera paths across scenes."""
import argparse
from collections import Counter
from hashlib import sha256
import itertools
import json
from pathlib import Path
from lingbot_grid97_protocol import SCENES,MOTIONS,TIMES,advance

def audit(root,out):
    records={}
    distance={}
    for f in sorted(root.glob('scene*/formal_*.json')):
        r=json.loads(f.read_text())
        cmd=MOTIONS[r['motion']]
        parent=(0.,0.,0.)
        pose_rows=[]
        path_length=0.
        for c in r['chunks']:
            if c['index']<18:
                assert tuple(c['pose_end'])==parent
                continue
            event_id=c['input']['input_id']
            n=c['frames']
            parent,matrices=advance(parent,cmd[event_id],n)
            assert tuple(c['pose_end'])==parent
            pose_rows.append((parent,n))
            path_length+=abs(cmd[event_id][0])*n
        key=(r['scene'],r['motion'],r['timing'],r['arm'],r['repeat'])
        records[key]=pose_rows
        distance[key]=path_length
    report=[]
    for motion,timing,arm in itertools.product(MOTIONS,TIMES,('ordinary','observe','row','tide')):
        rows=[records.get((s,motion,timing,arm,k)) for k in (1,2,3) for s in SCENES]
        if not all(rows):continue
        exact_triples=0
        for k in range(3):
            exact_triples+=int(rows[3*k]==rows[3*k+1]==rows[3*k+2])
        path_keys={s:Counter(sha256(json.dumps(records[s,motion,timing,arm,k]).encode()).hexdigest()
                             for k in (1,2,3)) for s in SCENES}
        common=set.intersection(*(set(v) for v in path_keys.values()))
        ds=[distance[s,motion,timing,arm,k] for s in SCENES for k in (1,2,3)]
        report.append(dict(motion=motion,timing=timing,arm=arm,
                           matched_all_scenes_same_repeat=exact_triples,
                           distinct_published_paths_shared_by_all_scenes=len(common),
                           min_path_length=min(ds),max_path_length=max(ds)))
    qualifications={}
    for arm in ('native','row','tide'):
        files=[root/f'scene{s}/qualification_{arm}.json' for s in SCENES]
        if all(f.exists() for f in files):
            paths=[[c['pose_end'] for c in json.loads(f.read_text())['chunks']] for f in files]
            qualifications[arm]=paths[0]==paths[1]==paths[2]
            assert qualifications[arm]
    out.write_text(json.dumps(dict(runs=len(records),shared_forced_geometry=qualifications,live_geometry=report),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();audit(a.root,a.out)
