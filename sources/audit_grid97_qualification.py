"""Independently verify saved qualification outcomes across scenes without model weights."""
import argparse
import hashlib
import json
from pathlib import Path
from lingbot_grid97_protocol import SCENES

def check(root,output):
    scenes={}
    for scene in SCENES:
        saved={}
        signatures={}
        attempts={}
        for arm in ('native','row','tide'):
            path=root/f'scene{scene}'/f'qualification_{arm}.json'
            data=path.read_bytes()
            r=json.loads(data)
            assert r['qualification'] and r['scene']==scene and r['arm']==arm
            assert {int(x) for x in r['cache_hash']}=={18,19,23,25}
            assert len(r['chunks'])==26
            saved[arm]=dict(raw_sha256=hashlib.sha256(data).hexdigest(),
                rgb=len(r['chunks']),physical=r['cache_hash'],initial_rng=r['initial_rng'],final_rng=r['final_rng'])
            signatures[arm]=([c['sha256'] for c in r['chunks']],[c['pose_end'] for c in r['chunks']],
                             r['initial_rng'],r['final_rng'],r['cache_hash'])
            attempts[arm]=[a['index'] for a in r['attempts'] if a['cancelled']]
            if arm in ('row','tide'):
                for a in r['attempts']:
                    if a['cancelled']:assert a['command']==[.07,.11]
        assert signatures['native']==signatures['row']==signatures['tide']
        assert attempts==dict(native=[],row=[18,19,22,23],tide=[18,19,22,23])
        scenes[scene]=dict(exact=True,aborted_by_arm=attempts,reference_artifacts=saved)
    output.write_text(json.dumps(dict(scenes=scenes,output_chunks_per_arm=26,physical_state_checks_per_arm=4,
                                    forced_rejections_total=24),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();check(a.root,a.out)
