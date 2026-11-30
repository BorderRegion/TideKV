from pathlib import Path
import argparse, hashlib, json
from statistics import mean

def audit(root):
    protocol=json.loads((root/'release_protocol.json').read_text())
    pairs=[]; checks=[]
    for scene in ['ancient-egypt','racing']:
        folder=root/scene
        status=json.loads((folder/'status.json').read_text())
        assert status['status']=='completed' and len(status['runs'])==11
        expected=protocol['orders'][scene+'_tidekv67_e11']
        assert expected==[[r['repeat'],r['arm'],bool(r['rejected_before_publication'])] for r in status['runs']]
        native=folder/'r-3_native'
        for r in status['runs']:
            run=folder/r['label']
            for field in ['outputs','final_state']:
                assert json.loads((run/(field+'.json')).read_text())==json.loads((native/(field+'.json')).read_text())
            assert r['callback_count']==97 and r['exact_outputs'] and r['exact_complete_state_after_retry']
            if r['repeat']>=0:
                assert r['captures_before']==r['captures_after'] and r['checkpoint_KV_payload_bytes']==0
            if r['repeat'] in (-2,-1):
                assert r['rejected_before_publication']==1
        checks.append(dict(scene=scene,output_blocks_per_run=97,runs=11,forced_rejections=2,reference='upstream native',status_sha256=hashlib.sha256((folder/'status.json').read_bytes()).hexdigest()))
        for i in range(4):
            a={r['arm']:r for r in status['runs'] if r['repeat']==i}
            pair=dict(scene=scene,repeat=i)
            for arm,r in a.items():
                pair[arm]=dict(ms=(r['ended_ns']-r['started_ns'])/57e6, journal_MiB=r['peak_journal_bytes']/2**20, allocated_MiB=r['peak_allocated']/2**20, reserved_MiB=r['peak_reserved']/2**20, pending_clean=r['pending_clean_publications'], captured_bytes=r['checkpoint_payload_bytes'])
            assert pair['live_eager']['captured_bytes']==pair['live_retire']['captured_bytes']
            pair['saving_ms']=pair['live_retire']['ms']-pair['live_eager']['ms']
            pairs.append(pair)
    out=dict(pairs=pairs,checks=checks,delta_mean=mean(p['saving_ms'] for p in pairs),delta_range=[min(p['saving_ms'] for p in pairs),max(p['saving_ms'] for p in pairs)],early_faster=sum(p['saving_ms']>0 for p in pairs))
    for arm in ('live_eager','live_retire'):
        out[arm]={k:mean(p[arm][k] for p in pairs) for k in ['ms','journal_MiB','allocated_MiB','reserved_MiB','pending_clean']}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);args=p.parse_args()
    print(json.dumps(audit(args.directory),indent=2))
