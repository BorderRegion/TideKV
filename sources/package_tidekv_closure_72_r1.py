"""Small verified addendum to evidence68; raw runtime media remains in place."""
import datetime,hashlib,json
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp');D=R/'research';O=R/'deliverables/TideKV_Closure_72_r1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def main():
    p=read(D/'TideKV_Closure_72_r1_package_protocol.json')
    for n,h in p['files_sha256'].items():assert sha(D/n)==h,n
    assert read(R/'reports/TideKV_Browser_71_postprocess/status.json')['status']=='completed'
    assert read(D/'TideKV_Current_Results_12.json')['sources_sha256']['TideKV_Reflection_15.txt']==sha(D/'TideKV_Reflection_15.txt')
    O.mkdir(exist_ok=False);(O/'sources').mkdir();(O/'evidence').mkdir()
    (O/'protocol.json').write_bytes((D/'TideKV_Closure_72_r1_package_protocol.json').read_bytes())
    for n in p['files_sha256']:
        folder='sources' if n.endswith('.py') or n.endswith('_protocol.json') else 'evidence'
        (O/folder/n).write_bytes((D/n).read_bytes())
    raw=[]
    seventy=read(R/'reports/TideKV_Immediate_70/summary.json')
    for run in seventy['runs']:
        folder=R/'runs/matrix_immediate_70'/run['scene']/run['label']
        for name,h in run['files_sha256'].items():
            f=folder/name;assert sha(f)==h
            raw.append(dict(path=str(f.relative_to(R)),sha256=h,bytes=f.stat().st_size))
    seventyone=read(R/'reports/TideKV_Browser_71_r1/summary.json')
    for run in seventyone['runs']:
        root=Path(run['reuse_root']) if 'reuse_root' in run else R/'runs/matrix_browser_71_r1'/run['id']
        expected={'browser/raw.json':run['raw_sha256'],'adapter/attempts.json':run['attempts_sha256'],
            'server/session-'+run['audit']['session_id']+'.json':run['session_sha256']}
        for name in list(expected)+['adapter/audit.json','gpu.csv','launch.json','server.log','browser.log']:
            f=root/name;h=sha(f)
            if name in expected:assert h==expected[name]
            raw.append(dict(path=str(f.relative_to(R)),sha256=h,bytes=f.stat().st_size))
    write(O/'raw_index.json',raw)
    text='''TideKV current finite experiment series: NARROW_GO

Start with evidence/TideKV_Reflection_15.txt and TideKV_Closure_72_r1_summary.json.
Current result table: evidence/TideKV_Current_Results_12.txt.
Base evidence package remains ../TideKV_Evidence_68 (manifest SHA recorded in protocol).

This addendum contains latest actual native-browser endpoint results, exact
immediate-publication qualification, input-parser failure and corrected lineage,
resource accounting, source/protocol snapshots and scientific stop decisions.
No model, native input array, RGB tensor, browser raw telemetry or video is copied.
raw_index.json points to retained files beneath /home/ws/work/kv_video_exp.

Six unique native71 trials, not seven: r1 reuses the successful first runtime
whose original analyzer failed. The remaining five run once in the frozen order.
The model path is unchanged by parser repair. All36 actual key changes map to
conditioned-frame sequence evidence; visual first-correct-response is unlabelled.

Reproduction on the original host uses the source snapshots and protocol files.
Heavy dependencies, frozen67 native inputs and model assets remain on that host.
Do not run a new batch over existing output directories; preserve originals.
Read the three frozen run controllers for exact CLI/environment and input paths:
run_matrix_immediate_70.py, run_matrix_browser_71.py, run_matrix_browser_71_r1.py.
The r1 parser is analyze_matrix_browser_71_r1.py; original failure is retained.

Native60 full two-step joint realtime workpoint: NO_GO in measured configuration.
Exact version lifecycle/recovery/cost mechanism: NARROW_GO with existing evidence.
Semantic first-correct-image latency and a successful online Q predictor are not
claimed; narrow scientific completion is not a completed general product.
'''
    (O/'README.txt').write_text(text)
    entries=[dict(path=str(f.relative_to(O)),bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(O.rglob('*')) if f.is_file()]
    write(O/'manifest.json',dict(schema='tidekv_closure72_manifest/v1',files=entries))
    for x in entries:assert (O/x['path']).stat().st_size==x['bytes'] and sha(O/x['path'])==x['sha256']
    receipt=dict(status='created_and_hash_verified',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),root=str(O),
        files=len(entries),bytes=sum(x['bytes'] for x in entries),raw_indexes=len(raw),raw_bytes_copied=0,
        manifest_sha256=sha(O/'manifest.json'),base_manifest_sha256=p['base68_manifest_sha256'],
        protocol_sha256=sha(D/'TideKV_Closure_72_r1_package_protocol.json'))
    write(R/'reports/TideKV_Browser_71_r1/closure72_r1_package_receipt.json',receipt)
    print(json.dumps(receipt))

if __name__=='__main__':main()
