"""Finite two-scene qualification batch, followed by an independent CPU audit."""
import datetime, hashlib, json, os, shutil, signal, subprocess, traceback
from pathlib import Path

R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_immediate_70'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)

def main():
    B.mkdir(exist_ok=False)
    p=json.loads((D/'Matrix_Immediate_70_protocol.json').read_text())
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=R/'src/Matrix-Game-4',text=True).strip()==p['matrix_commit']
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=R/'src/Matrix-Game-4',text=True).strip()
    assert shutil.disk_usage(R).free>20*1024**3
    (B/'sources').mkdir();(B/'protocol.json').write_bytes((D/'Matrix_Immediate_70_protocol.json').read_bytes())
    for n,h in p['source_sha256'].items():
        assert sha(D/n)==h,n
        (B/'sources'/n).write_bytes((D/n).read_bytes())
    status=dict(status='running',pid=os.getpid(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],jobs=[])
    save(B/'status.json',status)
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1')
    child=None
    try:
        for ep in p['episodes']:
            scene=ep['scene'];out=B/scene
            cmd=[str(R/'.venv/bin/python'),'-u',str(D/'probe_matrix_immediate_70.py'),'--resources',str(R/'resources'),
                '--scene',scene,'--preset','rtx5080-sage','--steps','1000,500','--first-steps','1000,500','--out',str(out)]
            with (B/(scene+'.log')).open('x') as log:
                child=subprocess.Popen(cmd,cwd=D,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                status.update(active_scene=scene,child_pid=child.pid);save(B/'status.json',status)
                rc=child.wait(timeout=1200)
            child=None
            assert rc==0,(scene,rc)
            s=json.loads((out/'status.json').read_text());assert s['status']=='completed'
            status['jobs'].append(dict(scene=scene,status_sha256=sha(out/'status.json'),command=cmd));save(B/'status.json',status)
        # CPU-only raw record verification, with comparison to frozen67 native.
        checked=[]
        for ep in p['episodes']:
            out=B/ep['scene'];s=json.loads((out/'status.json').read_text())
            old=R/'runs/matrix_transfer_67'/ep['id']/'r-2_native_plain'
            reference=json.loads((old/'outputs.json').read_text())
            final_reference=json.loads((old/'final_state.json').read_text())
            assert len(s['runs'])==len(p['cells'])
            for r in s['runs']:
                folder=out/r['label']
                for n,h in r['files_sha256'].items(): assert sha(folder/n)==h
                assert json.loads((folder/'outputs.json').read_text())==reference
                assert json.loads((folder/'final_state.json').read_text())==final_reference
                attempts=json.loads((folder/'attempts.json').read_text())
                assert [a['index'] for a in attempts if not a['rejected']]==([] if r['label']=='native' else list(range(32,97)))
                assert all(a['callback_ns']<=a['external_callback_end_ns']<=a['returned_ns'] for a in attempts)
                checked.append(dict(scene=ep['scene'],**r))
        summary=dict(status='audited_complete',protocol_sha256=sha(B/'protocol.json'),runs=checked,
            total_rollouts=len(checked),total_published_chunks=97*len(checked),
            fixed_recoveries=sum(r['rejected_before_publication'] for r in checked),
            frozen67_reference_equal=True,quality_gate=False,performance_claim=False,
            scope='Exact immediate callback and full recorded state qualification. One actual input at a time; recovery before publication. No presented-frame or perceptual claim.')
        report=R/'reports/TideKV_Immediate_70';report.mkdir(exist_ok=False)
        save(report/'summary.json',summary)
        status.update(status='completed',child_pid=None,active_scene=None,summary_sha256=sha(report/'summary.json'),
            ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save(B/'status.json',status)
    except BaseException:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        status.update(status='failed',error=traceback.format_exc());save(B/'status.json',status);raise

if __name__=='__main__':main()
