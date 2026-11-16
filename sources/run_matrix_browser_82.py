"""Eight frozen final77 native browser integration trials; no adaptive repeat or tuning."""
import datetime, hashlib, json, os, signal, subprocess, sys, time, traceback, urllib.request
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_browser_82'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def stop(p):
    if p is None or p.poll() is not None:return
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=20)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()

def main():
    B.mkdir(exist_ok=False)
    p=json.loads((D/'Matrix_Browser_82_protocol.json').read_text())
    gate=json.loads((R/'reports/TideKV_Transfer_81/summary.json').read_text())
    assert gate['status']=='completed_independent_audit' and gate['retained_rollouts']==56 and gate['all_outputs_and_final_states_exact']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    (B/'protocol.json').write_bytes((D/'Matrix_Browser_82_protocol.json').read_bytes())
    (B/'sources').mkdir()
    for n,h in p['source_sha256'].items():
        assert sha(D/n)==h,n
        (B/'sources'/n).write_bytes((D/n).read_bytes())
    save(B/'actions.json',p['actions'])
    status=dict(status='running',pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed=[])
    save(B/'status.json',status)
    server=browser=monitor=None
    try:
        for t in p['trials']:
            root=B/t['id'];root.mkdir()
            if 'reuse_root' in t:
                from analyze_matrix_browser_82 import analyze
                validation=analyze(t);save(root/'validation.json',validation)
                status['completed'].append(dict(id=t['id'],reused=True,validation_sha256=sha(root/'validation.json')));save(B/'status.json',status)
                continue
            for n,h in p['source_sha256'].items():assert sha(D/n)==h,n
            env=os.environ.copy();env.update(STUDIO_WEBRTC_PYTHON=str(R/'native/bin/python'),LD_LIBRARY_PATH=str(R/'native/lib'),
                HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',STUDIO_WEBRTC_FRAME_PACING='burst',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',
                STUDIO_MEDIA_MAXRATE_KBPS='2500',KV_MODEL_SEED='42',TIDEKV_ARM=t['arm'],TIDEKV_AUDIT=str(root/'adapter'))
            for k in ['KV_STAGE_TRACE','KV_INPUT_TRACE','KV_VISUAL_TRACE','KV_DISPLAY_QUEUE_FILE','KV_ONLINE_MODE']:env.pop(k,None)
            cmd=[sys.executable,str(D/'serve_matrix_live_82.py'),'--resources',str(R/'resources'),'--scene','racing',
                '--preset','rtx5080-sage','--steps','1000,500','--first-steps','1000,500','--fps','60','--runtime',str(root/'server')]
            save(root/'launch.json',dict(t,command=cmd,protocol_sha256=sha(B/'protocol.json'),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            with (root/'server.log').open('x') as log,(root/'browser.log').open('x') as blog,(root/'gpu.csv').open('x') as glog:
                monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm','--format=csv,noheader,nounits','--loop=1'],stdout=glog,stderr=subprocess.STDOUT,start_new_session=True)
                server=subprocess.Popen(cmd,cwd=R/'src/Matrix-Game-4',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                browser=subprocess.Popen([str(R/'.browser/bin/python'),str(D/'browser_quality_record.py'),'--duration','90',
                    '--actions',str(B/'actions.json'),'--out',str(root/'browser')],env=env,stdout=blog,stderr=subprocess.STDOUT,start_new_session=True)
                status.update(active=t['id'],server_pid=server.pid,browser_pid=browser.pid);save(B/'status.json',status)
                assert browser.wait(timeout=360)==0,'Browser failed: '+t['id']
                browser=None
                deadline=time.monotonic()+30
                while True:
                    with urllib.request.urlopen('http://127.0.0.1:8025/api/status',timeout=3) as response:closing=json.load(response)
                    if closing['active'] is None:break
                    assert time.monotonic()<deadline,'Session did not close'
                    time.sleep(.25)
                stop(server);server=None;stop(monitor);monitor=None
            # Fail immediately on invalid publication/clock/capture/stream semantics.
            from analyze_matrix_browser_82 import analyze
            validation=analyze(t);save(root/'validation.json',validation)
            status['completed'].append(dict(id=t['id'],validation_sha256=sha(root/'validation.json')));save(B/'status.json',status)
        subprocess.run([sys.executable,str(D/'analyze_matrix_browser_82.py')],cwd=D,check=True)
        status.update(status='completed',active=None,server_pid=None,browser_pid=None,
            summary_sha256=sha(R/'reports/TideKV_Browser_82/summary.json'),ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        save(B/'status.json',status)
    except BaseException:
        stop(browser);stop(server);stop(monitor)
        status.update(status='failed',error=traceback.format_exc());save(B/'status.json',status);raise

if __name__=='__main__':main()
