"""Finite source-frozen77 transfer bridge; reuse all input arrays on this host."""
import datetime,hashlib,json,os,shutil,signal,subprocess,time,traceback
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_transfer_81'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def main():
 B.mkdir(exist_ok=False)
 p=json.loads((D/'Matrix_Transfer_81_protocol.json').read_text())
 frozen=json.loads((D/'Matrix_Transfer_81_sources.json').read_text())
 assert shutil.disk_usage(R).free>20*1024**3
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=R/'src/Matrix-Game-4',text=True).strip()
 (B/'sources').mkdir()
 for n,h in frozen.items():
  assert sha(D/n)==h,n
  (B/'sources'/n).write_bytes((D/n).read_bytes())
 for n in ('protocol','sources'):(B/(n+'.json')).write_bytes((D/f'Matrix_Transfer_81_{n}.json').read_bytes())
 env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
 status=dict(status='running',pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=[],child_pid=None)
 write(B/'status.json',status);child=None
 def run(name,cmd,timeout):
  nonlocal child
  for n,h in frozen.items():assert sha(D/n)==h,n
  with (B/(name+'.log')).open('x') as log:
   child=subprocess.Popen(cmd,cwd=D,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   status.update(active=name,child_pid=child.pid,child_start_ticks=Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]);write(B/'status.json',status)
   rc=child.wait(timeout=timeout)
  child=None;status['child_pid']=None;write(B/'status.json',status)
  assert rc==0,(name,rc)
 try:
  for ep in p['episode_metadata']:
   cmd=[str(R/'.venv/bin/python'),'-u',str(D/'probe_matrix_transfer_81.py'),'--resources',str(R/'resources'),'--scene',ep['scene'],'--episode-id',ep['id'],'--preset','rtx5080-sage','--steps','1000,500','--first-steps','1000,500','--out',str(B/ep['id'])]
   run(ep['id'],cmd,2400)
   assert json.loads((B/ep['id']/'status.json').read_text())['status']=='completed'
   status['jobs'].append(dict(id=ep['id'],status_sha256=sha(B/ep['id']/'status.json'),command=cmd));write(B/'status.json',status)
  run('audit',[str(R/'.venv/bin/python'),str(D/'analyze_matrix_transfer_81.py')],300)
  report=R/'reports/TideKV_Transfer_81/summary.json'
  assert json.loads(report.read_text())['status']=='completed_independent_audit'
  status.update(status='completed',active=None,summary_sha256=sha(report),ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write(B/'status.json',status)
 except BaseException:
  if child is not None and child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=15)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  status.update(status='failed',child_pid=None,error=traceback.format_exc());write(B/'status.json',status);raise
if __name__=='__main__':main()
