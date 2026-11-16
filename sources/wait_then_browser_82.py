"""One bounded dependency wait, then one fixed browser batch. No retries."""
import datetime,json,os,subprocess,time,traceback
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp');D=R/'research';O=R/'runs/browser82_dependency'
def save(x):
 t=O/'status.tmp';t.write_text(json.dumps(x,indent=2)+'\n');t.replace(O/'status.json')
def main():
 O.mkdir(exist_ok=False)
 s=dict(status='waiting_for81',pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 save(s)
 try:
  deadline=time.monotonic()+12000
  while True:
   g=json.loads((R/'runs/matrix_transfer_81/status.json').read_text())
   if g['status']=='completed':break
   assert g['status']=='running',('Prerequisite failed',g['status'])
   stat=Path('/proc/'+str(g['pid'])+'/stat').read_text().rsplit(')',1)[1].split()
   assert stat[19]==g['start_ticks'] and stat[0]!='Z','Prerequisite process absent or replaced'
   assert time.monotonic()<deadline,'Prerequisite wait expired'
   time.sleep(30)
  assert not (R/'runs/matrix_browser_82').exists()
  with (O/'launcher.log').open('x') as log:
   child=subprocess.Popen([str(R/'.venv/bin/python'),'-u',str(D/'run_matrix_browser_82.py')],cwd=D,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   s.update(status='browser82_running',child_pid=child.pid);save(s)
   code=child.wait()
  assert code==0,code
  s.update(status='completed',child_pid=None,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save(s)
 except BaseException:
  s.update(status='failed',error=traceback.format_exc());save(s);raise
if __name__=='__main__':main()
