"""Wait for the finite browser batch; run CPU audits after its GPU work ends."""
import datetime,json,subprocess,time,traceback
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp');D=R/'research';O=R/'reports/TideKV_Browser_71_postprocess'
O.mkdir(exist_ok=False)
status=dict(status='waiting_for_runtime',started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
    deadline=time.monotonic()+1800
    while True:
        s=json.loads((R/'runs/matrix_browser_71_r1/status.json').read_text())
        assert s['status']!='failed',s.get('error')
        if s['status']=='completed':break
        assert time.monotonic()<deadline,'Runtime batch wait exceeded fixed deadline'
        time.sleep(30)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    status['status']='cpu_audit';save()
    for name in ['audit_matrix_browser_resources_71.py','correct_tidekv_endpoint_69_r1.py']:
        with (O/(name+'.log')).open('x') as log:
            subprocess.run([str(R/'.venv/bin/python'),str(D/name)],cwd=D,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    status.update(status='completed',ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
except BaseException:
    status.update(status='failed',error=traceback.format_exc());save();raise
