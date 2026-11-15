"""One necessary review archive, direct5080-to-ac6 via authenticated IPv6 socket."""
from pathlib import Path
import subprocess,json,hashlib,shlex,datetime
R=Path('/home/ws/work/kv_video_exp');D=R/'research';O=R/'reports/Waypoint_Quality_Steps_Review_54'
SOCKET='/tmp/kv-review54-ac6.sock'
KNOWN=R/'runs/matrix_current_kv_quality_capture_01/ac6_verified_known_hosts'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 s=json.loads((O/'summary.json').read_text());assert s['frames_per_clip']==900
 assert json.loads((D/'Waypoint_Review_54_UI_check.json').read_text())['status']=='passed_review54_unchanged_form_contract'
 p=Path(s['archive']);size=p.stat().st_size;digest=sha(p)
 assert size==s['archive_bytes'] and digest==s['archive_sha256']
 receipt=D/'Waypoint_Review_54_AC6_Delivery_01.json';assert not receipt.exists()
 destination='/home/ubuntu/ftp/'+p.name;temp='/home/ubuntu/ftp/.'+p.name+'.transfer54'
 base=['-6','-S',SOCKET,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(KNOWN),'-p','22220','ubuntu@ac6.chaoxi.online']
 def run(code):
  r=subprocess.run(['ssh',*base,'python3 -c '+shlex.quote(code)],capture_output=True,text=True,check=True);return json.loads(r.stdout)
 code=f'''import pathlib,shutil,json
p=pathlib.Path({destination!r});t=pathlib.Path({temp!r});assert not p.exists() and not t.exists();free=shutil.disk_usage(p.parent).free;assert free>{size}*2+64*2**20,'Insufficient archive-plus-extraction headroom';print(json.dumps(dict(free_bytes=free)))'''
 before=run(code)
 subprocess.run(['scp','-6','-q','-o','ControlPath='+SOCKET,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(KNOWN),'-P','22220',str(p),'ubuntu@ac6.chaoxi.online:'+temp],check=True,timeout=180)
 code=f'''import pathlib,hashlib,shutil,json
p=pathlib.Path({temp!r});d=pathlib.Path({destination!r});assert p.stat().st_size=={size} and not d.exists()
with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
assert h=={digest!r};p.rename(d);print(json.dumps(dict(sha256=h,bytes=d.stat().st_size,free_bytes=shutil.disk_usage(d.parent).free,temporary_removed=not p.exists())))'''
 after=run(code)
 result=dict(status='delivered_SHA256_verified',checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source=str(p),destination=destination,package_id=s['package_id'],bytes=size,sha256=digest,free_bytes_before=before['free_bytes'],free_bytes_after=after['free_bytes'],route='5080_direct_to_ac6_SCP_forced_IPv6',transfer_attempts=1,local_media_copy=False,raw_tensor_transfer=False,private_mapping_transferred=False,temporary_destination_removed=after['temporary_removed'],billing_scope='Archivepayload only; provider billing and SSH overhead not measured.')
 receipt.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
 subprocess.run(['ssh',*base[:-1],'-O','exit',base[-1]],capture_output=True)
if __name__=='__main__':main()
