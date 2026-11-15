"""Preserve the original build report; correct its inherited frame-count label."""
import json,hashlib,subprocess,datetime
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp');B=R/'reports/Waypoint_Freshness_Review_50'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
old=B/'summary.json';s=json.loads(old.read_text());assert s['frames_per_clip']==876 and s['encoding']['frames']==900
p=Path(s['private_mapping']);mapping=json.loads(p.read_text());assert mapping['package_id']==s['package_id']
clips=[]
for case in mapping['cases']:
 for proof in case['proofs']:
  video=Path(s['directory'])/'media'/(case['id']+'_'+proof['side']+'.mp4')
  probe=json.loads(subprocess.check_output([str(R/'native/bin/ffprobe'),'-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,r_frame_rate','-of','json',str(video)],text=True))['streams'][0]
  assert probe==proof['probe'] and int(probe['nb_frames'])==900 and len(proof['selected_display_keys'])==900
  assert sha(video)==proof['video_sha256'];clips.append(dict(name=video.name,frames=900,sha256=sha(video)))
assert len(clips)==4 and sha(Path(s['archive']))==s['archive_sha256']
s['frames_per_clip']=900
s['metadata_correction']=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),original_summary_sha256=sha(old),field='frames_per_clip',old_value=876,new_value=900,basis='All4independentffprobes and selecteddisplaykey counts agree900; encodedmedia/HTML/archive unchanged.',script_sha256=sha(Path(__file__)),clips=clips)
with (B/'summary_corrected.json').open('x') as f:json.dump(s,f,indent=2);f.write('\n')
print(json.dumps(s))
