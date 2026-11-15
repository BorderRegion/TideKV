"""Independent CPU audit of paired inputs, noise, coverage and saved RGB."""
import hashlib,json
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp');B=R/'runs/waypoint_quality_steps_53';O=R/'reports/Waypoint_Quality_Steps_53'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 import torch
 assert not torch.cuda.is_initialized()
 state=json.loads((B/'status.json').read_text());assert state['status']=='completed_quality53' and state['sampler_pid'] is None
 pp=R/'research/Waypoint_Quality_Steps_53_protocol.json';p=json.loads(pp.read_text());assert sha(pp)==state['protocol_sha256']
 assert state['total_generated_blocks']==1522
 records={};checked=0;files=[]
 for ordinal,(ep,mode) in enumerate(p['order']):
  path=B/f'run{ordinal}.json';r=json.loads(path.read_text());assert r['episode']==ep and r['mode']==mode and r['protocol_sha256']==sha(pp)
  assert [x['index'] for x in r['rows']]==list(range(137,512))
  prior=json.loads(Path(p['episodes'][str(ep)]['ordinary49']['path']).read_text())
  for a,b in zip(r['rows'],prior['rows'],strict=True):
   assert a['input']=={k:b['input'][k] for k in ['buttons','mouse_dx']}
   assert a['clean_groups']==(4 if a['index']%8==0 else 0)
  assert sum(x['clean_groups'] for x in r['rows'])==r['complete_groups']==184
  assert r['private_tasks_created']==0 and r['final_KV_finite'] and not r['live_performance_trial']
  assert r['effective_sigmas']==([1.,.75,.30078125,0.] if mode=='three' else [1.,.8984375,.75,.30078125,0.])
  raw=Path(r['raw_frames']['path']);assert raw.stat().st_size==r['raw_frames']['bytes'] and sha(raw)==r['raw_frames']['sha256']
  data=torch.load(raw,map_location='cpu',weights_only=True,mmap=True);assert len(data)==225
  capture=[x for x in r['rows'] if 271<=x['index']<=495];assert len(capture)==225
  for rgb,row in zip(data,capture,strict=True):
   assert rgb.dtype==torch.uint8 and tuple(rgb.shape)==(4,512,1024,3)
   assert hashlib.sha256(rgb.contiguous().numpy().tobytes()).hexdigest()==row['rgb_sha256'];checked+=4
  records[(ep,mode)]=r;files.append(dict(path=str(path),sha256=sha(path)));del data
 pairs=[]
 for ep in [466,467]:
  a,b=records[(ep,'three')],records[(ep,'four')]
  assert a['prefix_state']==b['prefix_state'] and a['prefix_signature']==b['prefix_signature']
  for x,y in zip(a['rows'],b['rows'],strict=True):assert all(x[k]==y[k] for k in ['index','input','noise_sha256','rng_before','rng_after'])
  pairs.append(dict(episode=ep,paired_input_noise_blocks=375,identical_initial_state=True,RGB_three_vs_four_equal_blocks=sum(x['rgb_sha256']==y['rgb_sha256'] for x,y in zip(a['rows'],b['rows'],strict=True)),three_vs_original49=a['comparison49']))
 assert checked==3600 and not torch.cuda.is_initialized()
 result=dict(status='completed_quality53_CPU_audit',protocol_sha256=sha(pp),raw_RGB_frames_hashchecked=checked,
  runs=[{k:r[k] for k in ['ordinal','episode','mode','raw_frames','effective_sigmas','new_graphs','comparison49']} for r in records.values()],pairs=pairs,
  human_quality_pending=True,live_performance_trial=False,scope='Within-process three versus four steps only; no human quality inferred from output differences; no deadline or throughput claim.')
 O.mkdir(exist_ok=False);(O/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(O/'manifest.json').write_text(json.dumps(dict(files=files,summary_sha256=sha(O/'summary.json')),indent=2)+'\n')
 print(json.dumps(result))
if __name__=='__main__':main()
