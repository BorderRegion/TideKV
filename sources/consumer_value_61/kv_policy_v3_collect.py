"""New policy-state coverage with actual paired one-decision interventions."""
import argparse,gc,hashlib,json,time,traceback
from pathlib import Path
import numpy as np,torch
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from kv_stage_v2_suite import SeededModel,inputs,noise_for,push,state
from kv_policy_v3_common import Schedule,schedule
from kv_lag_observer_v3 import LagObserver
from rob_signal_pipeline import PublishPipeline
from long_state_stress import digest
R=Path('/home/ws/work/kv_video_exp');D=R/'research'

def save_outputs(out,outputs,s,model,hook):
 records=[dict(chunk=j,latent=digest(l),rgb=digest(r)) for j,l,r in outputs];assert [x['chunk'] for x in records]==list(range(97))
 (out/'outputs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records));(out/'final_state.json').write_text(json.dumps(state(s,model),sort_keys=True));(out/'decisions.json').write_text(json.dumps(hook.records,sort_keys=True))

def capture(model,data,rows,choices,out,fingerprint,observe):
 out.mkdir();s=model.stream(profile=False);hook=None;outputs=[]
 try:
  noise=noise_for(s,rows)
  for i in range(32):c=push(s,data,rows,noise,i);outputs.append((i,c.latent,c.rgb))
  hook=Schedule(s,choices)
  if observe:
   observer=LagObserver(str(out),fingerprint);pipe=PublishPipeline(s,2,'overlap',observer);i=32
   while i<97 or pipe.queue:
    if pipe.queue and pipe.queue[0]['copied'].query():outputs.append(pipe.take());continue
    if i<97 and pipe.can_admit():pipe.enqueue(data[i],rows[i]['frame_start'],noise[i]);i+=1
    else:time.sleep(.0002)
   torch.cuda.synchronize();pipe.close();(out/'signals.json').write_text(json.dumps(observer.finish(),indent=2))
  else:
   for i in range(32,97):c=push(s,data,rows,noise,i);outputs.append((i,c.latent,c.rgb))
  save_outputs(out,outputs,s,model,hook)
 finally:
  if hook:hook.close()
  s.close()

def branch(model,data,rows,choices,j,refresh,out):
 out.mkdir();s=model.stream(profile=False);hook=None;prefix=hashlib.sha256();lat=[];rgb=[]
 try:
  noise=noise_for(s,rows);choices=dict(choices);choices[j]=refresh
  for i in range(j+2):
   if i==32:hook=Schedule(s,choices)
   if i==j:(out/'before_state.json').write_text(json.dumps(state(s,model),sort_keys=True))
   c=push(s,data,rows,noise,i);record=dict(chunk=i,latent=digest(c.latent),rgb=digest(c.rgb))
   if i<j:prefix.update(json.dumps(record,sort_keys=True).encode())
   else:
    lat.append(c.latent.cpu().clone());rgb.append(c.rgb.clone())
    if i==j:current=record
  np.savez_compressed(out/'latents.npz',values=torch.stack(lat).float().numpy())
  record=dict(anchor=j,refresh=refresh,prefix_sha256=prefix.hexdigest(),current=current,decisions=hook.records)
  (out/'record.json').write_text(json.dumps(record,indent=2));return record,lat,rgb
 finally:
  if hook:hook.close()
  s.close()

def pair(model,data,rows,choices,j,out):
 out.mkdir();a,x,u=branch(model,data,rows,choices,j,True,out/'refresh');b,y,v=branch(model,data,rows,choices,j,False,out/'reuse')
 assert a['prefix_sha256']==b['prefix_sha256'] and a['current']==b['current']
 assert (out/'refresh/before_state.json').read_bytes()==(out/'reuse/before_state.json').read_bytes()
 # Age at the future block differs by design, but all other refresh choices agree.
 assert len(a['decisions'])==len(b['decisions'])
 assert sum(k['refresh']!=l['refresh'] for k,l in zip(a['decisions'],b['decisions']))==1
 error=float((x[1].float()-y[1].float()).square().mean().sqrt()/(x[1].float().square().mean().sqrt()+1e-8))
 pixels=float((u[1].float()-v[1].float()).square().mean().sqrt()/255)
 result=dict(anchor=j,latent_relative_rmse_next=error,rgb_rmse_next=pixels,same_before_state=True,same_current=True,same_prefix=True,
  scope='One refresh choice marginal numerical effect on next output; future clean decisions happen AFTER that output. Not Q or cumulative policy error.')
 (out/'label.json').write_text(json.dumps(result,indent=2));return result

def main():
 p=argparse.ArgumentParser();add_model_arguments(p);p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint-sha256',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();resolve_model_arguments(a);assert tuple(a.steps)==(1000,500);a.out.mkdir()
 protocol=json.loads((D/'kv_policy_v3_protocol.json').read_text());eps=[e for e in protocol['development_episodes'] if e['scene']==a.scene and (not a.preflight or e['index']==0)]
 status=dict(status='running',scene=a.scene,episodes=[])
 def write():(a.out/'status.json').write_text(json.dumps(status,indent=2))
 write()
 try:
  base=ModelComponents(a);base.load();config=base.config();(a.out/'model_config.json').write_text(json.dumps(config,indent=2))
  for ep in eps:
   model=SeededModel(base,ep['model_seed']);rows,data,known=inputs(ep);folder=a.out/ep['id'];folder.mkdir();(folder/'episode.json').write_text(json.dumps(ep,indent=2));(folder/'known_input_features.json').write_text(json.dumps(known,indent=2));fp=hashlib.sha256(json.dumps(dict(config=config,seed=ep['model_seed'],checkpoint=a.checkpoint_sha256),sort_keys=True).encode()).hexdigest()
   for kind in (['p4','p8','jitter'] if a.preflight else ['p8','jitter']):
    status['active']=ep['id']+'/'+kind;write();out=folder/kind;out.mkdir();choices=schedule(ep,kind)
    (out/'schedule.json').write_text(json.dumps(choices,indent=2));capture(model,data,rows,choices,out/'reference',fp,False);capture(model,data,rows,choices,out/'capture',fp,True)
    assert all((out/'reference'/n).read_bytes()==(out/'capture'/n).read_bytes() for n in ['outputs.jsonl','final_state.json','decisions.json'])
    if kind=='p4':
     old=R/'runs'/f'kv_stage_v2_traincal_{a.scene}_01'/ep['id']/'capture'
     assert all((out/'capture'/n).read_bytes()==(old/n).read_bytes() for n in ['outputs.jsonl','final_state.json'])
     oldsig={x['identity']['chunk']:x['features']['previous_refine_rel'] for x in json.loads((old/'signals.json').read_text())['rows'] if x['phase']=='draft'}
     assert all(x['features']['previous_refine_rel']==oldsig[x['identity']['chunk']] for x in json.loads((out/'capture/signals.json').read_text())['rows'])
    labels=[]
    for j in ([36] if a.preflight else protocol['anchors']):
     status['active']=ep['id']+'/'+kind+f'/label_{j}';write();gc.collect();labels.append(pair(model,data,rows,choices,j,out/f'label_{j}'));(out/'labels.json').write_text(json.dumps(labels,indent=2))
    status['episodes'].append(dict(episode=ep,schedule=kind,labels=labels));write()
   del data
  status.update(status='completed',active=None);write()
 except BaseException:status.update(status='failed',error=traceback.format_exc());write();raise
if __name__=='__main__':main()
