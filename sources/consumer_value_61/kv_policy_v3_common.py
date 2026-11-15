"""Frozen schedule controls and causal, charged input summaries."""
import random,torch,numpy as np
class Schedule:
 def __init__(self,s,decisions):
  self.s=s;self.decisions=decisions;self.original=s._forward;self.records=[];self.last_clean=31;s._forward=self.forward
 def forward(self,latent,timestep,control,position,kv_only=False):
  if not kv_only:return self.original(latent,timestep,control,position,kv_only=False)
  j=position-self.s.sink_offset;refresh=bool(self.decisions[j]);age=j-self.last_clean
  self.records.append(dict(chunk=j,refresh=refresh,age=age))
  if refresh:self.last_clean=j;return self.original(latent,timestep,control,position,kv_only=True)
 def close(self):self.s._forward=self.original

def schedule(ep,kind):
 if kind.startswith('p'):
  n=int(kind[1:]);return {j:(j-32)%n==0 for j in range(32,97)}
 assert kind=='jitter'
 rng=random.Random(ep['command_seed']+99173);clean={32};j=32
 while j<97:
  j+=rng.choice([2,3,4,6,8]);clean.add(j)
 return {j:j in clean for j in range(32,97)}

def summarize_input(x,previous):
 sample=x[:,:,::32,::32].float();mean=sample.mean(0)
 return dict(input_rms=float(sample.square().mean().sqrt()),input_change=0. if previous is None else float((mean-previous).square().mean().sqrt())),mean

def mapping(scene,j,age,known,lag=0.):
 assert 1<=age<=8
 return dict(scene_egypt=int(scene=='ancient-egypt'),logical_chunk=j,**{f'age{k}':int(age==k) for k in range(1,9)},**known,previous_refine_rel=lag)

def prediction(model,features):
 x=np.array([features[c] for c in model['columns']]);z=(x-np.array(model['mean']))/np.array(model['scale'])
 ood=not np.isfinite(z).all() or np.max(np.abs(z))>5
 value=float(np.expm1(np.clip(np.dot(np.r_[1,z],model['coefficients']),0,20))) if not ood else None
 return value,bool(ood)
