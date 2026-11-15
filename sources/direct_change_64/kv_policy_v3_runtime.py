"""Causal numeric-risk refresh controller; no perceptual-Q guarantee."""
import time,torch
from kv_policy_v3_common import Schedule,summarize_input,mapping,prediction
from kv_lag_observer_v3 import LagObserver
class AdaptivePolicy(Schedule):
 def __init__(self,s,scene,model,threshold,previous_input,observer):
  super().__init__(s,{})
  self.scene=scene;self.model=model;self.threshold=float(threshold);self.previous=[previous_input.clone()]
  self.observer=observer;self.pending=None
 def decide(self,s,j,pixels):
  assert s is self.s and self.pending is None
  begin=time.perf_counter_ns();known,current=summarize_input(pixels,self.previous[0]);self.previous=[current]
  summary_end=time.perf_counter_ns();lag=0.;present=False
  if self.observer is not None:
   value=self.observer.read(j,True);lag=value['features']['previous_refine_rel'];present=bool(value['features']['has_previous_refinement'])
  ready=time.perf_counter_ns();age=j-self.last_clean;features=mapping(self.scene,j,age,known,lag);risk,ood=prediction(self.model,features)
  if j==32:refresh=True;reason='bootstrap'
  elif age>=8:refresh=True;reason='max_gap'
  elif ood:refresh=True;reason='out_of_distribution'
  elif self.observer is not None and not present:refresh=True;reason='missing_signal'
  else:refresh=risk>self.threshold;reason='predicted_risk' if refresh else 'reuse'
  end=time.perf_counter_ns()
  self.pending=dict(chunk=j,refresh=bool(refresh),age=age,reason=reason,prediction=risk,threshold=self.threshold,ood=ood,features=features,
   input_summary_ms=(summary_end-begin)/1e6,signal_read_ms=(ready-summary_end)/1e6,predict_ms=(end-ready)/1e6,controller_ms=(end-begin)/1e6,
   quality_calibrated=False,uses_future_input=False)
 def forward(self,latent,timestep,control,position,kv_only=False):
  if not kv_only:return self.original(latent,timestep,control,position,kv_only=False)
  j=position-self.s.sink_offset;record=self.pending;assert record is not None and record['chunk']==j;self.pending=None;self.records.append(record)
  if record['refresh']:self.last_clean=j;return self.original(latent,timestep,control,position,kv_only=True)

def semantics(records):return [{k:v for k,v in r.items() if not k.endswith('_ms')} for r in records]

class LagHistory:
 """Rollback only the previous refinement scalar; retain old copy owners to drain."""
 def __init__(self,session,fingerprint):
  self.session=session;self.fingerprint=fingerprint;self.epoch=0;self.current=LagObserver(session,fingerprint)
  self.observers=[self.current];self.owner={};self.committed={};self.invalidations=[]
 def on_step(self,s,j,k,pred):self.current.on_step(s,j,k,pred);self.owner[j]=self.current
 def read(self,j,wait=True):return self.owner[j].read(j,wait)
 def checkpoint(self):
  assert self.current.current is None
  return None if self.current.previous_refine is None else self.current.previous_refine.clone()
 def publish(self,j):
  assert j not in self.committed;self.committed[j]=self.read(j,False)
 def rollback(self,value,rejected):
  assert rejected and not set(rejected)&set(self.committed)
  old=[(self.owner[j],self.owner[j].identities[j]) for j in rejected];self.epoch+=1
  for o in self.observers:o.mailbox.invalidate(self.epoch)
  self.current=LagObserver(self.session,self.fingerprint);self.current.mailbox.epoch=self.epoch;self.current.previous_refine=value;self.observers.append(self.current)
  count=0
  for o,identity in old:
   try:o.mailbox.read(identity,'draft',input_watermark=identity.input_watermark)
   except ValueError:count+=1
   else:raise AssertionError('Rejected signal remained readable')
  self.invalidations.append(dict(epoch=self.epoch,rejected_chunks=rejected,rejected_reads=count))
 def finish(self):
  assert set(self.committed)==set(range(32,97));assert all(e.query() for o in self.observers for e in o.events.values())
  return dict(rows=[self.committed[j] for j in sorted(self.committed)],invalidations=self.invalidations,scope='Bounded recovery harness; old buffers held until final drain, not production recycling.')
