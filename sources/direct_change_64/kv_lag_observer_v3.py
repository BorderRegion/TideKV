"""Minimal mandatory-step refinement history: one scalar readback per chunk."""
import torch
from spec_signal_contract import SignalIdentity,SignalMailbox
class LagObserver:
 def __init__(self,session,fingerprint):
  self.session=session;self.fingerprint=fingerprint;self.mailbox=SignalMailbox(session)
  self.previous_refine=None;self.current=None;self.current_rms=None;self.identities={};self.events={}
  self.buffers={j:torch.empty(2,dtype=torch.float32,pin_memory=True) for j in range(32,97)}
 @torch.no_grad()
 def on_step(self,s,j,step,pred):
  sample=pred[:,:,::4,::4,::4].float().contiguous()
  if step==0:
   self.current=sample;self.current_rms=sample.square().mean().sqrt()
   ident=SignalIdentity(self.session,str(j),j,self.mailbox.epoch,str(j-1),s.frame+3,self.fingerprint,feature_version='lag_refinement_v3')
   zero=self.current_rms.new_zeros(());prior=zero if self.previous_refine is None else self.previous_refine
   value=torch.stack((prior,zero.new_tensor(float(self.previous_refine is not None))))
   host=self.buffers[j];host.copy_(value,non_blocking=True);event=torch.cuda.Event();event.record()
   self.mailbox.put(ident,'draft',host,event,('previous_refine_rel','has_previous_refinement'))
   self.identities[j]=ident;self.events[j]=event
  else:
   assert step==1 and self.current is not None
   self.previous_refine=(sample-self.current).square().mean().sqrt()/(self.current_rms+1e-6)
   self.current=None;self.current_rms=None
 def read(self,j,wait=True):
  ident=self.identities[j];value=self.mailbox.read(ident,'draft',input_watermark=4*j,wait=wait)
  assert value is not None;return value
 def finish(self):return dict(rows=[self.read(j,False) for j in sorted(self.identities)],scope='Previous mandatory refinement magnitude, not quality or acceptance confidence.')
