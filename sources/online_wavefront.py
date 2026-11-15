"""Immediate A-clean submission; actual B input, group ownership events, no deferred clean.
Experimental adapter. Must pass full replay equality before server use.
"""
import torch
from wavefront import Interleave
from matrix_game.inference.rtx5090.causal_model import plan_kv_write
from matrix_game.inference.rtx5090.block_graph import LayerBuffers
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS

class OnlineWavefront(Interleave):
 def __init__(self,stream,gen,group_size=10,mode='overlap',record=False):
  assert mode in ('serial','overlap')
  assert not stream.profile and stream.vae_backend=='taehv'
  assert len(stream.steps)==1 and len(stream.steps_first)==1
  # The independently validated preset is single-step. Do not infer arbitrary GPU scalar values.
  self.step=float(stream.steps[0])
  self.stream=stream;self.dit_submission_stream_ids=set()
  super().__init__(gen,group_size,mode=mode,record=record)
  # Reuse the existing input/encoder stream: only main and side execute steady-state GPU work.
  self.compute_b=stream._side
  self.original_forward=stream._forward;self.original_upload_noise=stream._upload_noise
  owner=self
  def upload_noise(noise):
   if owner.pending is None:return owner.original_upload_noise(noise)
   current=torch.cuda.current_stream(stream.device)
   with torch.cuda.stream(stream._side):
    result=stream._stage(noise,current).to(stream.dtype)
   # B consumes on its own stream. Main consumption follows B completion in forward().
   result.record_stream(owner.compute_b)
   return result
  def forward(latent,timestep,control,position,kv_only=False):
   if kv_only or owner.pending is None:
    return owner.original_forward(latent,timestep,control,position,kv_only=kv_only)
   assert stream.index>=32 and control is not None
   current=torch.cuda.current_stream(stream.device)
   owner.compute_b.wait_stream(stream._side) # actual encode/upload completion, no future inputs
   with torch.cuda.stream(owner.compute_b):
    latent.record_stream(owner.compute_b);control.record_stream(owner.compute_b)
    # The caller's scalar was enqueued on main behind A; recreate the SAME configured scalar here.
    b_step=torch.full((),owner.step,device=stream.device)
    result=owner.original_forward(latent,b_step,control,position,kv_only=False)
   current.wait_stream(owner.compute_b)
   result.record_stream(current)
   return result
  stream._upload_noise=upload_noise;stream._forward=forward

 @torch.no_grad()
 def call(self,x,t,context,y,kv_cache,crossattn_cache,current_start,kv_only=False,sink_position=None):
  self.dit_submission_stream_ids.add(torch.cuda.current_stream().cuda_stream)
  assert len(self.dit_submission_stream_ids)<=2,'more than two DiT submission streams'
  args=(x,t,context,y,kv_cache,crossattn_cache,current_start)
  if not kv_only and self.pending is None:
   return self.original(self.gen,*args,kv_only=False,sink_position=sink_position)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   if kv_only:
    assert self.pending is None
    origin=torch.cuda.Event(enable_timing=True) if self.record else None
    if origin:origin.record()
    A=self.prepare(args,sink_position)
    plan=self.gen._plan_kv(kv_cache,current_start,A['grid'])
    ready=[];spans=[]
    for j,(lo,hi) in enumerate(self.a.boundaries):
     layers=[LayerBuffers(k['k'],k['v'],c['k'],c['v'],k['sink_k']) for k,c in zip(kv_cache[lo:hi],crossattn_cache[lo:hi])]
     begin=torch.cuda.Event(enable_timing=True) if self.record else None
     if begin:begin.record()
     A['x']=self.a.groups[j].run(layers,plan,A['x'],A['e0'],A['rot'],kv_only=j==len(self.a.groups)-1,sink_rotations=A['sink'])
     done=torch.cuda.Event(enable_timing=self.record);done.record();ready.append(done)
     if self.record:spans.append(('A',j,begin,done))
    # Every required clean group is ALREADY submitted, even if no next input ever arrives.
    self.pending=dict(A=A,ready=ready,origin=origin,spans=spans,position=current_start,kv=kv_cache)
    return None
   pending=self.pending
   assert pending is not None and pending['kv'] is kv_cache
   assert current_start==pending['position']+FRAME_TOKENS
   current=torch.cuda.current_stream()
   assert current.cuda_stream==self.compute_b.cuda_stream
   if self.mode=='serial':current.wait_event(pending['ready'][-1])
   # Fixed prompts are required for current protocol. Text-cache mutation would need separate ownership.
   assert all(c['is_init'] for c in crossattn_cache),'dynamic prompt requires explicit cache ownership'
   B=self.prepare(args,sink_position)
   f,h,w=B['grid'];model=self.gen.model
   for j,(lo,hi) in enumerate(self.b.boundaries):
    current.wait_event(pending['ready'][j])
    begin=torch.cuda.Event(enable_timing=True) if self.record else None
    if begin:begin.record()
    plans=set()
    for k in kv_cache[lo:hi]:
     plan=plan_kv_write(k,current_start,f*h*w,model.sink_size*h*w,model.local_attn_size*h*w)
     self.gen._windows[id(k['k'])].prepare(k['k'],k['v'],*plan,k['ring_moved_to'])
     plans.add(plan)
    assert len(plans)==1
    layers=[LayerBuffers(k['k'],k['v'],c['k'],c['v'],k['sink_k']) for k,c in zip(kv_cache[lo:hi],crossattn_cache[lo:hi])]
    B['x']=self.b.groups[j].run(layers,plans.pop(),B['x'],B['e0'],B['rot'],sink_rotations=B['sink'])
    if self.record:
     end=torch.cuda.Event(enable_timing=True);end.record();pending['spans'].append(('B',j,begin,end))
   out=model.head(B['x'],B['e'].unflatten(0,t.shape).unsqueeze(2))
   result=self.gen._unpatchify(out,B['grid'])
   if self.record:
    end=torch.cuda.Event(enable_timing=True);end.record()
    self.timings.append((self.pairs,pending['origin'],end,pending['spans']))
   self.pairs+=1;self.pending=None
   return result

 def close(self):
  # Last A clean has already been submitted. Drain before releasing its workspaces.
  torch.cuda.synchronize()
  self.stream._forward=self.original_forward;self.stream._upload_noise=self.original_upload_noise
  self.cls.__call__=self.original;self.pending=None

