"""Real-layer clean/next-denoise interleave on frozen inputs, separate graph workspaces.
Delay only clean submission; preserve every required history write. Not an online benchmark.
"""
import torch
import time
from contextlib import nullcontext
from group_graphs import GroupStackGraphs,install
from matrix_game.inference.rtx5090.causal_model import plan_kv_write
from matrix_game.inference.rtx5090.block_graph import LayerBuffers
from matrix_game.inference.rtx5090.kernels import rope_rotations

class Interleave:
 def __init__(self,gen,group_size,mode="interleave",record=False,arrival_delay_ms=None):
  assert mode in ("serial","interleave","overlap")
  self.arrival_delay_ms=arrival_delay_ms
  if arrival_delay_ms is not None:assert mode in ("serial","overlap") and arrival_delay_ms>=0
  self.arrival_hosts=[]
  self.record=record;self.timings=[]
  self.mode=mode;self.compute_b=torch.cuda.Stream() if mode=="overlap" else None
  self.gen=gen;self.pending=None;self.enabled=True;self.pairs=0
  self.b=install(gen,group_size)
  self.a=GroupStackGraphs(self.b.blocks,self.b.block_fn,group_size)
  self.cls=type(gen);self.original=self.cls.__call__
  owner=self
  def hooked(target,*args,**kwargs):
   if target is not owner.gen:return owner.original(target,*args,**kwargs)
   return owner.call(*args,**kwargs)
  self.cls.__call__=hooked
 def close(self):
  assert self.pending is None,'required clean history remains uncommitted'
  self.cls.__call__=self.original
 @torch.no_grad()
 def call(self,x,t,context,y,kv_cache,crossattn_cache,current_start,kv_only=False,sink_position=None):
  args=(x,t,context,y,kv_cache,crossattn_cache,current_start)
  if kv_only and self.enabled:
   assert self.pending is None
   # Clone caller-owned inputs: subsequent codec/graph work must not overwrite them.
   self.pending=((x.clone(),t.clone(),context,y.clone(),kv_cache,crossattn_cache,current_start),sink_position)
   return None
  if self.pending is None:
   return self.original(self.gen,*args,kv_only=kv_only,sink_position=sink_position)
  assert not kv_only
  prev,prev_sink=self.pending;self.pending=None
  assert current_start>prev[-1] and kv_cache is prev[4]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   A=self.prepare(prev,prev_sink);B=self.prepare(args,sink_position)
   # A rewrites its existing tail. B advances each group only after A has written it.
   plan_a=self.gen._plan_kv(kv_cache,prev[-1],A['grid'])
   overlap=self.mode=='overlap' and self.pairs>0 # first pair primes all graphs serially
   if overlap:self.compute_b.wait_stream(torch.cuda.current_stream())
   origin=torch.cuda.Event(enable_timing=True) if self.record else None
   spans=[]
   if self.arrival_delay_ms is not None:
    torch.cuda.synchronize() # diagnostic boundary only, never used for online latency
    host_origin=time.perf_counter_ns()
   if origin:
    origin.record()
    if overlap:self.compute_b.wait_event(origin)
   def stage(which,j):
    lo,hi=self.a.boundaries[j]
    layers=[LayerBuffers(k['k'],k['v'],c['k'],c['v'],k['sink_k']) for k,c in zip(kv_cache[lo:hi],crossattn_cache[lo:hi])]
    begin=end=None
    if origin:
     begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record()
    if which=='A':
     A['x']=self.a.groups[j].run(layers,plan_a,A['x'],A['e0'],A['rot'],kv_only=j==len(self.a.groups)-1,sink_rotations=A['sink'])
    else:
     f,h,w=B['grid'];model=self.gen.model;plans=set()
     for k in kv_cache[lo:hi]:
      plan=plan_kv_write(k,current_start,f*h*w,model.sink_size*h*w,model.local_attn_size*h*w)
      self.gen._windows[id(k['k'])].prepare(k['k'],k['v'],*plan,k['ring_moved_to']);plans.add(plan)
     assert len(plans)==1
     B['x']=self.b.groups[j].run(layers,plans.pop(),B['x'],B['e0'],B['rot'],sink_rotations=B['sink'])
    if origin:end.record();spans.append((which,j,begin,end))
   if self.arrival_delay_ms is not None:
    ready=[]
    for j in range(len(self.a.groups)):
     stage('A',j)
     event=torch.cuda.Event();event.record();ready.append(event)
    deadline=host_origin+int(self.arrival_delay_ms*1e6)
    remaining=(deadline-time.perf_counter_ns())/1e9
    if remaining>0:time.sleep(remaining)
    self.arrival_hosts.append(dict(pair=self.pairs,requested_delay_ms=self.arrival_delay_ms,realized_host_delay_ms=(time.perf_counter_ns()-host_origin)/1e6))
    for j in range(len(self.b.groups)):
     if overlap:self.compute_b.wait_event(ready[j])
     with torch.cuda.stream(self.compute_b) if overlap else nullcontext():stage('B',j)
   elif self.mode=='serial':
    for j in range(len(self.a.groups)):stage('A',j)
    for j in range(len(self.b.groups)):stage('B',j)
   else:
    for j in range(len(self.a.groups)):
     stage('A',j)
     if overlap:
      ready=torch.cuda.Event();ready.record();self.compute_b.wait_event(ready)
     with torch.cuda.stream(self.compute_b) if overlap else nullcontext():stage('B',j)
   if overlap:torch.cuda.current_stream().wait_stream(self.compute_b)
   out=self.gen.model.head(B['x'],B['e'].unflatten(0,t.shape).unsqueeze(2))
  if origin:
   end=torch.cuda.Event(enable_timing=True);end.record();self.timings.append((self.pairs,origin,end,spans))
  self.pairs+=1
  return self.gen._unpatchify(out,B['grid'])
 def prepare(self,args,sink):
  x,t,context,y,kv,xc,start=args
  x,grid=self.gen._embed_patches(x,y);e,e0=self.gen._embed_time(t,x)
  self.gen._refresh_text_kv(context,xc)
  f,h,w=grid
  return dict(x=x,e=e,e0=e0,grid=grid,rot=rope_rotations(self.gen.model.freqs,start//(h*w),f,h,w),sink=None if sink is None else rope_rotations(self.gen.model.freqs,sink,1,h,w))

 def timing_results(self):
  # Caller synchronizes once after the full replay; no per-stage waits.
  return [dict(pair=i,mode=self.mode,first_pair_capture=i==0,makespan_ms=origin.elapsed_time(end),groups=[dict(task=task,group=j,start_ms=origin.elapsed_time(begin),end_ms=origin.elapsed_time(finish)) for task,j,begin,finish in spans]) for i,origin,end,spans in self.timings]
