"""Advance real FastStream history with one pending clean writer.

This adapter receives only actual forward arguments. It leaves input encoding,
sampling, noise, decoding, copies and callbacks with the original FastStream.
Group A writes clean history; B waits for its corresponding real A event.
"""
from contextlib import contextmanager
import torch
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS,WINDOW
from matrix_game.inference.sink_policy import rotated_sink_position
from matrix_causal_wavefront_01 import CausalWavefront
from matrix_causal_wavefront_02 import WholeStackPreparationControl


class WavefrontStreamDispatcher:
    def __init__(self,gen,stream,mode,group_size=10):
        assert mode in ['whole_stack_parallel_prepare','wavefront']
        self.gen,self.mode=gen,mode
        cls=WholeStackPreparationControl if mode=='whole_stack_parallel_prepare' else CausalWavefront
        self.executor=cls(gen,stream.kv,stream.xc) if mode=='whole_stack_parallel_prepare' else cls(gen,stream.kv,stream.xc,group_size)
        self.pending=None
        self.original=None
        self.stream=None
        self.records=[]
        self.bindings=tuple(t for k,c in zip(stream.kv,stream.xc) for t in [k['k'],k['v'],k['sink_k'],c['k'],c['v']])

    def bind(self,stream):
        assert self.pending is None and self.original is None
        current=tuple(t for k,c in zip(stream.kv,stream.xc) for t in [k['k'],k['v'],k['sink_k'],c['k'],c['v']])
        assert len(current)==len(self.bindings) and all(a is b for a,b in zip(current,self.bindings))
        self.stream=stream
        self.executor.kv=stream.kv;self.executor.cross=stream.xc
        self.records=[]

    def call_input(self,latent,timestep,control,position,kv_only):
        x=latent.permute(0,2,1,3,4)
        b,_,f,h,w=x.shape
        y=x.new_zeros(b,100,f,h,w)
        if control is not None:y[:,:48]=control.permute(0,2,1,3,4)
        return dict(x=x,y=y,t=timestep.reshape(1,1).to(x.device,torch.float32),
                    position=position*FRAME_TOKENS,
                    sink_position=rotated_sink_position(self.stream.sink_rope_mode,position,WINDOW),kv_only=kv_only)

    def prepare_on(self,call,work,root):
        ready=torch.cuda.Event();ready.record(root);work.wait_event(ready)
        # Inputs may be released by the caller before their cross-stream read.
        for t in [call['x'],call['y'],call['t'],self.stream.context]:t.record_stream(work)
        with torch.cuda.stream(work),torch.autocast('cuda',dtype=torch.bfloat16):
            return self.executor.prepare(call)

    @torch.no_grad()
    def forward(self,latent,timestep,control,position,kv_only=False):
        assert self.original is not None
        root=torch.cuda.current_stream()
        if kv_only:
            assert control is None and self.pending is None
            assert all(k['local_end_index']==k['k'].shape[1] for k in self.stream.kv)
            assert all(k['global_end_index']==(position+1)*FRAME_TOKENS for k in self.stream.kv)
            call=self.call_input(latent,timestep,control,position,True)
            work=self.executor.streams['A'];state=self.prepare_on(call,work,root)
            with torch.cuda.stream(work),torch.autocast('cuda',dtype=torch.bfloat16):
                for g in range(len(self.executor.ranges)):
                    self.executor.group('A',g,state)
                    self.executor.events[g].record(work)
            # No whole-A root wait: input staging and B's preparation can run
            # while the queued clean groups execute.
            self.pending=dict(position=position,state=state)
            self.records.append(dict(kind='clean',index=self.stream.index,position=position))
            return None
        if self.pending is None:
            self.records.append(dict(kind='native',index=self.stream.index,position=position))
            return self.original(latent,timestep,control,position,kv_only=False)
        assert control is not None and position==self.pending['position']+1
        call=self.call_input(latent,timestep,control,position,False)
        work=self.executor.streams['B'];state=self.prepare_on(call,work,root)
        with torch.cuda.stream(work),torch.autocast('cuda',dtype=torch.bfloat16):
            for g in range(len(self.executor.ranges)):
                work.wait_event(self.executor.events[g])
                self.executor.group('B',g,state)
            x=self.gen.model.head(state.x,state.e.unflatten(0,state.timestep_shape).unsqueeze(2))
            flow=self.gen._unpatchify(x,state.grid).permute(0,2,1,3,4)
        root.wait_stream(work)
        flow.record_stream(root)
        self.records.append(dict(kind='dependent',index=self.stream.index,position=position,parent=self.pending['position']))
        self.pending=None
        return flow

    def finish(self):
        if self.pending is not None:
            torch.cuda.current_stream().wait_stream(self.executor.streams['A'])
            self.pending=None

    @contextmanager
    def install(self,stream):
        self.bind(stream)
        self.original=stream._forward
        stream._forward=self.forward
        try:yield self
        finally:
            self.finish()
            stream._forward=self.original
            self.original=None
            self.stream=None

    def captures(self):return self.executor.captures()

    def clear(self):
        assert self.original is None and self.pending is None
        self.executor.clear()
