"""Independent raw-V serial clean reference through unmodified native push.

The prefix executes the original eager block stack and stops immediately after
the final kept layer writes KV. It has no COW pool, sink reuse or shared graphs.
"""
from contextlib import contextmanager
import torch
from matrix_game.inference.rtx5090.block_graph import LayerBuffers,run_block_stack
from matrix_causal_wavefront_01 import CausalWavefront
from probe_matrix_causal_wavefront_02 import call_input
from matrix_verification_kv_signal_01 import choose_KV_depth


class SerialKVReference:
    def __init__(self,stream,gen,policy):
        self.s,self.gen,self.policy=stream,gen,policy
        self.kv,self.cross=stream.kv,stream.xc
        self.decision=None
        self.records=[]

    def observe(self,router,signal):
        if self.decision is not None or router.s is not self.s or signal is not router.kv_signal:
            raise ValueError('Reference KV signal is not its actual candidate')
        self.decision=dict(chunk=self.s.index,depth=choose_KV_depth(self.policy,signal),
            signal=signal.record(),observed_ns=signal.observed_ns)
        return self.decision['depth']

    @contextmanager
    def install(self):
        s=self.s;original=s._forward
        def forward(latent,timestep,control,position,kv_only=False):
            if not kv_only:return original(latent,timestep,control,position,kv_only=False)
            decision=self.decision
            if decision is None or decision['chunk']!=s.index:
                raise ValueError('Reference clean needs its actual observed decision')
            depth=decision['depth']
            if depth==30:result=original(latent,timestep,control,position,kv_only=True)
            else:
                assert depth==20 and control is None
                call=call_input(latent,timestep,control,position,s.sink_rope_mode)
                with torch.autocast('cuda',dtype=s.dtype):
                    state=CausalWavefront.prepare(self,call)
                    plan=self.gen._plan_kv(s.kv[:depth],state.position,state.grid)
                    layers=[LayerBuffers(k['k'],k['v'],c['k'],c['v'],k['sink_k'])
                        for k,c in zip(s.kv[:depth],s.xc[:depth])]
                    run_block_stack(self.gen.model.blocks[:depth],layers,plan,
                        state.x.clone(memory_format=torch.contiguous_format),
                        state.e0.clone(memory_format=torch.contiguous_format),
                        state.rotations.clone(memory_format=torch.contiguous_format),self.gen.graphs.block_fn,
                        kv_only=True,sink_rotations=None if state.sink_rotations is None else state.sink_rotations.clone(memory_format=torch.contiguous_format))
                result=None
            self.records.append(decision);self.decision=None
            return result
        s._forward=forward
        try:yield self
        finally:
            s._forward=original
            if self.decision is not None:raise ValueError('Unresolved reference KV decision')
