"""Ordinary parallel preparation control using the original whole-stack graph."""
import torch
from matrix_game.inference.rtx5090.block_graph import LayerBuffers
from matrix_causal_wavefront_01 import CausalWavefront


class WholeStackPreparationControl(CausalWavefront):
    def __init__(self, gen, kv, cross):
        super().__init__(gen,kv,cross,len(kv))
        # Original captured stack, original compact graph pool, serially used.
        # No two body graphs run together in this ordinary preparation control.
        self.graphs={('A',0):gen.graphs,('B',0):gen.graphs}

    def group(self,role,g,state):
        assert g==0
        plan=self.gen._plan_kv(self.kv,state.position,state.grid)
        layers=[LayerBuffers(k['k'],k['v'],c['k'],c['v'],k['sink_k']) for k,c in zip(self.kv,self.cross)]
        state.x=self.gen.graphs.run(layers,plan,state.x,state.e0,state.rotations,
                                   kv_only=state.kv_only,sink_rotations=state.sink_rotations)

    def run(self,calls,mode='whole_stack_parallel_prepare',record_events=False):
        assert mode=='whole_stack_parallel_prepare'
        # A single group makes the existing two-stream schedule wait for the
        # entire A body, while B embeddings are already queued on B's stream.
        return super().run(calls,'wavefront_two_stream',record_events=record_events)

    def clear(self):
        # The original generator owns this graph; don't clear it here.
        self.graphs.clear()
