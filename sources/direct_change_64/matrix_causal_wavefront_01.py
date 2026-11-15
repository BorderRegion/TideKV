"""Exact clean-A -> denoise-B layer-group release on one shared KV history.

An isolated diagnostic adapter. B's input must already be available. Groups
advance each layer's ring and Sage companion only after that layer's A writer.
Separate per-role CUDA graph pools protect live activation storage. No future
user input prediction or quality decision is implemented here.
"""
from dataclasses import dataclass
import torch
from matrix_game.inference.rtx5090.causal_model import plan_kv_write
from matrix_game.inference.rtx5090.block_graph import BlockStackGraphs, LayerBuffers
from matrix_game.inference.rtx5090.kernels import rope_rotations


def schedule(groups, mode):
    if mode == 'grouped_serial':
        return [(r,g) for r in ['A','B'] for g in range(groups)]
    if mode in ['interleaved_one_stream','wavefront_two_stream']:
        return [(r,g) for g in range(groups) for r in ['A','B']]
    raise ValueError(mode)


@dataclass
class Prepared:
    x: object
    e: object
    e0: object
    rotations: object
    sink_rotations: object
    grid: tuple
    timestep_shape: tuple
    position: int
    kv_only: bool


class CausalWavefront:
    def __init__(self, gen, kv, cross, group_size):
        self.gen, self.kv, self.cross = gen, kv, cross
        self.group_size=group_size
        self.ranges=[(i,min(i+group_size,len(kv))) for i in range(0,len(kv),group_size)]
        self.streams={r:torch.cuda.Stream() for r in ['A','B']}
        self.pools={r:torch.cuda.graph_pool_handle() for r in ['A','B']}
        self.capture_streams={r:torch.cuda.Stream() for r in ['A','B']}
        self.graphs={}
        for role in ['A','B']:
            for g,(lo,hi) in enumerate(self.ranges):
                graph=BlockStackGraphs(gen.model.blocks[lo:hi],gen.graphs.block_fn,compact=True)
                graph._pool=self.pools[role]
                graph._stream=self.capture_streams[role]
                self.graphs[role,g]=graph
        self.events=[torch.cuda.Event() for _ in self.ranges]

    def prepare(self, call):
        gen=self.gen
        assert all(c['is_init'] for c in self.cross), 'Text KV must be initialized before diagnostic'
        x,grid=gen._embed_patches(call['x'],call['y'])
        e,e0=gen._embed_time(call['t'],x)
        f,h,w=grid
        rotations=rope_rotations(gen.model.freqs,call['position']//(h*w),f,h,w)
        sink=call['sink_position']
        sr=None if sink is None else rope_rotations(gen.model.freqs,sink,1,h,w)
        return Prepared(x,e,e0,rotations,sr,grid,tuple(call['t'].shape),call['position'],call['kv_only'])

    def group(self, role, g, state):
        lo,hi=self.ranges[g]
        f,h,w=state.grid
        plans=[]
        for cache in self.kv[lo:hi]:
            plan=plan_kv_write(cache,state.position,f*h*w,
                               self.gen.model.sink_size*h*w,self.gen.model.local_attn_size*h*w)
            self.gen._windows[id(cache['k'])].prepare(cache['k'],cache['v'],*plan,cache['ring_moved_to'])
            plans.append(plan)
        assert len(set(plans))==1
        plan=plans[0]
        layers=[LayerBuffers(k['k'],k['v'],c['k'],c['v'],k['sink_k'])
                for k,c in zip(self.kv[lo:hi],self.cross[lo:hi])]
        # Only the actual final model layer may stop immediately after KV.
        stop=state.kv_only and hi==len(self.kv)
        state.x=self.graphs[role,g].run(layers,plan,state.x,state.e0,state.rotations,
                                      kv_only=stop,sink_rotations=state.sink_rotations)

    @torch.no_grad()
    def run(self, calls, mode, record_events=False):
        assert calls['A']['kv_only'] and not calls['B']['kv_only']
        assert calls['B']['position']>calls['A']['position']
        root=torch.cuda.current_stream()
        origin=torch.cuda.Event(enable_timing=record_events)
        origin.record(root)
        a=self.streams['A']
        b=self.streams['B'] if mode=='wavefront_two_stream' else a
        a.wait_event(origin)
        if b!=a:b.wait_event(origin)
        states={}
        spans=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for role,stream in [('A',a),('B',b)]:
                with torch.cuda.stream(stream):states[role]=self.prepare(calls[role])
            for role,g in schedule(len(self.ranges),mode):
                stream=a if role=='A' else b
                with torch.cuda.stream(stream):
                    if role=='B' and b!=a:b.wait_event(self.events[g])
                    begin=end=None
                    if record_events:
                        begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        begin.record(stream)
                    self.group(role,g,states[role])
                    if record_events:
                        end.record(stream);spans.append((role,g,begin,end))
                    if role=='A':self.events[g].record(a)
            with torch.cuda.stream(b):
                s=states['B']
                x=self.gen.model.head(s.x,s.e.unflatten(0,s.timestep_shape).unsqueeze(2))
                result=self.gen._unpatchify(x,s.grid)
        root.wait_stream(a)
        if b!=a:root.wait_stream(b)
        return result,origin,spans

    def captures(self):
        return sum(g.captures for g in self.graphs.values())

    def clear(self):
        for g in self.graphs.values():g.clear()
        self.graphs.clear()
