"""Observe the actual next-layer query before child KV placement.

This is a fixed-decision mechanism probe, not a learned selector or quality gate.
The prefix is extracted from the pinned original function; its only cache writes
go to owned scratch. The original block later executes unchanged.
"""
import ast
import copy
import inspect
from functools import partial
import torch
from matrix_game.inference.rtx5090 import block as original_block
from matrix_causal_wavefront_01 import CausalWavefront


def extracted_functions():
    source = inspect.getsource(original_block.fused_block)
    node = ast.parse(source).body[0]
    cuts = [i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
            and n.value.func.id == 'qk_rms_rope']
    assert len(cuts) == 1
    cut = cuts[0]
    prefix = copy.deepcopy(node)
    prefix.name = 'early_query_prefix'
    prefix.body = prefix.body[:cut+1] + [ast.Return(ast.Name('q', ast.Load()))]
    observed = copy.deepcopy(node)
    observed.name = 'observed_fused_block'
    observed.args.kwonlyargs.append(ast.arg(arg='query_observer'))
    observed.args.kw_defaults.append(ast.Constant(None))
    observer = ast.parse('if query_observer is not None:\n    query_observer(q)').body[0]
    observed.body.insert(cut+1, observer)
    # All original arithmetic statements are retained in their original order.
    assert ast.dump(ast.Module(body=observed.body[:cut+1]+observed.body[cut+2:], type_ignores=[])) == ast.dump(ast.Module(body=node.body,type_ignores=[]))
    assert ast.dump(ast.Module(body=prefix.body[:-1],type_ignores=[])) == ast.dump(ast.Module(body=node.body[:cut+1],type_ignores=[]))
    namespace = vars(original_block).copy()
    compile_tree = ast.fix_missing_locations(ast.Module(body=[prefix, observed], type_ignores=[]))
    exec(compile(compile_tree, '<matrix_consumer_query_59>', 'exec'), namespace)
    return namespace[prefix.name], namespace[observed.name], dict(
        prefix_statements=cut+1, original_statements=len(node.body),
        normalized_query_ready_after_scratch_KV_writes=True,
        original_arithmetic_AST_unchanged=True)


EARLY_QUERY, OBSERVED_BLOCK, AST_PROOF = extracted_functions()


class QueryGraph:
    def __init__(self, block, runtime_hooks):
        self.block = block
        self.runtime_hooks = runtime_hooks
        self.entry = None
        self.captures = 0
        self.pool = torch.cuda.graph_pool_handle()
        self.capture_stream = torch.cuda.Stream()

    def run(self, state):
        if self.entry is None:
            x=state.x.clone(); e=state.e0.clone(); rotations=state.rotations.clone()
            b,s=x.shape[:2]; attn=self.block.self_attn
            k=x.new_empty(b,s,attn.num_heads,attn.head_dim); v=torch.empty_like(k)
            def execute():
                return EARLY_QUERY(self.block,x,e,rotations,k,v,0,s,0,None,None,**self.runtime_hooks)
            self.capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.capture_stream):execute()
            torch.cuda.current_stream().wait_stream(self.capture_stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,pool=self.pool,stream=self.capture_stream):q=execute()
            self.entry=(x,e,rotations,k,v,q,graph);self.captures+=1
        x,e,rotations,k,v,q,graph=self.entry
        x.copy_(state.x);e.copy_(state.e0);rotations.copy_(state.rotations)
        graph.replay()
        return q

    def clear(self):
        torch.cuda.synchronize();self.entry=None


class ConsumerQueryPair(CausalWavefront):
    def __init__(self,gen,kv,cross):
        super().__init__(gen,kv,cross,10)
        assert len(kv)==30 and len(self.ranges)==3
        bound=gen.graphs.block_fn
        assert isinstance(bound,partial) and bound.func is original_block.fused_block and not bound.args
        self.runtime_hooks=dict(bound.keywords)
        assert set(self.runtime_hooks)=={'project_qkv','self_attention','cross_attention'}
        self.query=QueryGraph(gen.model.blocks[20],self.runtime_hooks)
        k=kv[20]['k'];self.observed_q=k.new_empty(1,405,24,128)
        self.query_ready=torch.cuda.Event()
        self.early=None
        self.observe(False)

    def observe(self,enabled):
        graph=self.graphs['B',2]
        if len(graph):graph.clear()
        graph._pool=self.pools['B'];graph._stream=self.capture_streams['B']
        if enabled:
            target=self.gen.model.blocks[20]
            def wrapper(block,*args,**kwargs):
                if block is target:
                    return OBSERVED_BLOCK(block,*args,**{**self.runtime_hooks,**kwargs},
                        query_observer=self.observed_q.copy_)
                return self.gen.graphs.block_fn(block,*args,**kwargs)
            graph.block_fn=wrapper
        else:graph.block_fn=self.gen.graphs.block_fn

    @torch.no_grad()
    def execute(self,calls,mode,record_events=False):
        assert mode in ('wavefront_full','deferred_full','query_full','query_skip_upper')
        if mode=='wavefront_full':
            self.early=None
            return super().run(calls,'wavefront_two_stream',record_events)
        root=torch.cuda.current_stream(); a=self.streams['A'];b=self.streams['B']
        origin=torch.cuda.Event(enable_timing=record_events);origin.record(root)
        a.wait_event(origin);b.wait_event(origin);spans=[]
        def mark(role,group,stream,fn):
            begin=end=None
            if record_events:
                begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record(stream)
            value=fn()
            if record_events:end.record(stream);spans.append((role,group,begin,end))
            return value
        with torch.autocast('cuda',dtype=torch.bfloat16):
            with torch.cuda.stream(a):sa=self.prepare(calls['A'])
            with torch.cuda.stream(b):sb=self.prepare(calls['B'])
            for g in (0,1):
                with torch.cuda.stream(a):
                    mark('A',g,a,lambda:self.group('A',g,sa));self.events[g].record(a)
                with torch.cuda.stream(b):
                    b.wait_event(self.events[g]);mark('B',g,b,lambda:self.group('B',g,sb))
            with torch.cuda.stream(b):
                self.early=mark('query',20,b,lambda:self.query.run(sb)) if mode.startswith('query_') else None
                self.query_ready.record(b)
            if mode!='query_skip_upper':
                with torch.cuda.stream(a):
                    a.wait_event(self.query_ready)
                    mark('A',2,a,lambda:self.group('A',2,sa));self.events[2].record(a)
                b.wait_event(self.events[2])
            with torch.cuda.stream(b):
                mark('B',2,b,lambda:self.group('B',2,sb))
                x=self.gen.model.head(sb.x,sb.e.unflatten(0,sb.timestep_shape).unsqueeze(2))
                result=self.gen._unpatchify(x,sb.grid)
        root.wait_stream(a);root.wait_stream(b)
        return result,origin,spans

    @torch.no_grad()
    def partial_serial_reference(self,calls):
        # Same parent prefix, no upper-parent writes, then complete child.
        # It is a cost opportunity bound, not a quality-qualified policy.
        with torch.autocast('cuda',dtype=torch.bfloat16):
            sa=self.prepare(calls['A'])
            for g in (0,1):self.group('A',g,sa)
            sb=self.prepare(calls['B'])
            for g in (0,1,2):self.group('B',g,sb)
            x=self.gen.model.head(sb.x,sb.e.unflatten(0,sb.timestep_shape).unsqueeze(2))
            return self.gen._unpatchify(x,sb.grid)

    def clear(self):
        self.query.clear();super().clear()
