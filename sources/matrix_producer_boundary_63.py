"""Actual layer20 clean K/V from the already-computed parent prefix.

Both prefixes use the qualified original arithmetic and runtime bindings.
The extra producer work is on A's stream and must finish before the decision
event. It never writes the shared model KV. No score or quality gate is here.
"""
import torch
from matrix_consumer_query_59_r1 import ConsumerQueryPair, QueryGraph


class ProducerBoundaryPair(ConsumerQueryPair):
    def __init__(self, gen, kv, cross):
        super().__init__(gen, kv, cross)
        self.producer = QueryGraph(gen.model.blocks[20], self.runtime_hooks)
        self.producer_ready = torch.cuda.Event()
        self.parent_query = None

    @torch.no_grad()
    def execute(self, calls, mode, record_events=False):
        if mode in ('wavefront_full', 'query_full', 'query_skip_upper'):
            self.parent_query = None
            return super().execute(calls, mode, record_events)
        assert mode in ('producer_query_full', 'producer_query_skip_upper')
        root=torch.cuda.current_stream();a=self.streams['A'];b=self.streams['B']
        origin=torch.cuda.Event(enable_timing=record_events);origin.record(root)
        a.wait_event(origin);b.wait_event(origin);spans=[]
        def mark(role,group,stream,fn):
            begin=end=None
            if record_events:
                begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record(stream)
            result=fn()
            if record_events:end.record(stream);spans.append((role,group,begin,end))
            return result
        with torch.autocast('cuda',dtype=torch.bfloat16):
            with torch.cuda.stream(a):sa=self.prepare(calls['A'])
            with torch.cuda.stream(b):sb=self.prepare(calls['B'])
            for g in (0,1):
                with torch.cuda.stream(a):
                    mark('A',g,a,lambda:self.group('A',g,sa));self.events[g].record(a)
                with torch.cuda.stream(b):
                    b.wait_event(self.events[g]);mark('B',g,b,lambda:self.group('B',g,sb))
            # A's complete layer19 activation is live in its own graph pool.
            # This prologue may overlap B's prefix; actual resource cost remains.
            with torch.cuda.stream(a):
                self.parent_query=mark('producer',20,a,lambda:self.producer.run(sa))
                self.producer_ready.record(a)
            with torch.cuda.stream(b):
                self.early=mark('query',20,b,lambda:self.query.run(sb))
                b.wait_event(self.producer_ready)
                self.query_ready.record(b)
            if mode=='producer_query_full':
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

    def capture_counts(self):
        return (self.captures(),self.query.captures,self.producer.captures)

    def clear(self):
        self.producer.clear()
        super().clear()
