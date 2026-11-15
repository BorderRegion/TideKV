"""CPU import and causal-event graph checks, prior to GPU qualification."""
import json
from pathlib import Path
import torch
from launch_facts import digest_file
from matrix_consumer_query_59_r1 import AST_PROOF,ConsumerQueryPair
from matrix_producer_boundary_63 import ProducerBoundaryPair


def main():
    assert not torch.cuda.is_initialized()
    assert issubclass(ProducerBoundaryPair,ConsumerQueryPair)
    assert AST_PROOF['original_arithmetic_AST_unchanged']
    orders=[]
    for full in (False,True):
        deps={'A0':set(),'A1':{'A0'},'B0':{'A0'},'B1':{'B0','A1'},
              'producer':{'A1'},'query':{'B1'},'decision':{'producer','query'}}
        if full:deps['A2']={'decision'}
        deps['B2']={'A2'} if full else {'decision'}
        remaining={k:set(v) for k,v in deps.items()};done=[]
        while remaining:
            ready=sorted(k for k,v in remaining.items() if v.issubset(done))
            assert ready,'Cycle in declared event graph'
            for k in ready:done.append(k);del remaining[k]
        assert done.index('producer')<done.index('decision')<done.index('B2')
        assert done.index('query')<done.index('decision')
        orders.append(dict(full=full,topological_order=done))
    result=dict(status='passed_CPU_import_and_declared_dependency_checks',source_sha256=digest_file(__file__),
        implementation_sha256=digest_file(Path(__file__).with_name('matrix_producer_boundary_63.py')),
        original_prefix_AST=AST_PROOF,declared_event_orders=orders,CUDA_initialized=False,
        native_KV_exactness_and_actual_event_order='pending_GPU')
    p=Path('/home/ws/work/kv_video_exp/research/Matrix_Producer_Boundary_63_CPU_checks.json');assert not p.exists()
    p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
