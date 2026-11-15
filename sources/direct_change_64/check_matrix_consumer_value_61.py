"""CPU tests of full backing-storage restoration and causal score invariants."""
import json
from pathlib import Path
import torch
from matrix_consumer_value_61 import HostTree, affinity_from_samples, parent_history_indices
from launch_facts import digest_file


def main():
    assert not torch.cuda.is_initialized()
    a=torch.arange(120,dtype=torch.float32).reshape(10,12)
    root={'views':[a[:,::2],a[2:5]],'metadata':{'step':7},'alias':a[:,::2]}
    fork=HostTree(root)
    assert fork.bytes==a.untyped_storage().nbytes()
    a.fill_(-1);root['views'].append(None);root['metadata']['step']=90;root['alias']=None
    fork.restore()
    assert torch.equal(a,torch.arange(120,dtype=torch.float32).reshape(10,12))
    assert len(root['views'])==2 and root['metadata']['step']==7 and torch.equal(root['alias'],a[:,::2])
    fp8=torch.randn(17,23).to(torch.float8_e4m3fn);original=fp8.view(torch.uint8).clone()
    snap=HostTree({'fp8':fp8});fp8.view(torch.uint8).zero_();snap.restore()
    assert torch.equal(fp8.view(torch.uint8),original)
    for slot in range(19):
        indices=parent_history_indices(dict(k=torch.empty(1,8505,24,128,device='meta'),local_end_index=8505,ring_slot=slot))
        assert len(indices)==len(set(indices))==304
        assert all(i//405 not in (0,slot+1) for i in indices)
        assert sum(i//405==20 for i in indices)==16
    q=torch.ones(16,24,128);k=torch.zeros(304,24,128)
    uniform=float(affinity_from_samples(q,k))
    assert abs(uniform-1/19)<1e-7
    k[-16:]=1;high=float(affinity_from_samples(q,k));k[-16:]=-1;low=float(affinity_from_samples(q,k))
    assert 0<=low<uniform<high<=1
    assert not torch.cuda.is_initialized()
    result=dict(status='passed_CPU_storage_and_causal_score_checks',
        alias_and_complete_backing_restore=True,FP8_bytes_restored=True,ring_positions_checked=19,
        uniform_history_score=uniform,parent_affinity_monotonic=True,
        CUDA_initialized=False,source_sha256=digest_file(__file__),
        implementation_sha256=digest_file(Path(__file__).with_name('matrix_consumer_value_61.py')),
        GPU_full_continuation_and_restoration='pending')
    path=Path('/home/ws/work/kv_video_exp/research/Matrix_Consumer_Value_61_CPU_checks.json')
    assert not path.exists();path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
