"""One frozen sampled-attention change diagnostic; no online policy or Q bound."""
import math
import numpy as np
import torch
from matrix_consumer_value_61 import SAMPLE_POSITIONS, parent_history_indices


def direct_change(q, old_k, old_v, new_parent_k, new_parent_v):
    """Float64 CPU diagnostic, replacing only the sampled final parent block."""
    q,k,v,nk,nv=[np.asarray(x,dtype=np.float64) for x in (q,old_k,old_v,new_parent_k,new_parent_v)]
    assert q.shape==(16,24,128) and k.shape==v.shape==(304,24,128)
    assert nk.shape==nv.shape==(16,24,128)
    updated_k=k.copy();updated_v=v.copy()
    updated_k[-16:]=nk;updated_v[-16:]=nv
    def affinity(keys):
        logits=np.matmul(q.transpose(1,0,2),keys.transpose(1,2,0))/math.sqrt(128)
        logits-=logits.max(axis=-1,keepdims=True)
        a=np.exp(logits);return a/a.sum(axis=-1,keepdims=True)
    a=affinity(k);an=affinity(updated_k)
    old=np.matmul(a,v.transpose(1,0,2))
    new=np.matmul(an,updated_v.transpose(1,0,2))
    value_term=np.matmul(an,(updated_v-v).transpose(1,0,2))
    key_term=np.matmul(an-a,v.transpose(1,0,2))
    delta=new-old
    assert np.allclose(delta,value_term+key_term,atol=1e-12,rtol=1e-10)
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    result=dict(score=rms(delta),value_term_rms=rms(value_term),key_term_rms=rms(key_term),
                old_output_rms=rms(old),new_output_rms=rms(new))
    assert all(np.isfinite(x) for x in result.values())
    return result


class ChangeWitness:
    """Owned CPU evidence gathered before the upper-parent maintenance decision.

    Producer readiness is explicitly awaited before reading its scratch. CPU
    copies are diagnostic and excluded from any deployment-cost claim.
    """
    def __init__(self,runner,parent_position):
        self.runner=runner;self.parent_position=parent_position
        self.original=runner.query.run;self.raw=None;self.indices=None

    def run(self,state):
        q=self.original(state)
        torch.cuda.current_stream().wait_event(self.runner.producer_ready)
        cache=self.runner.kv[20]
        assert cache['global_end_index']==(self.parent_position+1)*405
        assert self.raw is None
        indices=parent_history_indices(cache);self.indices=indices
        k,v=self.runner.producer.entry[3:5]
        self.raw=dict(query=q[0,list(SAMPLE_POSITIONS)].cpu(),
            keys=cache['k'][0,indices].cpu(),values=cache['v'][0,indices].cpu(),
            new_parent_k=k[0,list(SAMPLE_POSITIONS)].cpu(),
            new_parent_v=v[0,list(SAMPLE_POSITIONS)].cpu())
        return q

    def install(self):self.runner.query.run=self.run
    def close(self):self.runner.query.run=self.original
