"""Bound sparse-query shapes for deployable TF execution; shared by all arms.

Pad only query-side work, duplicating the last active token and its conditions.
Dummy rows never update KV, enter the verifier, or become generated output.
Bucket width128 follows the existing Sage Q quantization block, not a tuned
quality/scene parameter. Padding has a real compute cost, which is reported.
"""
import copy
import torch
from lingbot_speculative_forcing_95 import SpeculativeForcing, SelectedKV
from lingbot_tf_version_bank_95 import VersionBankForcing


def bucket_size(count, total=1560):
    assert 0 <= count <= total
    return min(total, ((count+127)//128)*128)


def pad_last(x, length, dim):
    current = x.shape[dim]
    assert 0 < current <= length
    if current == length:
        return x
    shape = list(x.shape)
    shape[dim] = length-current
    last = x.narrow(dim,current-1,1).expand(shape)
    return torch.cat([x,last],dim=dim)


class BucketedKV(SelectedKV):
    def update(self,k,v):
        count = self.active.numel()
        # Discard dummy projections before writing the actual current tail.
        self.base._k.index_copy_(1,self.positions,k[:,:count])
        self.base._v.index_copy_(1,self.positions,v[:,:count])


class BucketedCache:
    def __init__(self,original,active,size):
        self.block_caches=[]
        for block in original.block_caches:
            selected=copy.copy(block)
            selected.self_attn=BucketedKV(block.self_attn,active,False)
            selected.reuse_key_history=False
            selected.camera_scale=pad_last(block.camera_scale.index_select(-2,active),size,-2)
            selected.camera_shift=pad_last(block.camera_shift.index_select(-2,active),size,-2)
            self.block_caches.append(selected)

    def __getitem__(self,index):
        return self.block_caches[index]


class BucketedForcing(SpeculativeForcing):
    def predict(self,*,network_input,timestep,cache,autoregressive_index,
                network_extra_kwargs,uncond):
        assert not uncond
        if self.active is None or self.active.numel()==network_input.shape[-2]:
            return self.native_predict(network_input=network_input,timestep=timestep,
                cache=cache,autoregressive_index=autoregressive_index,
                network_extra_kwargs=network_extra_kwargs,uncond=uncond)
        assert not self.dense
        active=self.active
        size=bucket_size(active.numel(),network_input.shape[-2])
        selected=BucketedCache(cache.network_cache,active,size)
        x=pad_last(network_input.index_select(-2,active),size,-2)
        rope=pad_last(cache.rope_freqs.index_select(0,active),size,0)
        network=self.transformer._select_network(autoregressive_index,uncond=False)
        flow=network(x=x,timesteps=timestep,cache=selected,rope_freqs=rope,
            current_chunk_idx=autoregressive_index,eager_mode=False,**network_extra_kwargs)
        result=flow.new_zeros((*network_input.shape[:-1],flow.shape[-1]))
        result.index_copy_(-2,active,flow.narrow(-2,0,active.numel()))
        return result

    def sample(self,initial_noise,predict_flow,rng=None):
        result=super().sample(initial_noise,predict_flow,rng)
        row=self.rows[-1]
        row['executed_tokens']=[bucket_size(n) for n in row['active_tokens']]
        row['mean_executed_steps']=sum(row['executed_tokens'])/1560
        return result


class BucketedVersionBankForcing(BucketedForcing,VersionBankForcing):
    pass


def cpu_checks():
    torch.set_num_threads(1)
    sizes={bucket_size(i) for i in range(1,1561)}
    assert len(sizes)==13 and 1560 in sizes
    assert all(i<=bucket_size(i)<i+128 for i in range(1,1561))
    x=torch.arange(15).reshape(5,3)
    y=pad_last(x,8,0)
    assert torch.equal(y[:5],x) and torch.equal(y[5:],x[-1:].expand(3,3))
    class Cache:
        seq_dim=1
        chunk_size=5
        def __init__(self):
            self._k=torch.arange(18).reshape(1,9,2).float()
            self._v=-self._k.clone()
        def _current_write_bounds(self):return 4,9
    cache=Cache()
    before_k,before_v=cache._k.clone(),cache._v.clone()
    active=torch.tensor([0,3])
    wrapper=BucketedKV(cache,active,False)
    k=torch.full((1,8,2),999.)
    v=-k
    k[:,:2]=torch.tensor([[[101.,102.],[103.,104.]]])
    v[:,:2]=-k[:,:2]
    wrapper.update(k,v)
    expected_k,expected_v=before_k.clone(),before_v.clone()
    expected_k[:,[4,7]]=k[:,:2];expected_v[:,[4,7]]=v[:,:2]
    assert torch.equal(cache._k,expected_k) and torch.equal(cache._v,expected_v)
    assert BucketedVersionBankForcing.sample is BucketedForcing.sample
    return dict(status='passed',query_buckets=sorted(sizes),
        dummy_queries_never_write_KV=True,unselected_and_history_rows_unchanged=True,
        exact_current_input_padding=True,max_extra_queries_per_call=127,GPU_runs=0)


if __name__=='__main__':
    import json
    print(json.dumps(cpu_checks()))
