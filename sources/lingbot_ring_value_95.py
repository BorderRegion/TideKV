"""Exact logical Vread from circular physical storage in the pinned Lingbot runtime.

Klayout/centering, freshness, noise, stopping decisions and attention order stay
native. Generic layout optimization; no claim of ROBexclusive novelty.
"""
import copy
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from flashdreams.core.attention.kvcache import BlockKVCache
from flashdreams.core.attention.rope import apply_rope_freqs
from flashdreams.accelerated.multi_head_attention.triton import flash_attention_2_tma
from flashdreams.accelerated.multi_head_attention.triton.scaled_fp8_attention import _quantize_qk_rows, _quantize_value_channels
from lingbot.impl.transformer.impl.modules import OptimizedSelfAttention, _rowwise_fp8_linear
from lingbot_bucketed_forcing_95 import BucketedForcing, BucketedKV, bucket_size, pad_last

@triton.jit
def quantize_ring(value_ptr,output_ptr,scale_ptr,offset_ptr,
                  stride_b:tl.constexpr,stride_h:tl.constexpr,stride_d:tl.constexpr,
                  LENGTH:tl.constexpr,PADDED:tl.constexpr,HEADS:tl.constexpr,DIM:tl.constexpr,
                  SINK:tl.constexpr,WINDOW:tl.constexpr,BLOCK:tl.constexpr):
    channel=tl.program_id(0)
    batch=channel//(HEADS*DIM);head=(channel//DIM)%HEADS;feature=channel%DIM
    sequence=tl.arange(0,BLOCK)
    offset=tl.load(offset_ptr)
    physical=tl.where(sequence<SINK,sequence,SINK+(sequence-SINK+offset)%WINDOW)
    values=tl.load(value_ptr+batch*stride_b+head*stride_h+feature*stride_d+physical,
                   mask=sequence<LENGTH,other=0.).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(values),axis=0)/2.,1.1754943508222875e-38)
    quantized=tl.maximum(tl.minimum(libdevice.div_rn(values,scale),448.),-448.)
    tl.store(output_ptr+channel*PADDED+sequence,quantized,mask=sequence<LENGTH)
    tl.store(scale_ptr+channel,scale)

def quantize(value,offset,sink,window):
    b,n,h,d=value.shape
    assert value.stride(1)==1 and n==sink+window and n<=32768
    padded=triton.cdiv(n,64)*64
    out=torch.empty((b,h,d,padded),device=value.device,dtype=torch.float8_e4m3fn)[...,:n].permute(0,3,1,2)
    scale=torch.empty((b,1,h,d),device=value.device,dtype=torch.float32)
    quantize_ring[(b*h*d,)](value,out,scale,offset,value.stride(0),value.stride(2),value.stride(3),
                           n,padded,h,d,sink,window,triton.next_power_of_2(n),num_warps=16)
    return out,scale

@triton.jit
def reorder_quantized(value_ptr,output_ptr,offset_ptr,
                      LENGTH:tl.constexpr,PADDED:tl.constexpr,SINK:tl.constexpr,
                      WINDOW:tl.constexpr,BLOCK:tl.constexpr):
    channel=tl.program_id(0);sequence=tl.arange(0,BLOCK);offset=tl.load(offset_ptr)
    physical=tl.where(sequence<SINK,sequence,SINK+(sequence-SINK+offset)%WINDOW)
    bits=tl.load(value_ptr+channel*PADDED+physical,mask=sequence<LENGTH,other=0)
    tl.store(output_ptr+channel*PADDED+sequence,bits,mask=sequence<LENGTH)


def quantize_any_layout(value,offset,sink,window):
    if value.stride(1)==1:return quantize(value,offset,sink,window)
    # Inductor may materialize an indexed-write temporary in sequence-major
    # layout. Native quantization handles it efficiently. Per-channel max is
    # permutation invariant; reorder the resulting FP8 bits without rerounding.
    physical,scale=_quantize_value_channels(value,scale_max=2.,transpose_output=True)
    b,n,h,d=physical.shape;padded=triton.cdiv(n,64)*64
    out=torch.empty((b,h,d,padded),device=value.device,dtype=torch.float8_e4m3fn)[...,:n].permute(0,3,1,2)
    assert physical.stride(1)==1 and physical.stride(3)==padded
    reorder_quantized[(b*h*d,)](physical.view(torch.uint8),out.view(torch.uint8),offset,
        n,padded,sink,window,triton.next_power_of_2(n),num_warps=16)
    return out,scale


@torch.library.custom_op("tidekv95::ring_v_sage",mutates_args=())
def ring_sage(query:torch.Tensor,key:torch.Tensor,value:torch.Tensor,offset:torch.Tensor,
              sink:int,window:int,key_mean:torch.Tensor|None=None)->torch.Tensor:
    query=query.contiguous();key=key.contiguous()
    assert key.shape[1]<=32768
    q,qs=_quantize_qk_rows(query,block_size=128)
    mean=key.mean(dim=1,keepdim=True) if key_mean is None else key_mean
    k,ks=_quantize_qk_rows(key,mean,block_size=64)
    if value.shape[1]<sink+window:
        v,vs=_quantize_value_channels(value,scale_max=2.,transpose_output=True)
    else:
        v,vs=quantize_any_layout(value,offset,sink,window)
    return flash_attention_2_tma(q,k,v,scale=None,output_dtype=query.dtype,
        query_scale=qs,key_scale=ks,value_scale=vs,query_scale_block=128,key_scale_block=64,use_fp16_pv=True)


@ring_sage.register_fake
def ring_sage_fake(query,key,value,offset,sink,window,key_mean=None):
    return torch.empty_like(query)


class RingMetadata:
    def __init__(self,cache):
        self.chunk=cache.chunk_size;self.sink=cache.sink_size;self.window=cache.window_size
        assert self.chunk==1560 and self.sink==6*self.chunk and self.window==12*self.chunk
        self.arange=torch.arange(self.chunk,device=cache._v.device,dtype=torch.int64)
        self.positions=self.arange.clone()
        self.offset=torch.zeros((),device=cache._v.device,dtype=torch.int32)
        self.index=None

    def prepare(self,index):
        if index==self.index:return
        assert self.index is None or index==self.index+1,(self.index,index)
        if index<6:start=index*self.chunk
        else:start=self.sink+((index-6)%12)*self.chunk
        offset=0 if index<18 else ((index-17)%12)*self.chunk
        self.positions.copy_(self.arange+start);self.offset.fill_(offset)
        self.index=index


class RingVCache(BlockKVCache):
    def __init__(self,original,metadata):
        self.__dict__.update(original.__dict__)
        assert self.seq_dim==1 and self._v.stride(1)==1
        self.v_ring_meta=metadata

    def _roll_local_window_left(self,shift_size):
        assert shift_size==self.chunk_size and self._n_cached==self.sink_size+self.window_size
        self._k[:,self.sink_size:-shift_size].copy_(self._k[:,self.sink_size+shift_size:].clone())
        # Vrows retain their physical addresses; only the expired chunk is reused.
        self._n_cached=self.sink_size+self.window_size

    def before_update(self,index):
        super().before_update(index)
        self.v_ring_meta.prepare(index)

    def _write_current_chunk(self,k,v):
        start,end=self._current_write_bounds()
        assert end-start==self.chunk_size
        self._k[:,start:end].copy_(k)
        index=self._curr_chunk_idx
        v_start=index*self.chunk_size if index<6 else self.sink_size+((index-6)%12)*self.chunk_size
        self._v[:,v_start:v_start+self.chunk_size].copy_(v)


class RingSelfAttention(OptimizedSelfAttention):
    def forward(self,x,kv_cache,rope_freqs,key_history_sum=None):
        if not hasattr(kv_cache,'v_ring_meta'):
            return super().forward(x,kv_cache,rope_freqs,key_history_sum)
        assert self.attention_backend=='sage' and self.use_tma
        batch_shape=x.shape[:-2];sequence_length=x.shape[-2]
        qkv=_rowwise_fp8_linear(self.fused_qkv,x)
        q,k,v=qkv.chunk(3,dim=-1)
        head_shape=(-1,sequence_length,self.n_heads,self.head_dim)
        q=self.norm_q(q).reshape(head_shape);k=self.norm_k(k).reshape(head_shape);v=v.reshape(head_shape)
        q=apply_rope_freqs(q,rope_freqs,interleaved=True)
        k=apply_rope_freqs(k,rope_freqs,interleaved=True)
        kv_cache.update(k,v)
        key=kv_cache.cached_k();key_mean=None
        if key_history_sum is not None:
            key_mean=((key_history_sum+k.sum(dim=1,keepdim=True,dtype=torch.float32))/key.shape[1]).to(key.dtype)
        meta=kv_cache.v_ring_meta
        output=ring_sage(q,key,kv_cache.cached_v(),meta.offset,meta.sink,meta.window,key_mean)
        output=output.reshape(batch_shape+(sequence_length,self.inner_dim))
        return _rowwise_fp8_linear(self.quantized_output,output)


class RingSelectedKV(BucketedKV):
    def __init__(self,base,active,dense):
        super().__init__(base,active,dense)
        self.v_ring_meta=base.v_ring_meta

    def update(self,k,v):
        count=self.active.numel()
        self.base._k.index_copy_(1,self.positions,k[:,:count])
        positions=self.v_ring_meta.positions.index_select(0,self.active)
        self.base._v.index_copy_(1,positions,v[:,:count])


class RingSelectedCache:
    def __init__(self,original,active,size):
        self.block_caches=[]
        for block in original.block_caches:
            selected=copy.copy(block)
            selected.self_attn=RingSelectedKV(block.self_attn,active,False)
            selected.reuse_key_history=False
            selected.camera_scale=pad_last(block.camera_scale.index_select(-2,active),size,-2)
            selected.camera_shift=pad_last(block.camera_shift.index_select(-2,active),size,-2)
            self.block_caches.append(selected)

    def __getitem__(self,index):return self.block_caches[index]


class RingForcing(BucketedForcing):
    def predict(self,*,network_input,timestep,cache,autoregressive_index,network_extra_kwargs,uncond):
        assert not uncond
        if self.active is None or self.active.numel()==network_input.shape[-2]:
            return self.native_predict(network_input=network_input,timestep=timestep,cache=cache,
                autoregressive_index=autoregressive_index,network_extra_kwargs=network_extra_kwargs,uncond=uncond)
        assert not self.dense
        active=self.active;size=bucket_size(active.numel(),network_input.shape[-2])
        selected=RingSelectedCache(cache.network_cache,active,size)
        x=pad_last(network_input.index_select(-2,active),size,-2)
        rope=pad_last(cache.rope_freqs.index_select(0,active),size,0)
        network=self.transformer._select_network(autoregressive_index,uncond=False)
        flow=network(x=x,timesteps=timestep,cache=selected,rope_freqs=rope,
            current_chunk_idx=autoregressive_index,eager_mode=False,**network_extra_kwargs)
        result=flow.new_zeros((*network_input.shape[:-1],flow.shape[-1]))
        result.index_copy_(-2,active,flow.narrow(-2,0,active.numel()))
        return result


def install_attention(transformer):
    network=getattr(transformer.network,'_orig_mod',transformer.network)
    for block in network.blocks:
        if isinstance(block.self_attn,RingSelfAttention):continue
        assert type(block.self_attn) is OptimizedSelfAttention
        block.self_attn.__class__=RingSelfAttention


def install_cache(cache):
    assert cache.network_cache_uncond is None
    blocks=cache.network_cache.block_caches
    meta=RingMetadata(blocks[0].self_attn)
    for block in blocks:
        assert type(block.self_attn) is BlockKVCache and block.self_attn._prev_chunk_idx==-1
        block.self_attn=RingVCache(block.self_attn,meta)
    return meta


def logical_value_cpu(kv):
    value=kv._v.cpu();valid=kv._n_cached
    if not hasattr(kv,'v_ring_meta') or valid<kv.sink_size+kv.window_size:return value[:,:valid]
    index=kv.v_ring_meta.index
    offset=0 if index<18 else ((index-17)%12)*kv.chunk_size
    if offset==0:return value
    sink=kv.sink_size
    return torch.cat([value[:,:sink],value[:,sink+offset:],value[:,sink:sink+offset]],dim=1)


def cpu_checks():
    torch.set_num_threads(1)
    shape=(1,28080,1,2)
    def create():
        kv=BlockKVCache(k_shape=shape,v_shape=shape,seq_dim=1,chunk_size=1560,
                        sink_size=9360,window_size=18720,device='cpu',dtype=torch.float32)
        kv._v=torch.zeros((1,1,2,28080)).permute(0,3,1,2)
        kv._k.zero_()
        return kv
    native=create();original=create();ring=RingVCache(original,RingMetadata(original))
    checks=0
    for index in range(34):
        for repeat in range(3):
            native.before_update(index);ring.before_update(index)
            k=torch.arange(3120,dtype=torch.float32).reshape(1,1560,1,2)+index*10000+repeat*100
            v=-k
            native.update(k,v);ring.update(k,v)
            active=torch.tensor([0,17,1559]);small=torch.full((1,128,1,2),float(index+repeat))
            BucketedKV(native,active,False).update(small,-small)
            RingSelectedKV(ring,active,False).update(small,-small)
            native.after_update(index);ring.after_update(index)
            assert torch.equal(native._k,ring._k),(index,repeat,'K')
            assert torch.equal(native._v[:,:native._n_cached],logical_value_cpu(ring)),(index,repeat,'V')
            assert native._n_cached==ring._n_cached and native._prev_chunk_idx==ring._prev_chunk_idx
            checks+=1
    assert not torch.cuda.is_initialized()
    return dict(status='passed',cache_transition_checks=checks,chunks=34,updates_per_chunk=3,
                sparse_current_tail_and_dummy_discard_checked=True,all12wraps_checked=True,
                GPU_initialized=False)
