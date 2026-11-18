"""Keep cache-index transitions outside compiled clean/first tensor graphs.

R55 eager semantics passed, but compiling all metadata mutations together
produced an undefined symbolic integer in Inductor's generated return tuple.
This keeps the same arithmetic batching and layer order, with two tensor
graphs separated by the real native retirement/roll hooks. No generated
compiler code, model precision, attention backend, or thresholds are patched.
"""
import torch
from torch import nn
from flashdreams.infra.compile import compile_module
from lingbot_clean_first_pair_95 import (
    prepare_hidden, camera_embedding, qkv_from_projection, write_and_attend,
    _rowwise_fp8_linear,
)


class PairPreparation(nn.Module):
    def __init__(self, network):
        super().__init__();self.network=network

    def forward(self,parent_x,child_x,parent_timestep,child_timestep,child_plucker):
        p,pe,ph=prepare_hidden(self.network,parent_x,parent_timestep)
        c,ce,ch=prepare_hidden(self.network,child_x,child_timestep)
        return p,pe,ph,c,ce,ch,camera_embedding(self.network,child_plucker)


class BeforeRoll(nn.Module):
    def __init__(self,block):
        super().__init__();self.block=block

    def forward(self,p,c,pe,ce,cache,parent_rope,child_rope):
        b=self.block;length=p.shape[-2]
        pm=(b.modulation+pe).chunk(6,dim=-2)
        cm=(b.modulation+ce).chunk(6,dim=-2)
        pin=b.norm1(p)*(1+pm[1])+pm[0]
        cin=b.norm1(c)*(1+cm[1])+cm[0]
        projected=_rowwise_fp8_linear(b.self_attn.fused_qkv,torch.cat([pin,cin],dim=-2))
        pp,cp=projected.split(length,dim=-2)
        pqkv=qkv_from_projection(b.self_attn,pp,length,parent_rope)
        cqkv=qkv_from_projection(b.self_attn,cp,length,child_rope)
        py=write_and_attend(b.self_attn,pqkv,cache,p.shape[:-2],length)
        return py,*cqkv


class AfterRoll(nn.Module):
    def __init__(self,block):
        super().__init__();self.block=block

    def forward(self,p,c,pe,ce,cache,child_camera,py,cq,ck,cv):
        b=self.block;length=p.shape[-2]
        pm=(b.modulation+pe).chunk(6,dim=-2)
        cm=(b.modulation+ce).chunk(6,dim=-2)
        cy=write_and_attend(b.self_attn,(cq,ck,cv),cache,p.shape[:-2],length)
        py,cy=_rowwise_fp8_linear(b.self_attn.quantized_output,
                                  torch.cat([py,cy],dim=-2)).split(length,dim=-2)
        p=p+py*pm[2];c=c+cy*cm[2]
        p=(1.0+cache.camera_scale)*p+cache.camera_shift
        b.prepare_camera_cache(child_camera,cache)
        c=(1.0+cache.camera_scale)*c+cache.camera_shift
        p=p+b.cross_attn(b.norm3(p),kv_cache=cache.cross_attn)
        c=c+b.cross_attn(b.norm3(c),kv_cache=cache.cross_attn)
        pin=b.norm2(p)*(1+pm[4])+pm[3]
        cin=b.norm2(c)*(1+cm[4])+cm[3]
        py,cy=b.ffn(torch.cat([pin,cin],dim=-2)).split(length,dim=-2)
        return p+py*pm[5],c+cy*cm[5]


class PairHead(nn.Module):
    def __init__(self,head):
        super().__init__();self.head=head

    def forward(self,p,ph,c,ch):
        return self.head(p,ph),self.head(c,ch)


class CleanFirstSplit:
    def __init__(self,network,*,dynamic=True,compiled=True):
        make=(lambda m:compile_module(m,dynamic=dynamic)) if compiled else (lambda m:m)
        self.prepare=make(PairPreparation(network))
        self.before=[make(BeforeRoll(b)) for b in network.blocks]
        self.after=[make(AfterRoll(b)) for b in network.blocks]
        self.head=make(PairHead(network.head))
        assert len(self.before)==len(self.after)==30

    def __call__(self,parent_x,child_x,parent_timestep,child_timestep,
                 cache,parent_rope,child_rope,child_plucker,parent_index):
        p,pe,ph,c,ce,ch,camera=self.prepare(parent_x,child_x,parent_timestep,
                                          child_timestep,child_plucker)
        for i,(before,after) in enumerate(zip(self.before,self.after)):
            bc=cache[i]
            assert bc.self_attn._curr_chunk_idx==parent_index
            carry=before(p,c,pe,ce,bc,parent_rope,child_rope)
            # Python metadata stays outside all compiled tensor functions.
            # The old-view attention has already been enqueued on this stream.
            bc.after_update(parent_index)
            bc.before_update(parent_index+1)
            p,c=after(p,c,pe,ce,bc,camera,*carry)
        return self.head(p,ph,c,ch)
