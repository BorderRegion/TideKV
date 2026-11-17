"""CPU lifecycle test with real KV, TF sampler, camera encoder and decoder block.

The transformer flow is a deterministic small surrogate, not trained inference.
This exercises restoration and its omissions; it provides no GPU/FPS/Q result.
"""
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from flashdreams.core.attention import BlockKVCache
from flashdreams.infra.diffusion.scheduler.fm import FlowMatchSchedulerConfig
from flashdreams.recipes.taehv.impl import MemBlock, TAEHVCache
from flashdreams.recipes.wan.autoencoder.i2v import WanI2VCtrlEncoderConfig
from flashdreams.recipes.wan.pipeline import WanInferencePipelineCache
from lingbot.impl.encoder.camctrl import (I2VCamCtrlEncoder, I2VCamCtrlEncoderCache,
    CamCtrlInput, I2VCamCtrlInput)
from lingbot.impl.transformer.impl.modules import CamCtrlBlockCache
from prepared_lingbot_image_01 import PreparedImageEncoder
from lingbot_chunk_forcing_v2_95 import SpeculativeForcing, SelectedKV
from lingbot_chunk_retry_95 import FreshRetryCheckpoint


FRAMES=4
TOKENS=16
BOOTSTRAP=5

@dataclass
class TinyCache:
    network_cache: object
    reference_noise_bank: object
    network_cache_uncond: object = None
    autoregressive_index: int = -1
    camera_cache_chunk_idx: int = -1
    rope_freqs: object = None

    def start(self,index):
        self.autoregressive_index=index
        self.rope_freqs=torch.tensor([index],dtype=torch.float32)
        for b in self.network_cache.block_caches:b.before_update(index)

    def finalize(self,index):
        for b in self.network_cache.block_caches:b.after_update(index)


def make():
    torch.manual_seed(95)
    rng=torch.Generator().manual_seed(95)
    kv=BlockKVCache(k_shape=(1,72,2,4),v_shape=(1,72,2,4),seq_dim=1,
                   chunk_size=TOKENS,window_size=48,sink_size=24,device='cpu',dtype=torch.float32)
    kv._k.zero_();kv._v.zero_()
    block=CamCtrlBlockCache(self_attn=kv,cross_attn=None,reuse_key_history=True)
    tc=TinyCache(SimpleNamespace(block_caches=[block]),torch.randn(40,1,TOKENS,8,generator=rng))
    image=torch.ones(1,3,8,8)
    bank=torch.arange(4*16).reshape(4,16,1,1).float()*.001
    bank[-1]=bank[-2]
    encoder=I2VCamCtrlEncoder.__new__(I2VCamCtrlEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.i2v_encoder=PreparedImageEncoder(WanI2VCtrlEncoderConfig(),image,bank)
    cache=WanInferencePipelineCache(transformer_cache=tc,
        encoder_cache=encoder.initialize_autoregressive_cache(),
        decoder_cache=TAEHVCache(dec_state={id(DECODER):torch.zeros(1,1,8,2,2)}))
    scheduler=FlowMatchSchedulerConfig(denoising_timesteps=[1000,750,500,250],
                                      reference_sampling=True).setup()
    transformer=SimpleNamespace(_predict_flow=None,predict_flow=None)
    method=SpeculativeForcing(transformer,scheduler,mode='forced',height=2,width=2,frames=FRAMES)
    pipeline=SimpleNamespace(encoder=encoder,diffusion_model=SimpleNamespace(rng=rng))
    return pipeline,cache,method


@torch.no_grad()
def generate(p,c,m,index,angle=0.):
    assert c.autoregressive_index is None or c.autoregressive_index==index-1
    c.autoregressive_index=index
    count=4*FRAMES-(3 if index==0 else 0)
    pixels=torch.zeros(count,3,8,8)
    if index==0:pixels[:1]=p.encoder.i2v_encoder.image
    poses=torch.eye(4).repeat(count,1,1)
    poses[:,0,3]=index*.01+angle
    camera=CamCtrlInput(poses=poses,intrinsics=torch.tensor([1.,1.,.5,.5]).repeat(count,1),world_scale=1.)
    encoded=p.encoder(I2VCamCtrlInput(i2v=pixels,camctrl=camera),index,c.encoder_cache)
    tc=c.transformer_cache;tc.start(index);b=tc.network_cache.block_caches[0]
    if tc.camera_cache_chunk_idx!=index:
        b.camera_scale=encoded.plucker.float().square().mean()+angle
        tc.camera_cache_chunk_idx=index
    def flow(noisy,timestep):
        k=noisy.reshape(1,TOKENS,2,4)
        if m.active.numel()==TOKENS:b.self_attn.update(k,-k*.7)
        else:SelectedKV(b.self_attn,m.active,True).update(k,-k*.7)
        # Every semantic input contributes so missed restoration is observable.
        context=b.self_attn.cached_v().mean()+b.key_history_sum.mean()*.001
        return noisy*.01+context*.001+b.camera_scale*.01
    clean=m.sample(tc.reference_noise_bank[index],flow,p.diffusion_model.rng)
    x=clean.reshape(1,FRAMES,4,8).permute(0,1,3,2).reshape(FRAMES,8,2,2)
    rgb=DECODER.cache_step(x,c.decoder_cache.dec_state,1)
    c.final_state=clean
    return rgb.clone(),clean.clone()


def finalize(c,index):
    k=c.final_state.reshape(1,TOKENS,2,4)
    c.transformer_cache.network_cache.block_caches[0].self_attn.update(k,-k*.7)
    c.transformer_cache.finalize(index)


def equal_pair(a,b):return all(torch.equal(x,y) for x,y in zip(a,b))


def bootstrap():
    p,c,m=make()
    for i in range(BOOTSTRAP):generate(p,c,m,i);finalize(c,i)
    return p,c,m

