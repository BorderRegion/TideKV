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
from lingbot_speculative_forcing_95 import SpeculativeForcing, SelectedKV
from lingbot_fresh_retry_95 import FreshRetryCheckpoint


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
                   chunk_size=4,window_size=48,sink_size=24,device='cpu',dtype=torch.float32)
    kv._k.zero_();kv._v.zero_()
    block=CamCtrlBlockCache(self_attn=kv,cross_attn=None,reuse_key_history=True)
    tc=TinyCache(SimpleNamespace(block_caches=[block]),torch.randn(40,1,4,8,generator=rng))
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
    method=SpeculativeForcing(transformer,scheduler,mode='forced',height=2,width=2)
    pipeline=SimpleNamespace(encoder=encoder,diffusion_model=SimpleNamespace(rng=rng))
    return pipeline,cache,method


@torch.no_grad()
def generate(p,c,m,index,angle=0.):
    assert c.autoregressive_index is None or c.autoregressive_index==index-1
    c.autoregressive_index=index
    count=1 if index==0 else 4
    pixels=p.encoder.i2v_encoder.image if index==0 else torch.zeros(count,3,8,8)
    poses=torch.eye(4).repeat(count,1,1)
    poses[:,0,3]=index*.01+angle
    camera=CamCtrlInput(poses=poses,intrinsics=torch.tensor([1.,1.,.5,.5]).repeat(count,1),world_scale=1.)
    encoded=p.encoder(I2VCamCtrlInput(i2v=pixels,camctrl=camera),index,c.encoder_cache)
    tc=c.transformer_cache;tc.start(index);b=tc.network_cache.block_caches[0]
    if tc.camera_cache_chunk_idx!=index:
        b.camera_scale=encoded.plucker.float().square().mean()+angle
        tc.camera_cache_chunk_idx=index
    def flow(noisy,timestep):
        k=noisy.reshape(1,4,2,4)
        if m.active.numel()==4:b.self_attn.update(k,-k*.7)
        else:SelectedKV(b.self_attn,m.active,True).update(k,-k*.7)
        # Every semantic input contributes so missed restoration is observable.
        context=b.self_attn.cached_v().mean()+b.key_history_sum.mean()*.001
        return noisy*.01+context*.001+b.camera_scale*.01
    clean=m.sample(tc.reference_noise_bank[index],flow,p.diffusion_model.rng)
    x=clean.transpose(1,2).reshape(1,8,2,2)
    rgb=DECODER.cache_step(x,c.decoder_cache.dec_state,1)
    c.final_state=clean
    return rgb.clone(),clean.clone()


def finalize(c,index):
    k=c.final_state.reshape(1,4,2,4)
    c.transformer_cache.network_cache.block_caches[0].self_attn.update(k,-k*.7)
    c.transformer_cache.finalize(index)


def equal_pair(a,b):return all(torch.equal(x,y) for x,y in zip(a,b))


def bootstrap():
    p,c,m=make()
    for i in range(18):generate(p,c,m,i);finalize(c,i)
    return p,c,m


def main():
    global DECODER
    torch.set_num_threads(1);torch.manual_seed(95)
    DECODER=MemBlock(8,8,torch.nn.ReLU()).eval()
    reference=bootstrap();retained=bootstrap();rows=[]
    for i in range(18,34):
        p,c,m=retained
        identities={k:v.data_ptr() for k,v in c.decoder_cache.dec_state.items()}
        for attempt in range(3):
            check=FreshRetryCheckpoint(p,c,m,i)
            generate(p,c,m,i,angle=.4+attempt*.1)
            check.abort(poison_dead_tail=True)
            assert check.private_KV_copy_bytes==0
            assert {k:v.data_ptr() for k,v in c.decoder_cache.dec_state.items()}==identities
        wanted=generate(*reference,i,angle=.01*i)
        check=FreshRetryCheckpoint(p,c,m,i)
        actual=generate(p,c,m,i,angle=.01*i)
        assert equal_pair(wanted,actual),i
        finalize(reference[1],i);finalize(c,i);check.commit()
        left=reference[1].transformer_cache.network_cache.block_caches[0]
        right=c.transformer_cache.network_cache.block_caches[0]
        assert torch.equal(left.self_attn._k,right.self_attn._k)
        assert torch.equal(left.self_attn._v,right.self_attn._v)
        assert torch.equal(left.key_history_sum,right.key_history_sum)
        assert torch.equal(reference[0].diffusion_model.rng.get_state(),p.diffusion_model.rng.get_state())
        assert all(torch.equal(a,b) for a,b in zip(reference[2].history,m.history))
        assert reference[2].rows==m.rows
        assert reference[1].encoder_cache.i2v.position==c.encoder_cache.i2v.position
        assert reference[1].encoder_cache.i2v.next_index==c.encoder_cache.i2v.next_index
        assert torch.equal(reference[1].encoder_cache.camera_last_pose,c.encoder_cache.camera_last_pose)
        assert all(torch.equal(v,c.decoder_cache.dec_state[k]) for k,v in reference[1].decoder_cache.dec_state.items())
        rows.append(dict(index=i,rejected_attempts=3,RGB_and_latent_exact=True,
                         final_KV_RNG_TF_encoder_decoder_exact=True,
                         private_KV_copy_bytes=0,auxiliary_bytes=check.auxiliary_snapshot_bytes))
    negatives=[]
    for omission in ['rng','decoder','encoder_counter','camera_modulation','TF_history']:
        p,c,m=bootstrap();control=bootstrap();wanted=generate(*control,18,angle=.2)
        chk=FreshRetryCheckpoint(p,c,m,18);generate(p,c,m,18,angle=.8)
        dirty_rng=p.diffusion_model.rng.get_state().clone()
        dirty_decoder={k:v.clone() for k,v in c.decoder_cache.dec_state.items()}
        dirty_history=list(m.history)
        chk.abort(poison_dead_tail=True)
        if omission=='rng':p.diffusion_model.rng.set_state(dirty_rng)
        elif omission=='decoder':
            for k,v in dirty_decoder.items():c.decoder_cache.dec_state[k].copy_(v)
        elif omission=='encoder_counter':c.encoder_cache.i2v.next_index+=1
        elif omission=='camera_modulation':c.transformer_cache.camera_cache_chunk_idx=18
        elif omission=='TF_history':m.history=dirty_history
        detected=False
        try:
            actual=generate(p,c,m,18,angle=.2)
            detected=not equal_pair(wanted,actual) or len(m.history)!=len(control[2].history) or any(
                not torch.equal(a,b) for a,b in zip(m.history,control[2].history))
        except (AssertionError,ValueError):detected=True
        assert detected,omission
        negatives.append(omission)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='passed_CPU_auxiliary_lifecycle',rows=rows,rejected_attempts=48,
        negative_omissions_detected=negatives,source_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
        for n in ['check_lingbot_fresh_state_95.py','lingbot_fresh_retry_95.py']},
        real_components=['BlockKVCache','CamCtrlBlockCache history sum','SpeculativeForcing forced-mask sampler',
                         'PreparedImageEncoder','I2VCamCtrlEncoder camera anchors','TAEHV MemBlock'],
        surrogate='Tiny deterministic flow instead of the trained transformer; CPU tiny shapes. No GPU inference or performance/quality claim.',
        contract='Mature history only; reject after generate and before clean finalize, same-position dense-first retry, newly arrived camera inputs allowed.',
        remaining=['Full trained-model same-parent retry qualification','GPU costs and same-contract strong controls'])))


if __name__=='__main__':
    with torch.no_grad():main()
