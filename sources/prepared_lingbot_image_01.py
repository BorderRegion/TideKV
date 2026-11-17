"""Exact known-image conditioning replay after a verified encoder fixed point."""
import dataclasses
import torch
from flashdreams.infra.encoder import StreamingVideoEncoder
from flashdreams.recipes.wan.autoencoder.i2v import I2VCtrl
from flashdreams.recipes.wan.autoencoder.vae import WanVAECache, WanVAEEncoder


@dataclasses.dataclass
class PreparedImageCache(WanVAECache):
    position: int = 0
    next_index: int = 0


class PreparedImageEncoder(StreamingVideoEncoder):
    def __init__(self, config, image, bank):
        super().__init__(config)
        assert bank.ndim == 4 and bank.shape[0] >= 3
        assert torch.equal(bank[-1], bank[-2])
        self.register_buffer('image',image.detach().clone())
        self.register_buffer('bank',bank.detach().clone())

    def initialize_autoregressive_cache(self):
        return PreparedImageCache()

    @property
    def temporal_compression_ratio(self):
        return 4

    @property
    def spatial_compression_ratio(self):
        return 8

    get_input_temporal_size = WanVAEEncoder.get_input_temporal_size
    get_output_temporal_size = WanVAEEncoder.get_output_temporal_size

    @torch.no_grad()
    def forward(self,input,autoregressive_index=0,cache=None):
        if cache is None:
            cache=self.initialize_autoregressive_cache()
        if autoregressive_index != cache.next_index:
            raise ValueError('Prepared I2V calls must be contiguous from index zero')
        if input.ndim != 4 or input.shape[1:] != self.image.shape[1:]:
            raise ValueError('Prepared I2V input shape does not match the actual image')
        if autoregressive_index == 0:
            if not torch.equal(input[:1],self.image):
                raise ValueError('Unprepared first image')
            zeros=input[1:]
        else:
            zeros=input
        # Validate the zero conditioning assumption on every call and charge
        # its synchronization cost; camera controls are not cached here.
        if torch.count_nonzero(zeros).item():
            raise ValueError('Replay only supports the known first image followed by zeros')
        length=self.get_output_temporal_size(autoregressive_index,input.shape[0])
        start=cache.position
        end=min(start+length,len(self.bank))
        parts=[self.bank[start:end]] if start<end else []
        remaining=length-max(0,end-start)
        if remaining:
            parts.append(self.bank[-1:].expand(remaining,-1,-1,-1))
        latent=torch.cat(parts,dim=0)
        mask=torch.zeros_like(latent)
        if autoregressive_index == 0:
            mask[0]=1
        cache.position+=length
        cache.next_index+=1
        return I2VCtrl(latent=latent,mask=mask)


@torch.inference_mode()
def prepare_image_encoder(native,image,max_latents=64):
    """Encode known zeros until all causal state and output reach a fixed point."""
    cache=native.initialize_autoregressive_cache()
    bank=[]
    previous=None
    stable=0
    for index in range(max_latents):
        pixels=image if index==0 else torch.zeros(4,*image.shape[1:],device=image.device,dtype=image.dtype)
        latent=native.encoder(input=pixels,autoregressive_index=index,cache=cache)
        equal=previous is not None and previous.keys()==cache.enc_state.keys() and all(torch.equal(previous[k],v) for k,v in cache.enc_state.items())
        equal=equal and torch.equal(bank[-1],latent)
        stable=stable+1 if equal else 0
        bank.append(latent.detach().clone())
        del previous
        previous={k:v.clone() for k,v in cache.enc_state.items()}
        if stable>=2:
            break
    else:
        raise RuntimeError('No verified image-encoder fixed point within preparation budget')
    result=PreparedImageEncoder(native.config,image,torch.cat(bank,dim=0))
    evidence=dict(encoded_latents=len(bank),consecutive_equal_state_and_output_steps=stable,
        compared_state_tensors=len(cache.enc_state),prepared_latent_bytes=result.bank.numel()*result.bank.element_size())
    cache.enc_state.clear()
    return result,evidence


def cpu_check():
    from flashdreams.recipes.wan.autoencoder.i2v import WanI2VCtrlEncoderConfig
    image=torch.ones(1,3,8,8)
    bank=torch.arange(3*16).reshape(3,16,1,1).float()
    bank=torch.cat([bank,bank[-1:]],dim=0)
    encoder=PreparedImageEncoder(WanI2VCtrlEncoderConfig(),image,bank)
    for length in [1,2,4]:
        cache=encoder.initialize_autoregressive_cache()
        for index in range(5):
            count=encoder.get_input_temporal_size(index,length)
            pixels=torch.zeros(count,3,8,8)
            if index==0:pixels[:1]=image
            result=encoder(pixels,index,cache)
            expected=torch.stack([bank[min(index*length+j,len(bank)-1)] for j in range(length)])
            assert torch.equal(result.latent,expected)
            assert result.mask.sum().item()==(16 if index==0 else 0)
    for pixels,index in [(torch.zeros_like(image),0),(image,1),(torch.cat([image,image.repeat(4,1,1,1)]),0)]:
        try:encoder(pixels,index,encoder.initialize_autoregressive_cache())
        except ValueError:pass
        else:raise AssertionError('Invalid replay accepted')
    assert not torch.cuda.is_initialized()
    print('CPU image replay checks passed: chunk boundaries, tail, masks, resets and invalid inputs')


if __name__=='__main__':cpu_check()
