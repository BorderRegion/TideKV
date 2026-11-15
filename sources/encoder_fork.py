"""TAEHV encoder-only state fork with shared immutable weights; never decodes or primes."""
import copy,torch
from matrix_game.inference.vae_graph import StreamingVAEGraph

def fork_encoder(vae):
 assert isinstance(vae,StreamingVAEGraph)
 base=vae.base;assert base._streaming_encoder is not None and base._streaming_encode_frames>0
 decoder=base._streaming_decoder
 branch=copy.copy(base)
 # nn.Module.__setattr__ writes child modules through this registry.
 branch._modules=dict(base._modules);branch._parameters=dict(base._parameters);branch._buffers=dict(base._buffers)
 branch._streaming_encode_memory={k:v.clone() for k,v in base._streaming_encode_memory.items()}
 # A candidate encoder must not have access to mutable formal decoder state.
 branch._streaming_decoder=None
 assert base._streaming_decoder is decoder and branch._modules is not base._modules
 result=StreamingVAEGraph(branch)
 assert all(a.data_ptr()==b.data_ptr() for a,b in zip(vae.parameters(),result.parameters()))
 assert all(base._streaming_encode_memory[k].data_ptr()!=v.data_ptr() for k,v in branch._streaming_encode_memory.items())
 return result

def encoder_state(vae):
 return dict(frames=vae.base._streaming_encode_frames,batch=vae.base._streaming_encode_batch,memory=vae.base._streaming_encode_memory)

def decoder_state(vae):
 state=vae.base._streaming_decoder
 assert state is not None and not state.decoder_work_queue
 return dict(frames=state.n_frames_decoded,memory=state.decoder_memory)
