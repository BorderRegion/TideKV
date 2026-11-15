"""Bounded repeated-fixture state stress; no live-input or performance claims."""
import argparse,hashlib,json,sys,traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.preprocessing import frames_to_tensor
from online_wavefront import OnlineWavefront
from encoder_fork import encoder_state,decoder_state

def digest(x):
 if isinstance(x,torch.Tensor):
  v=x.detach().cpu().contiguous()
  return dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
 if isinstance(x,dict):return {str(k):digest(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [digest(v) for v in x]
 if x is None or isinstance(x,(bool,int,float,str)):return x
 raise TypeError(f'Unsupported state: {type(x)}')

def main():
 p=argparse.ArgumentParser();add_model_arguments(p)
 p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--mode',choices=['baseline','serial','overlap'],required=True)
 p.add_argument('--chunks',type=int,default=8192);a=p.parse_args();resolve_model_arguments(a)
 assert sys.flags.optimize==0
 assert 64<=a.chunks<=8192
 a.out.mkdir(parents=True,exist_ok=False)
 status=dict(status='running',chunks=0,mode=a.mode,assertions_enabled=True,
 scope='Repeated fixed CPU fixture with continuous positions; explicit per-chunk noise. Synchronize/hash every 32 outputs. Supplementary numerical state stress, NOT independently arriving native trajectories, uninterrupted overlap timing, or action efficacy.')
 stream=wave=None
 try:
  rows=[json.loads(s) for s in (a.dataset/'chunks.jsonl').read_text().splitlines()]
  assert len(rows)==64 and [r['chunk'] for r in rows]==list(range(64))
  prepared=[frames_to_tensor([Image.fromarray(x) for x in np.load(a.dataset/f"chunk_{i:03}.npy")]) for i in range(64)]
  model=ModelComponents(a);model.load();stream=model.stream(profile=False)
  assert stream.max_latents==8192
  retained=[]
  checkpoints={0,19,20,21,31,63,a.chunks-1}|set(range(1023,a.chunks,1024))
  def snapshot():
   torch.cuda.synchronize()
   return digest(dict(kv=stream.kv,cross=stream.xc,sage=[vars(w) for w in model.gen._windows.values()],
    encoder=encoder_state(stream.vae),decoder=decoder_state(stream.vae),
    initial_rng=stream.initial_rng.get_state(),racing_rng=stream.racing_rng.get_state(),renoise_rng=stream.renoise_rng.get_state(),
    index=stream.index,frame=stream.frame,sink_offset=stream.sink_offset,max_latents=stream.max_latents,context=stream.context))
  with (a.out/'outputs.jsonl').open('w') as outputs:
   for i in range(a.chunks):
    if i==32 and a.mode!='baseline':
     wave=OnlineWavefront(stream,model.gen,10,mode=a.mode,record=False);torch.cuda.empty_cache()
    source=0 if i==0 else 1+(i-1)%63
    noise=torch.randn(stream.shape,generator=torch.Generator().manual_seed(910000+i))
    expected_frame=0 if i==0 else 1+4*(i-1)
    assert stream.index==i and stream.frame==expected_frame
    c=stream.push(prepared[source],frame_start=expected_frame,initial_noise=noise,on_rgb=lambda x:None)
    retained.append((i,source,c.latent,c.rgb))
    if (i+1)%32==0 or i==a.chunks-1:
     torch.cuda.synchronize()
     for j,src,latent,rgb in retained:
      assert torch.isfinite(latent).all(),f'Nonfinite chunk {j}'
      outputs.write(json.dumps(dict(chunk=j,source_chunk=src,noise_seed=910000+j,latent=digest(latent),rgb=digest(rgb)))+'\n')
     retained.clear();outputs.flush()
     status.update(chunks=i+1,allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
     (a.out/'status.json').write_text(json.dumps(status,indent=2));print(i+1,flush=True)
    if i in checkpoints:(a.out/f'state_{i:04}.json').write_text(json.dumps(snapshot(),sort_keys=True))
   if a.chunks==8192:
    before=snapshot()
    try:stream.push(prepared[1],frame_start=stream.frame,on_rgb=lambda x:None)
    except ValueError as e:
     assert 'budget' in str(e);status['budget_rejection']=str(e)
    else:raise AssertionError('Accepted beyond budget')
    assert snapshot()==before
    status['budget_rejection_preserved_state']=True
  if wave:
   status.update(pairs=wave.pairs,dit_stream_count=len(wave.dit_submission_stream_ids),
    graph_entries=len(wave.a)+len(wave.b),graph_captures=wave.a.captures+wave.b.captures)
   wave.close()
  status.update(status='completed',chunks=a.chunks,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
 except BaseException:
  status.update(status='failed',error=traceback.format_exc());raise
 finally:
  (a.out/'status.json').write_text(json.dumps(status,indent=2))
  if stream:stream.close()
if __name__=='__main__':main()
