"""Finite short/native chunk visual diagnosis, never a performance benchmark.

Both cases cover32latentframes and125RGBframes with192initial-noise latents,
native four-step sampling, P1clean, prepared exact I2V and the same full WAN
decoder evaluated one latent at a time with its complete causal tail.
Changing grouping naturally changes conditioning and subsequent RNG ordering;
this is not an identical stochastic-trajectory or pixel-equality claim.
"""
import argparse
import av
import json
import os
from pathlib import Path
import subprocess
import traceback
import torch
import torch._dynamo.config as dynamo_config
import probe_lingbot_short_chunk_01 as base


class Probe(base.ShortChunk):
    def rollout(self,trial,kind,text,conditioning,image):
        if trial:
            return base.state['runs'][0]
        torch.set_num_threads(1)
        pipe=self._pipeline; model=pipe.diffusion_model
        cfg=model.transformer.config
        assert cfg.len_t==LENGTH and cfg.reference_noise_steps*LENGTH==192
        assert cfg.window_size_t==12 and cfg.sink_size_t==6
        assert model.config.context_noise==0
        assert len(model.scheduler.denoising_step_list)==4
        torch.manual_seed(20261108);model._rng=None
        pipe.text_encoder=base.PreparedPromptEncoder(text['prompt'],text['embedding']).to('cuda')
        cache=pipe.initialize_cache(text=[conditioning.prompt],image=image)
        row=dict(length=LENGTH,rng_before=base.tensor_sha(model.rng.get_state()),
                 chunks=[],performance_eligible=False,quality_accepted=False)
        base.state['runs'].append(row);base.save()
        frames=[];latents=[]
        for index in range(32//LENGTH):
            count=pipe.get_num_output_frames(index)
            camera=base.CamCtrlInput(
                intrinsics=conditioning.base_intrinsics.repeat(count,1).to('cuda'),
                poses=torch.eye(4,device='cuda').repeat(count,1,1),world_scale=1.)
            video=pipe.generate(index,cache,input=camera)
            cpu=video.cpu()
            latent=cache.final_state.clean_latent.detach().cpu()
            pipe.finalize(index,cache)
            assert torch.isfinite(cpu).all() and torch.isfinite(latent).all()
            if index==0:
                bank=cache.transformer_cache.reference_noise_bank
                row.update(initial_noise_shape=list(bank.shape),initial_noise_sha256=base.tensor_sha(bank),
                           image_sha256=base.tensor_sha(image),prompt=text['prompt'])
                assert list(bank.shape[-4:])==[192,16,60,104]
                assert bank.numel()==192*16*60*104
            row['chunks'].append(dict(index=index,frames=count,sha256=base.tensor_sha(cpu),
                                     latent_sha256=base.tensor_sha(latent)))
            frames.append(cpu);latents.append(latent)
            base.state['active_chunk']=index;base.save()
            del video,cpu,latent,camera
        torch.cuda.synchronize()
        rgb=torch.cat(frames)
        assert rgb.shape==(125,3,480,832)
        torch.save(dict(length=LENGTH,patchified_chunks=latents),base.OUT/'latents_remote_only.pt')
        path=base.OUT/'generated_order_30fps.mp4'
        base.write_video_tensor(rgb,path,fps=30,layout='tchw')
        samples=[]
        with av.open(str(path)) as encoded:
            for index,frame in enumerate(encoded.decode(video=0)):
                if index in [0,32,64,96,124]:
                    sample_path=base.OUT/f'frame_{index:03d}.png';frame.to_image().save(sample_path)
                    samples.append(dict(index=index,path=str(sample_path),sha256=base.file_sha(sample_path),bytes=sample_path.stat().st_size))
        assert len(samples)==5
        row.update(rng_after=base.tensor_sha(model.rng.get_state()),frames=125,
                   pixel_min=float(rgb.min()),pixel_max=float(rgb.max()),samples=samples,
                   video=str(base.OUT/'generated_order_30fps.mp4'),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
        base.save()
        return row


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--length',type=int,choices=[1,4],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--cpu-check',action='store_true')
    args=p.parse_args();LENGTH=args.length
    base.ARGS=argparse.Namespace(length=LENGTH,decoder='compiled',scene='01',blocks=192//LENGTH,
                                 warmup=0,compare_native=False)
    cfg=base.config(base.ARGS)
    assert cfg.diffusion_model.transformer.reference_noise_steps*LENGTH==192
    assert cfg.decoder.checkpoint_path==str(base.A/'vae/Wan2.1_VAE.pth')
    if args.cpu_check:
        assert not torch.cuda.is_initialized()
        print(json.dumps(dict(length=LENGTH,initial_noise_latents=192,generated_latents=32,
                              generated_frames=125,decoder='Full WAN with causal single-latent evaluation',GPU_used=False)))
        raise SystemExit
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.SOURCE,text=True).strip()==base.COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=base.SOURCE,text=True).strip()
    base.OUT=args.output;assert base.OUT.is_relative_to(base.R/'runs');base.OUT.mkdir(exist_ok=False)
    base.state=dict(status='running_chunk_contract',pid=os.getpid(),runs=[],rollouts=[],comparisons=[],
                    length=LENGTH,performance_eligible=False,human_quality_accepted=False,
                    purpose='Nativefourstep visual configuration diagnosis only; no FPS, TF, ROB or future controls.',
                    source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in [
                        'probe_chunk_contract_95.py','probe_lingbot_short_chunk_01.py','prepared_lingbot_image_01.py',
                        'lingbot_temporal_decode_01.py','probe_lingbot_video_01.py']})
    base.save();app=Probe()
    try:
        with base.continued_image_encoding(),base.preserve_short_resample_tail(),dynamo_config.patch(
                recompile_limit=96,fail_on_recompile_limit_hit=True,suppress_errors=False):
            app.init(['--total-blocks',str(192//LENGTH),'--warmup-blocks','0','--no-ui','--seed','20261108'])
        base.state.update(status='completed_chunk_contract',rollouts=[],comparisons=[])
    except BaseException:
        base.state.update(status='failed',error=traceback.format_exc());raise
    finally:app.close();base.save()
