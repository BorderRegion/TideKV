"""Four-latent external TF/prefix finite qualification and offline quality screen.

R46 exhausted VRAM while models were co-resident. This preserves the finite
question and sampling configuration, never reporting diagnostic time as FPS.
Decoding is downstream of latent generation and has no feedback to diffusion.
"""
import argparse
import contextlib
import av
import datetime
import json
import os
from pathlib import Path
import subprocess
import traceback
import torch
import torch._dynamo.config as dynamo_config
from flashdreams.infra.config import derive_config
from flashdreams.infra.decoder.base import StreamingVideoDecoder, StreamingDecoderCache
from flashdreams.recipes.wan.autoencoder.vae import WanVAEDecoder
import probe_lingbot_short_chunk_01 as base
from lingbot_chunk_forcing_v2_95 import SpeculativeForcing


ORIGINAL_CONFIG = base.config


class LatentCaptureDecoder(StreamingVideoDecoder):
    """Keep Wan I2V geometry metadata without loading the decoder weights.

    Forward returns latents, explicitly not RGB. Full decode runs separately.
    """
    spatial_compression_ratio = WanVAEDecoder.SPATIAL_COMPRESSION_RATIO
    temporal_compression_ratio = WanVAEDecoder.TEMPORAL_COMPRESSION_RATIO
    get_output_temporal_size = WanVAEDecoder.get_output_temporal_size
    get_input_temporal_size = WanVAEDecoder.get_input_temporal_size

    def initialize_autoregressive_cache(self, **context):
        return StreamingDecoderCache()

    def forward(self, input, autoregressive_index=0, cache=None):
        return input


def latent_config(args):
    return derive_config(ORIGINAL_CONFIG(args), decoder=dict(_target=LatentCaptureDecoder))


class ShadowSparse(SpeculativeForcing):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.direct_errors = []

    def predict(self, **kwargs):
        active = self.active
        if active is None or active.numel() == kwargs['network_input'].shape[-2]:
            return super().predict(**kwargs)
        self.dense = True
        reference = super().predict(**kwargs)
        self.dense = False
        observed = super().predict(**kwargs)
        a = reference.index_select(-2, active).float()
        b = observed.index_select(-2, active).float()
        self.direct_errors.append(dict(chunk=kwargs['autoregressive_index'],
            timestep=float(kwargs['timestep']), active_tokens=active.numel(),
            max_abs=float((a-b).abs().max()), relative_rms=float(
                (a-b).square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-8))))
        return observed


class Probe(base.ShortChunk):
    def rollout(self, trial, kind, text, conditioning, image):
        if trial:
            return base.state['runs'][0]
        torch.set_num_threads(1)
        pipe = self._pipeline
        model = pipe.diffusion_model
        cfg = model.transformer.config
        assert isinstance(pipe.decoder, LatentCaptureDecoder)
        assert cfg.len_t == LENGTH and cfg.reference_noise_steps * LENGTH == 192
        assert (cfg.window_size_t, cfg.sink_size_t) == (12, 6)
        assert model.config.context_noise == 0
        assert len(model.scheduler.denoising_step_list) == 4
        torch.manual_seed(20261108)
        model._rng = None
        pipe.text_encoder = base.PreparedPromptEncoder(text['prompt'], text['embedding']).to('cuda')
        cache = pipe.initialize_cache(text=[conditioning.prompt], image=image)
        row = dict(arm=ARM, length=LENGTH, rng_before=base.tensor_sha(model.rng.get_state()),
                   chunks=[], performance_eligible=False, quality_accepted=False)
        base.state['runs'].append(row)
        base.save()
        cls = ShadowSparse if ARM == 'forced_shadow' else SpeculativeForcing
        mode = {'forced_shadow': 'forced', 'prefix1': 'prefix'}.get(ARM, ARM)
        method = cls(model.transformer, model.scheduler, mode=mode, frames=LENGTH,
                     sink_frames=6, window_frames=12, prefix_steps=1)
        assert (method.threshold_red, method.threshold_stability) == (.375, .300)
        row.update(threshold_red=method.threshold_red, threshold_stability=method.threshold_stability,
                   prefix_steps=1 if ARM == 'prefix1' else None)
        with method.install():
            for index in range(32 // LENGTH):
                count = pipe.get_num_input_frames(index)
                assert count == 4 * LENGTH - (3 if index == 0 else 0)
                camera = base.CamCtrlInput(
                    intrinsics=conditioning.base_intrinsics.repeat(count, 1).to('cuda'),
                    poses=torch.eye(4, device='cuda').repeat(count, 1, 1), world_scale=1.)
                latent = pipe.generate(index, cache, input=camera)
                assert latent.shape == (LENGTH, 16, 60, 104)
                cpu = latent.detach().cpu()
                pipe.finalize(index, cache)
                assert torch.isfinite(cpu).all()
                if index == 0:
                    bank = cache.transformer_cache.reference_noise_bank
                    row.update(initial_noise_shape=list(bank.shape),
                               initial_noise_sha256=base.tensor_sha(bank),
                               image_sha256=base.tensor_sha(image), prompt=text['prompt'])
                    assert list(bank.shape[-4:]) == [192, 16, 60, 104]
                    assert bank.numel() == 192 * 16 * 60 * 104
                path = base.OUT / f'latent_{index:03d}.pt'
                torch.save(cpu, path)
                row['chunks'].append(dict(index=index, frames=count, shape=list(cpu.shape),
                                          sha256=base.tensor_sha(cpu), path=str(path),
                                          file_sha256=base.file_sha(path), bytes=path.stat().st_size))
                row['chunks'][-1]['policy'] = method.rows[-1]
                if ARM == 'forced_shadow':
                    row['chunks'][-1]['sparse_dense_same_parent_errors'] = [
                        r for r in method.direct_errors if r['chunk'] == index]
                base.state['active_chunk'] = index
                base.save()
                del latent, cpu, camera
        torch.cuda.synchronize()
        row.update(rng_after=base.tensor_sha(model.rng.get_state()),
                   frames=sum(c['frames'] for c in row['chunks']),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
        assert row['frames'] == 125
        base.save()
        return row


def decode(args):
    source = json.loads((args.input / 'status.json').read_text())
    assert source['status'] == 'completed_chunk_latents'
    assert source['length'] == LENGTH
    row = source['runs'][0]
    cfg = ORIGINAL_CONFIG(base.ARGS).decoder
    decoder = cfg.setup().to('cuda').eval()
    cache = decoder.initialize_autoregressive_cache()
    previews = []
    with torch.inference_mode(), base.preserve_short_resample_tail():
        for record in row['chunks']:
            path = Path(record['path'])
            assert base.file_sha(path) == record['file_sha256']
            latent = torch.load(path, map_location='cuda', weights_only=True)
            assert base.tensor_sha(latent) == record['sha256']
            video = decoder(input=latent, autoregressive_index=record['index'], cache=cache)
            assert video.shape == (record['frames'], 3, 480, 832)
            cpu = video.cpu()
            assert torch.isfinite(cpu).all()
            previews.append(cpu)
            base.state['chunks'].append(dict(index=record['index'], frames=len(cpu),
                                              sha256=base.tensor_sha(cpu)))
            base.state['active_chunk'] = record['index']
            base.save()
            del latent, video, cpu
    rgb = torch.cat(previews)
    assert rgb.shape == (125, 3, 480, 832)
    path = base.OUT / 'generated_order_30fps.mp4'
    base.write_video_tensor(rgb, path, fps=30, layout='tchw')
    samples = []
    with av.open(str(path)) as encoded:
        for index, frame in enumerate(encoded.decode(video=0)):
            if index in [0, 32, 64, 96, 124]:
                sample = base.OUT / f'frame_{index:03d}.png'
                frame.to_image().save(sample)
                samples.append(dict(index=index, path=str(sample), sha256=base.file_sha(sample),
                                    bytes=sample.stat().st_size))
    assert len(samples) == 5
    base.state.update(status='completed_chunk_decode', frames=125, samples=samples,
                      source_status_sha256=base.file_sha(args.input / 'status.json'),
                      video=str(path), video_sha256=base.file_sha(path),
                      pixel_min=float(rgb.min()), pixel_max=float(rgb.max()),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
    base.save()


def main():
    global LENGTH, ARM
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=['generate', 'decode'], required=True)
    p.add_argument('--arm', choices=['all_active','forced_shadow','paper','prefix1'], required=True)
    p.add_argument('--length', type=int, choices=[1, 4], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--input', type=Path)
    p.add_argument('--cpu-check', action='store_true')
    args = p.parse_args()
    LENGTH = args.length
    ARM = args.arm
    assert LENGTH == 4
    base.ARGS = argparse.Namespace(length=LENGTH, decoder='compiled', scene='01',
                                   blocks=192 // LENGTH, warmup=0, compare_native=False)
    cfg = latent_config(base.ARGS)
    assert cfg.decoder._target is LatentCaptureDecoder
    assert cfg.diffusion_model.transformer.reference_noise_steps * LENGTH == 192
    assert ORIGINAL_CONFIG(base.ARGS).decoder.checkpoint_path == str(base.A / 'vae/Wan2.1_VAE.pth')
    if args.cpu_check:
        decoder = cfg.decoder.setup()
        assert isinstance(decoder, StreamingVideoDecoder)
        assert list(decoder.parameters()) == [] and list(decoder.buffers()) == []
        assert decoder.spatial_compression_ratio == 8 and decoder.temporal_compression_ratio == 4
        for index in [0, 1, 9]:
            frames = decoder.get_output_temporal_size(index, LENGTH)
            assert frames == 4 * LENGTH - (3 if index == 0 else 0)
            assert decoder.get_input_temporal_size(index, frames) == LENGTH
        latent = torch.zeros(LENGTH, 16, 2, 2)
        assert decoder(latent, 0, decoder.initialize_autoregressive_cache()) is latent
        assert not torch.cuda.is_initialized()
        print(json.dumps(dict(length=LENGTH, initial_noise_latents=192, generated_latents=32,
                              generated_frames=125, decoder_co_resident=False, GPU_used=False)))
        return
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=base.SOURCE, text=True).strip() == base.COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=base.SOURCE, text=True).strip()
    base.OUT = args.output
    assert base.OUT.is_relative_to(base.R / 'runs')
    base.OUT.mkdir(exist_ok=False)
    base.state = dict(status='starting_chunk_offline', pid=os.getpid(), runs=[], rollouts=[],
                      comparisons=[], chunks=[], length=LENGTH, kind=args.kind, arm=ARM,
                      performance_eligible=False, human_quality_accepted=False,
                      created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      source_sha256={n:base.file_sha(Path(__file__).with_name(n)) for n in [
                          'probe_chunk_baselines_v2_95.py', 'lingbot_chunk_forcing_v2_95.py', 'probe_lingbot_short_chunk_01.py',
                          'prepared_lingbot_image_01.py', 'lingbot_temporal_decode_01.py']})
    base.save()
    app = None
    try:
        with dynamo_config.patch(recompile_limit=96, fail_on_recompile_limit_hit=True, suppress_errors=False):
            if args.kind == 'generate':
                base.config = latent_config
                app = Probe()
                with base.continued_image_encoding():
                    app.init(['--total-blocks', str(192 // LENGTH), '--warmup-blocks', '0', '--no-ui', '--seed', '20261108'])
                base.state.update(status='completed_chunk_latents', rollouts=[], comparisons=[])
            else:
                assert args.input is not None
                decode(args)
    except BaseException:
        base.state.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        if app is not None:
            app.close()
        base.save()


if __name__ == '__main__':
    main()
