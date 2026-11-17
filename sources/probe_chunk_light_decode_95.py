"""Decode already-generated four-frame latents with the existing light VAE.

This isolates decoder appearance from generation. It is not a throughput or
co-resident-memory experiment, and it does not create human quality labels.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

import av
import torch
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig
import probe_lingbot_short_chunk_01 as base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.input.is_relative_to(base.R / 'runs')
    assert args.output.is_relative_to(base.R / 'runs')
    source_path = args.input / 'status.json'
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    assert source['status'] == 'completed_chunk_latents' and source['length'] == 4
    row = source['runs'][0]
    assert len(row['chunks']) == 8 and row['frames'] == 125
    assert row['initial_noise_shape'] == [192, 16, 60, 104]
    assert row['initial_noise_sha256'] == '9fa61cf6729ac3ec8c51d46c72b7f32d3603d0accba9b4431569c88480784db1'
    assert not subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=base.SOURCE, text=True).strip() == base.COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=base.SOURCE, text=True).strip()
    args.output.mkdir(exist_ok=False)
    state = dict(status='running_light_decode', pid=os.getpid(),
                 created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 source=str(source_path), source_status_sha256=hashlib.sha256(source_bytes).hexdigest(),
                 script_sha256=base.file_sha(Path(__file__)), source_commit=base.COMMIT,
                 frames=0, chunks=[], samples=[], performance_eligible=False,
                 human_quality_accepted=False, generator_co_resident=False,
                 scope='Same saved four-latent trajectory, existing light decoder versus previously completed full WAN decode. Offline appearance screen only.')

    def save():
        state['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        temp = args.output / 'status.tmp'
        temp.write_text(json.dumps(state, indent=2) + '\n')
        temp.replace(args.output / 'status.json')

    save()
    try:
        torch.set_num_threads(1)
        config = TaehvVAEDecoderConfig(checkpoint_path=str(base.A / 'taehv/lighttaew2_1.pth'),
                                      use_compile=True, use_cuda_graph=False)
        decoder = config.setup().to('cuda').eval()
        cache = decoder.initialize_autoregressive_cache()
        previews = []
        with torch.inference_mode():
            for record in row['chunks']:
                path = Path(record['path'])
                assert base.file_sha(path) == record['file_sha256']
                latent = torch.load(path, map_location='cuda', weights_only=True)
                assert base.tensor_sha(latent) == record['sha256']
                assert latent.shape == (4, 16, 60, 104)
                rgb = decoder(input=latent, autoregressive_index=record['index'], cache=cache)
                assert rgb.shape == (record['frames'], 3, 480, 832)
                cpu = rgb.cpu()
                assert torch.isfinite(cpu).all()
                previews.append(cpu)
                state['chunks'].append(dict(index=record['index'], frames=len(cpu),
                                            latent_sha256=record['sha256'], RGB_sha256=base.tensor_sha(cpu)))
                state['frames'] += len(cpu)
                state['active_chunk'] = record['index']
                save()
                del latent, rgb, cpu
        video = torch.cat(previews)
        assert len(video) == 125
        output = args.output / 'generated_order_30fps.mp4'
        base.write_video_tensor(video, output, fps=30, layout='tchw')
        with av.open(str(output)) as encoded:
            for index, frame in enumerate(encoded.decode(video=0)):
                if index in [0, 32, 64, 96, 124]:
                    image = args.output / f'frame_{index:03d}.png'
                    frame.to_image().save(image)
                    state['samples'].append(dict(index=index, path=str(image),
                                                 sha256=base.file_sha(image), bytes=image.stat().st_size))
        assert len(state['samples']) == 5
        state.update(status='completed_light_decode', video=str(output),
                     video_sha256=base.file_sha(output), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     pixel_min=float(video.min()), pixel_max=float(video.max()),
                     decoder_state_bytes=sum(t.numel()*t.element_size() for t in cache.dec_state.values()))
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
