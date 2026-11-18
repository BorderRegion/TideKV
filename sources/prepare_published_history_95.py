"""Preparation for finite costs/recovery at the published 6+18 history.

Uses the already qualified R60 geometry and camera/cache setup. Hardware
profiles are installed by the caller; this helper launches no extra runs.
"""
import json
from pathlib import Path
import torch
from lingbot_clean_first_split_95 import CleanFirstSplit
import probe_paper_window_95 as preparation
import probe_lingbot_short_chunk_01 as base


class HistoryProbe(preparation.Probe):
    @torch.no_grad()
    def init(self, commandline_args):
        base.LingbotCam2VApplication.init(self, commandline_args)
        conditioning = base.resolve_lingbot_conditioning(dict(
            image_path=base.A/'examples'/base.ARGS.scene/'image.jpg',
            intrinsic_path=base.A/'examples'/base.ARGS.scene/'intrinsics.npy',
            prompt_path=base.A/'examples'/base.ARGS.scene/'prompt.txt',
            world_scale=1., pixel_height=480, pixel_width=832), transformer_len_t=4)
        metadata = json.loads((base.R/'runs/lingbot_text_preparation_01/status.json').read_text())
        artifact = next(x for x in metadata['outputs'] if x['scene'] == base.ARGS.scene)
        assert base.file_sha(Path(artifact['path'])) == artifact['sha256']
        text = torch.load(artifact['path'], map_location='cpu', weights_only=True)
        assert text['prompt'] == conditioning.prompt
        torch.manual_seed(20261108)
        self._pipeline = self.pipeline_config.setup().to('cuda').eval()
        image = base.load_first_frame_tensor(conditioning.first_frame_path, pixel_height=480,
            pixel_width=832, device=torch.device('cuda'), dtype=self.defaults.first_frame_dtype,
            interpolation=self.defaults.first_frame_interpolation, install_hint=self.defaults.install_hint)
        prepared, evidence = base.prepare_image_encoder(self._pipeline.encoder.i2v_encoder, image)
        self._pipeline.encoder.i2v_encoder = prepared
        self.text, self.conditioning, self.image = text, conditioning, image
        t = self._pipeline.diffusion_model.transformer
        assert (t.config.len_t,t.config.sink_size_t,t.config.window_size_t,
                t.config.reference_noise_steps) == (4,6,18,48)
        scheduler = self._pipeline.diffusion_model.scheduler
        base.state['image_preparation'] = evidence
        base.state['actual_sampler'] = dict(timesteps=scheduler.denoising_step_list.tolist(),
            sigmas=scheduler.denoising_sigmas.tolist(),
            scope='Unchanged released local sampler; paper prints ideal shifted floating timesteps.')
        base.save()
        self.pair = CleanFirstSplit(getattr(t.network,'_orig_mod',t.network),
                                   dynamic=t.config.compile_dynamic)
        # Existing actual-model serial/deferred dependency check. Its native
        # prefix also encounters all six full-query cache lengths, including
        # the two missing 31200/37440-key hardware profiles.
        self.qualify()
