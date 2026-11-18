"""Paired independent-input grid; forced same-parent replay qualifies each scene."""
import argparse
import contextlib
import dataclasses
import gc
import json
import os
import time
from pathlib import Path

import torch
import torch._dynamo.config as dynamo_config
from torch._dynamo.utils import counters
from triton import knobs
from flashdreams.recipes.taehv import TaehvVAEDecoderConfig

import probe_lingbot_short_chunk_01 as base
from lingbot_candidate_checkpoint_01 import cache_digest
from lingbot_cancellable_control_01 import CancelCandidate, CancellableControl
from lingbot_closed_loop_control_01 import ClosedLoopControl
from lingbot_grid97_protocol import MOTIONS, TIMES, POLICY, advance, order
from lingbot_grid97_recovery import GridRecovery
from lingbot_kv_restore_kernel_01 import optimized_restoration
from lingbot_timed_input_01 import TimedPoseInputs, readiness_responses
from probe_lingbot_cancel_live_01 import OPTIONS

FORCED = (18,19,22,23)
CLOCK = time.monotonic_ns


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, separators=(',',':'))+'\n')
    temp.replace(path)


class Probe(base.ShortChunk):
    @torch.no_grad()
    def init(self, commandline_args):
        base.LingbotCam2VApplication.init(self, commandline_args)
        folder=base.A/'examples'/args.scene
        self.condition=base.resolve_lingbot_conditioning(dict(image_path=folder/'image.jpg',
            intrinsic_path=folder/'intrinsics.npy',prompt_path=folder/'prompt.txt',world_scale=1.,
            pixel_height=480,pixel_width=832),transformer_len_t=1)
        if args.scene=='02':
            artifact=json.loads((base.R/'runs/tidekv_grid97_scene02/receipt.json').read_text())['embedding']
        else:
            meta=json.loads((base.R/'runs/lingbot_text_preparation_01/status.json').read_text())
            artifact=next(i for i in meta['outputs'] if i['scene']==args.scene)
        assert base.file_sha(Path(artifact['path']))==artifact['sha256']
        self.text=torch.load(artifact['path'],map_location='cpu',weights_only=True)
        assert self.text['prompt']==self.condition.prompt and self.condition.camera_poses is None
        torch.manual_seed(20261108)
        self._pipeline=self.pipeline_config.setup().to('cuda').eval()
        self.image=base.load_first_frame_tensor(self.condition.first_frame_path,pixel_height=480,pixel_width=832,
            device=torch.device('cuda'),dtype=self.defaults.first_frame_dtype,
            interpolation=self.defaults.first_frame_interpolation,install_hint=self.defaults.install_hint)
        self._pipeline.encoder.i2v_encoder,_=base.prepare_image_encoder(self._pipeline.encoder.i2v_encoder,self.image)

    @torch.no_grad()
    def measure(self, arm, motion, timing, qualification):
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(20261108)
        pipe=self._pipeline
        model=pipe.diffusion_model
        model._rng=None
        pipe.text_encoder=base.PreparedPromptEncoder(self.text['prompt'],self.text['embedding']).to('cuda')
        cache=pipe.initialize_cache(text=[self.condition.prompt],image=self.image)
        intrinsics={n:self.condition.base_intrinsics.repeat(n,1).to('cuda') for n in (1,4)}
        parent=(0.,0.,0.)
        chunks, videos, attempts, states=[],[],[],{}
        initial_rng=base.tensor_sha(model.rng.get_state())
        source=None
        commands=MOTIONS[motion]
        events=[]
        def gate(index,cache):
            torch.cuda.synchronize()
            assert index==entry['index']
            latest=source.sample() if source else None
            entry['gate_input_id']=latest['input_id'] if latest else None
            entry['gate_ns']=CLOCK()
            if arm!='observe' and entry['attempt']==0 and (index in FORCED if qualification else latest['input_id']!=entry['input_id']):
                raise CancelCandidate()
        if arm=='native':
            control=CancellableControl(POLICY,snapshots=False)
        elif arm=='ordinary':
            control=ClosedLoopControl(POLICY)
        else:
            control=GridRecovery('row' if arm=='observe' else arm,gate,poison=qualification and arm=='tide')
        digest_at={18,19,23,25}
        graphs=counters['stats']['unique_graphs']
        kernels=jit['count']
        try:
            with contextlib.ExitStack() as stack:
                if arm in ('ordinary','native'):stack.enter_context(optimized_restoration())
                stack.enter_context(control.install() if arm=='ordinary' else control.install(pipe))
                for index in range(26 if qualification else 48):
                    if index==18:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        if not qualification:
                            # The public source publishes only the most recently delivered ID.
                            source=TimedPoseInputs(tuple((t,0.) for t in TIMES[timing])).start()
                    count=pipe.get_num_output_frames(index)
                    for attempt in range(2):
                        event=source.sample() if source else None
                        event_id=event['input_id'] if event else None
                        command=commands[event_id] if event else (0.,0.)
                        if qualification and index>=18:
                            command=commands[(index-17)%len(commands)]
                            if arm!='native' and attempt==0 and index in FORCED:command=(.07,.11)
                        end,poses=advance(parent,command,count)
                        camera=base.CamCtrlInput(intrinsics=intrinsics[count],
                            poses=torch.tensor(poses,device='cuda',dtype=torch.float32),world_scale=1.)
                        entry=dict(index=index,attempt=attempt,input_id=event_id,command=command,
                                   admitted_ns=event['admitted_ns'] if event else None)
                        try:
                            video=pipe.generate(index,cache,input=camera)
                        except CancelCandidate:
                            assert attempt==0
                            torch.cuda.synchronize()
                            entry.update(cancelled=True,recovered_ns=CLOCK())
                            attempts.append(entry)
                            continue
                        entry['cancelled']=False
                        attempts.append(entry)
                        parent=end
                        break
                    else:raise AssertionError('No accepted attempt')
                    cpu=video.cpu()
                    released=CLOCK()
                    pipe.finalize(index,cache)
                    torch.cuda.synchronize()
                    assert list(video.shape)==[count,3,480,832]
                    row=dict(index=index,frames=count,released_ns=released,finalized_ns=CLOCK(),
                             pose_end=parent,attempt=attempt)
                    if event:row['input']=event
                    chunks.append(row)
                    videos.append(cpu)
                    del cpu,video,camera
                    if qualification and index in digest_at:states[index]=cache_digest(cache)
        finally:
            if source:events=source.close()
        peak=torch.cuda.max_memory_allocated()
        for row,video in zip(chunks,videos,strict=True):
            assert torch.isfinite(video).all().item()
            row['sha256']=base.tensor_sha(video)
        summary=dict(arm=arm,motion=motion,timing=timing,scene=args.scene,qualification=qualification,
              chunks=chunks,attempts=attempts,events=events,cache_hash=states,initial_rng=initial_rng,
              final_rng=base.tensor_sha(model.rng.get_state()),snapshots=getattr(control,'snapshots',[]),
              peak_allocated_bytes=peak,new_graphs=counters['stats']['unique_graphs']-graphs,new_triton_kernels=jit['count']-kernels)
        if source:
            assert len(events)==6 and chunks[-1]['released_ns']>=source.started_ns+3_000_000_000
            summary.update(clock_origin_ns=source.started_ns,input_responses=readiness_responses(events,chunks),
                frames_3s=sum(c['frames'] for c in chunks[18:] if c['released_ns']<=source.started_ns+3_000_000_000))
        return summary


def equality(x):
    return dict(rgb=[r['sha256'] for r in x['chunks']],rng=x['final_rng'],physical=x['cache_hash'],
                poses=[r['pose_end'] for r in x['chunks']])


def run(app):
    q={}
    native=None
    for arm in ('native','row','tide'):
        print('qualification',arm,flush=True)
        row=app.measure(arm,'stop_turn','uniform',True)
        write(args.out/f'qualification_{arm}.json',row)
        aborts=[a['index'] for a in row['attempts'] if a['cancelled']]
        assert aborts==([] if arm=='native' else list(FORCED))
        q[arm]=equality(row)
        if arm=='native':native=row
        if arm!='native':
            for key in q['native']:
                assert q[arm][key]==q['native'][key],(arm,key)
    write(args.out/'qualification.json',dict(passed=True,forced=FORCED,checks=list(q['native'])))
    for arm in ('ordinary','observe','row','tide'):
        print('warmup',arm,flush=True)
        write(args.out/f'warmup_{arm}.json',app.measure(arm,'stop_turn','clustered',False))
    for repeat in (1,2,3):
        for motion,timing,arm in order(args.scene,repeat):
            print('formal',repeat,motion,timing,arm,flush=True)
            row=app.measure(arm,motion,timing,False)
            row['repeat']=repeat
            write(args.out/f'formal_{repeat}_{motion}_{timing}_{arm}.json',row)
            assert row['new_graphs']==row['new_triton_kernels']==0
            assert row['initial_rng']==native['initial_rng']
            assert [c['sha256'] for c in row['chunks'][:18]]==q['native']['rgb'][:18]
    write(args.out/'complete.json',dict(passed=True,rows=48))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scene',required=True,choices=['00','01','02'])
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False)
    jit={'count':0}
    old=knobs.runtime.jit_post_compile_hook
    def hook(*a,**kw):
        jit['count']+=1
        if old:return old(*a,**kw)
    knobs.runtime.jit_post_compile_hook=hook
    base.ARGS=argparse.Namespace(length=1,decoder='compiled',scene=args.scene,blocks=48,warmup=24,compare_native=False)
    original=base.config
    def config(a):
        return dataclasses.replace(original(a),decoder=TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config
    app=Probe()
    try:
        with dynamo_config.patch(**OPTIONS),base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','24','--no-ui','--seed','20261108'])
            run(app)
    finally:app.close()
