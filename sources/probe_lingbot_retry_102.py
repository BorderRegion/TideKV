"""Replay one recorded scene with independently controlled KV rollback and borrowing."""
import argparse
import dataclasses
import gc
import hashlib
import json
import os
from pathlib import Path

import torch
from torch._dynamo.utils import counters
from triton import knobs

import probe_lingbot_grid97 as grid
from lingbot_retry_ablation_102 import Variant

base = grid.base


@torch.no_grad()
def rollout(app, arm, trace, checks, jit):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(20261108)
    pipe = app._pipeline
    model = pipe.diffusion_model
    model._rng = None
    pipe.text_encoder = base.PreparedPromptEncoder(app.text['prompt'], app.text['embedding']).to('cuda')
    cache = pipe.initialize_cache(text=[app.condition.prompt], image=app.image)
    intrinsics = {n: app.condition.base_intrinsics.repeat(n, 1).to('cuda') for n in (1, 4)}
    parent = (0., 0., 0.)
    states, frames, videos, events = {}, [], [], []
    graphs, kernels = counters['stats']['unique_graphs'], jit['count']
    initial_rng = base.tensor_sha(model.rng.get_state())

    def gate(index, current):
        assert current is cache and index == attempt['index']
        torch.cuda.synchronize()
        if attempt['cancelled']:
            event['gate_ns'] = grid.CLOCK()
            raise grid.CancelCandidate()

    if arm == 'reference':
        control = grid.CancellableControl(grid.POLICY, snapshots=False)
    elif arm in ('row', 'tide'):
        control = grid.GridRecovery(arm, gate)
    else:
        control = Variant(arm, gate)

    with grid.contextlib.ExitStack() as stack:
        if arm == 'reference':
            stack.enter_context(grid.optimized_restoration())
        stack.enter_context(control.install(pipe))
        for index, attempts in enumerate(trace):
            if index == 18:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            count = pipe.get_num_output_frames(index)
            event = dict(index=index, refresh=(index-18) % 4 == 0)
            for attempt in attempts:
                if arm == 'reference' and attempt['cancelled']:
                    continue
                end, poses = grid.advance(parent, attempt['command'], count)
                camera = base.CamCtrlInput(intrinsics=intrinsics[count],
                    poses=torch.tensor(poses, device='cuda', dtype=torch.float32), world_scale=1.)
                try:
                    video = pipe.generate(index, cache, input=camera)
                except grid.CancelCandidate:
                    assert attempt['cancelled']
                    torch.cuda.synchronize()
                    event['recovered_ns'] = grid.CLOCK()
                    continue
                assert not attempt['cancelled']
                parent = end
                cpu = video.cpu()
                ready = grid.CLOCK()
                pipe.finalize(index, cache)
                torch.cuda.synchronize()
                committed = grid.CLOCK()
                assert list(video.shape) == [count, 3, 480, 832]
                frames.append(count)
                videos.append(cpu)
                if 'gate_ns' in event:
                    event.update(host_ns=ready, committed_ns=committed)
                    events.append(event)
                del cpu, video, camera
            if index in checks:
                states[str(index)] = grid.cache_digest(cache)
    peak = torch.cuda.max_memory_allocated()
    assert all(torch.isfinite(v).all().item() for v in videos)
    return dict(arm=arm, events=events, frames=frames, rgb=[base.tensor_sha(v) for v in videos],
                initial_rng=initial_rng, rng=base.tensor_sha(model.rng.get_state()), pose=parent,
                cache=states, peak=peak, snapshots=control.snapshots if arm != 'reference' else [],
                new_graphs=counters['stats']['unique_graphs'] - graphs,
                new_kernels=jit['count'] - kernels)


def run(app, folder, protocol, jit):
    raw = (base.R / protocol['trace']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == protocol['sha256']
    archived = json.loads(raw)
    trace = [[a for a in archived['attempts'] if a['index'] == i] for i in range(48)]
    assert all(1 <= len(t) <= 2 and not t[-1]['cancelled'] for t in trace)
    assert [t[0]['index'] for t in trace if t[0]['cancelled']] == protocol['cancel']
    ref = None
    arms = protocol['arms']
    for arm in ['reference', *arms]:
        print('qualification', arm, flush=True)
        row = rollout(app, arm, trace, protocol['cache_digest_at'], jit)
        grid.write(folder / f'qualification_{arm}.json', row)
        if arm == 'reference':
            ref = row
        for key in ('rgb','cache','initial_rng','rng','frames','pose'):
            assert row[key] == ref[key], (arm, key)
        assert [e['index'] for e in row['events']] == ([] if arm == 'reference' else protocol['cancel'])
    for r in range(len(arms)):
        for arm in arms[r:] + arms[:r]:
            print('formal', r+1, arm, flush=True)
            row = rollout(app, arm, trace, [], jit)
            grid.write(folder / f'formal_{r+1}_{arm}.json', row)
            assert row['new_kernels'] == row['new_graphs'] == 0, (r, arm, row['new_kernels'],row['new_graphs'])
            assert [e['index'] for e in row['events']] == protocol['cancel']
            for key in ('rgb','initial_rng','rng','frames','pose'):
                assert row[key] == ref[key], (r, arm, key)
    grid.write(folder/'complete.json', dict(formal=25, qualifications=6, passed=True,
        archived_rgb_matches=sum(c['sha256'] == h for c,h in zip(archived['chunks'],ref['rgb'],strict=True)),
        archived_final_rng_matches=archived['final_rng']==ref['rng']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    protocol = json.loads(args.protocol.read_text())
    grid.args = argparse.Namespace(scene='00', out=args.out)
    jit = {'count': 0}
    old = knobs.runtime.jit_post_compile_hook
    def hook(*a, **kw):
        jit['count'] += 1
        if old:
            return old(*a, **kw)
    knobs.runtime.jit_post_compile_hook = hook
    base.ARGS = argparse.Namespace(length=1, decoder='compiled', scene='00', blocks=48, warmup=24, compare_native=False)
    original = base.config
    def config(a):
        return dataclasses.replace(original(a), decoder=grid.TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'), use_compile=True, use_cuda_graph=False))
    base.config = config
    app = grid.Probe()
    try:
        with grid.dynamo_config.patch(**grid.OPTIONS), base.continued_image_encoding():
            app.init(['--total-blocks','48','--warmup-blocks','24','--no-ui','--seed','20261108'])
            run(app, args.out, protocol, jit)
    finally:
        app.close()
