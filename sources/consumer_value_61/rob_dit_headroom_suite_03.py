"""Isolated two-stream refinement headroom; deliberately not an online video method."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import traceback
import torch
from matrix_game.scenes import add_model_arguments, resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS, WINDOW
from matrix_game.inference.sink_policy import rotated_sink_position
from kv_stage_v2_suite import SeededModel, noise_for, push
from kv_policy_v3_suite import inputs
from kv_checkpoint_cost_replay import PeriodicRefresh
from long_state_stress import digest
from launch_facts import digest_file
from static_refinement_cache import StaticBranch, make_generator

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def cpu_copy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: cpu_copy(v) for k, v in x.items()}
    if isinstance(x, list):
        return [cpu_copy(v) for v in x]
    assert x is None or isinstance(x, (bool, int, float, str))
    return x


def caches_digest(kv, xc, gen, derived=True):
    value = dict(kv=kv, cross=xc)
    if derived:
        value.update(sage=[vars(gen._windows[id(k['k'])]) for k in kv],
                     text=[vars(gen._text[id(c['k'])]) for c in xc])
    return digest(value)


def capture(model, ep, out, protocol, progress):
    rows, data = inputs(ep, True)
    stream = model.stream(profile=False)
    hook = None
    targets = {j for pair in protocol['capture_pairs'] for j in pair}
    found = {}
    counts = {}
    try:
        noises = noise_for(stream, rows)
        for j in range(max(targets) + 1):
            if j == 32:
                hook = PeriodicRefresh(stream, 8)
                original = stream._forward

                def forward(latent, timestep, control, position, kv_only=False):
                    chunk = position - stream.sink_offset
                    if not kv_only:
                        counts[chunk] = counts.get(chunk, 0) + 1
                    selected = chunk in targets and not kv_only and counts[chunk] == 2
                    if selected:
                        torch.cuda.synchronize()
                        snapshot = dict(chunk=chunk, position=position,
                            latent=cpu_copy(latent), timestep=cpu_copy(timestep),
                            control=cpu_copy(control), context=cpu_copy(stream.context),
                            kv=cpu_copy(stream.kv), cross=cpu_copy(stream.xc),
                            sink_rope_mode=stream.sink_rope_mode)
                    flow = original(latent, timestep, control, position, kv_only=kv_only)
                    if selected:
                        torch.cuda.synchronize()
                        assert torch.isfinite(flow).all()
                        snapshot['flow'] = cpu_copy(flow)
                        expected = dict(flow=digest(flow),
                            state=caches_digest(stream.kv, stream.xc, model.gen, derived=False))
                        path = out / f'capture_{chunk:03}.pt'
                        torch.save(snapshot, path)
                        found[str(chunk)] = dict(path=str(path), bytes=path.stat().st_size,
                            sha256=digest_file(path), expected=expected)
                        write(out / 'captures.json', found)
                        progress('capturing', chunk=chunk, captures=len(found))
                    return flow

                stream._forward = forward
            push(stream, data, rows, noises, j)
        assert set(map(int, found)) == targets
    finally:
        if hook:
            hook.close()
        stream.close()
    return found


class Branch:
    def __init__(self, gen, shared_text=None):
        if shared_text is not None:
            gen._cross_buffers = shared_text.gen._cross_buffers
            gen._cross_signature = shared_text.gen._cross_signature
            gen._text = shared_text.gen._text
        self.gen = gen
        self.kv = gen.init_kv_cache(1, FRAME_TOKENS, 'cuda', torch.bfloat16)
        self.xc = gen.init_crossattn_cache(1, 'cuda', torch.bfloat16)
        self.work = torch.cuda.Stream()

    def restore(self, snapshot):
        torch.cuda.synchronize()
        for target, source in zip(self.kv, snapshot['kv']):
            for k, value in source.items():
                if isinstance(value, torch.Tensor):
                    target[k].copy_(value)
                else:
                    target[k] = value
        for target, source in zip(self.xc, snapshot['cross']):
            for k, value in source.items():
                if isinstance(value, torch.Tensor):
                    target[k].copy_(value)
            # Rebuild the prompt's quantized companion, even on a newly allocated wrapper.
            target['is_init'] = False
        for window in self.gen._windows.values():
            window.valid = False
        latent = snapshot['latent'].cuda()
        self.x = latent.permute(0, 2, 1, 3, 4)
        b, _, f, h, w = self.x.shape
        self.y = self.x.new_zeros(b, 100, f, h, w)
        self.y[:, :48].copy_(snapshot['control'].cuda().permute(0, 2, 1, 3, 4))
        self.t = snapshot['timestep'].cuda().reshape(1, 1).float()
        self.context = snapshot['context'].cuda()
        self.position = snapshot['position']
        self.sink = rotated_sink_position(snapshot['sink_rope_mode'], self.position, WINDOW)
        torch.cuda.synchronize()

    @torch.no_grad()
    def call(self):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            flow = self.gen(self.x, self.t, self.context, self.y, self.kv, self.xc,
                self.position * FRAME_TOKENS, sink_position=self.sink)
        return flow.permute(0, 2, 1, 3, 4)

    def state(self, derived=True):
        return caches_digest(self.kv, self.xc, self.gen, derived)


def writable_tensors(branch):
    tensors = []
    def collect(value):
        if isinstance(value, torch.Tensor):
            tensors.append(value)
        elif isinstance(value, dict):
            for x in value.values(): collect(x)
        elif isinstance(value, (list, tuple)):
            for x in value: collect(x)
    collect([branch.kv, [vars(x) for x in branch.gen._windows.values()]])
    for entry in branch.gen.graphs._entries.values():
        collect([entry.x, entry.e, entry.rotations, entry.sink_rotations, entry.output])
    return tensors


def independent(branches):
    a, b = branches
    assert a.gen.model is b.gen.model
    assert a.gen.graphs is not b.gen.graphs
    assert a.gen.graphs._pool != b.gen.graphs._pool
    storage = [{x.untyped_storage().data_ptr() for x in writable_tensors(branch)} for branch in branches]
    assert not storage[0] & storage[1]
    assert a.work.cuda_stream != b.work.cuda_stream
    assert all(x["k"] is y["k"] and x["v"] is y["v"] for x, y in zip(a.xc, b.xc))
    assert all(a.gen._text[id(x["k"])] is b.gen._text[id(y["k"])] for x, y in zip(a.xc, b.xc))
    return dict(weights_shared=True, runtime_objects_distinct=True,
        writable_storages_disjoint=True, fixed_prompt_text_shared=True, tensor_storage_counts=[len(x) for x in storage],
        graph_pools=[list(branch.gen.graphs._pool) for branch in branches],
        cuda_streams=[branch.work.cuda_stream for branch in branches])


@torch.no_grad()
def measure(branches, mode, pairs, expected_flow, expected_state):
    root = torch.cuda.current_stream()
    origin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    spans = [[torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)] for _ in branches]
    streams = [branches[0].work] * 2 if mode == 'serial' else [x.work for x in branches]
    retained = [[], []]
    captures = [x.gen.graphs.captures for x in branches]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    origin.record(root)
    for stream in set(streams): stream.wait_event(origin)
    for i in range(pairs):
        for k, (branch, stream) in enumerate(zip(branches, streams)):
            with torch.cuda.stream(stream):
                if i == 0: spans[k][0].record(stream)
                retained[k].append(branch.call())
                if i == pairs - 1: spans[k][1].record(stream)
    for stream in set(streams): root.wait_stream(stream)
    end.record(root)
    end.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    assert captures == [x.gen.graphs.captures for x in branches], 'capture during timer'
    outputs = [[digest(flow) for flow in group] for group in retained]
    assert all(all(flow == expected_flow[k] for flow in group) for k, group in enumerate(outputs)), 'flow mismatch'
    states = [branch.state() for branch in branches]
    assert states == expected_state, 'branch state mismatch'
    return dict(mode=mode, pairs=pairs, calls=2 * pairs, wall_seconds=elapsed,
        calls_per_second=2 * pairs / elapsed, gpu_makespan_ms=origin.elapsed_time(end),
        branch_event_spans_ms=[[origin.elapsed_time(begin), origin.elapsed_time(done)] for begin, done in spans],
        event_span_scope='Stream intervals include contention and host gaps; not active kernel time.',
        peak_allocated=peak, peak_reserved=torch.cuda.max_memory_reserved(),
        graph_captures=captures, all_flows_exact=True, complete_branch_states_exact=True,
        output_hashes=outputs, final_states=states)


def main():
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse-captures', type=Path)
    args = parser.parse_args()
    resolve_model_arguments(args)
    assert tuple(args.steps) == (1000, 500) and args.dit_runtime == 'rtx5080-sage'
    args.out.mkdir(exist_ok=False)
    protocol = json.loads((D / 'rob_dit_headroom_03_protocol.json').read_text())
    status = dict(status='running', pid=os.getpid(), cases=[], preflights=[])
    def progress(phase, **kwargs):
        status.update(phase=phase, **kwargs)
        write(args.out / 'status.json', status)
        print(phase, kwargs, flush=True)
    try:
        progress('loading')
        base = ModelComponents(args)
        base.load()
        eps = json.loads((D / 'kv_policy_v3_protocol.json').read_text())['episodes']
        ep = next(x for x in eps if x['scene'] == args.scene and x['index'] == protocol['episode_index'])
        model = SeededModel(base, ep['model_seed'])
        write(args.out / 'model_config.json', base.config())
        if args.reuse_captures:
            captures = json.loads(args.reuse_captures.read_text())
            assert set(map(int, captures)) == {j for pair in protocol['capture_pairs'] for j in pair}
            for info in captures.values():
                assert digest_file(info['path']) == info['sha256']
            write(args.out / 'captures.json', captures)
            write(args.out / 'capture_reuse.json', dict(source=str(args.reuse_captures), sha256=digest_file(args.reuse_captures), original_protocol=str(D / 'rob_dit_headroom_01_protocol.json')))
        else:
            captures = capture(model, ep, args.out, protocol, progress)
        # Keep weights and codec resident. Discard unused warmup graph entries; re-capture only
        # the full-window graph in each branch. Neither branch shares a graph memory pool.
        base.gen.graphs.clear()
        gc.collect()
        torch.cuda.empty_cache()
        weights, runtime_class = base.gen.model, type(base.gen)
        base.gen._windows.clear()
        base.gen._text.clear()
        base.gen._kv_buffers.clear()
        base.gen._cross_buffers.clear()
        base.gen = None
        gc.collect()
        torch.cuda.empty_cache()
        wrappers = [make_generator(runtime_class, weights) for _ in range(2)]
        branches = [StaticBranch(wrappers[0])]
        branches.append(StaticBranch(wrappers[1], shared_text=branches[0]))
        for pair_index, chunks in enumerate(protocol['capture_pairs']):
            progress('preflight', pair=chunks)
            snapshots = [torch.load(captures[str(j)]['path'], map_location='cpu', weights_only=True) for j in chunks]
            expected_flow = [captures[str(j)]['expected']['flow'] for j in chunks]
            expected_state = []
            for branch, snapshot, j in zip(branches, snapshots, chunks):
                progress('preflight_restore', chunk=j, allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), free=torch.cuda.mem_get_info()[0])
                branch.restore(snapshot)
                # Warm libraries on this branch's execution stream; graph capture stays outside timing.
                with torch.cuda.stream(branch.work):
                    flow = branch.call()
                torch.cuda.synchronize()
                assert digest(flow) == captures[str(j)]['expected']['flow']
                assert branch.state(derived=False) == captures[str(j)]['expected']['state']
                expected_state.append(branch.state())
                progress('preflight_branch_ready', chunk=j, allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), free=torch.cuda.mem_get_info()[0])
            ownership = independent(branches)
            write(args.out / f'ownership_pair{pair_index}.json', ownership)
            for mode in protocol['modes']:
                result = measure(branches, mode, protocol['preflight_pairs_per_mode'], expected_flow, expected_state)
                path = args.out / f'pair{pair_index}_{mode}_preflight.json'
                write(path, result)
                status['preflights'].append(str(path))
            for repeat in range(protocol['repeats']):
                order = protocol['modes'][::1 if (repeat + pair_index) % 2 == 0 else -1]
                for mode in order:
                    progress('measuring', pair=chunks, repeat=repeat, mode=mode)
                    result = measure(branches, mode, protocol['timed_pairs_per_mode'], expected_flow, expected_state)
                    result.update(pair=chunks, repeat=repeat)
                    path = args.out / f'pair{pair_index}_{mode}_r{repeat}.json'
                    write(path, result)
                    status['cases'].append(str(path))
            del snapshots
            gc.collect()
        assert len(status['cases']) == 36 and len(status['preflights']) == 4
        progress('done', status='completed')
    except BaseException:
        progress('failed', status='failed', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
