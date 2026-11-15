"""Causal query-affinity diagnostic and full host fork; neither is an online policy."""
import math
import time

import torch

from encoder_fork import encoder_state, decoder_state
from long_state_stress import digest
from matrix_game.inference.rtx5090.block_graph import LayerBuffers, run_block_stack
from matrix_causal_wavefront_01 import CausalWavefront
from probe_matrix_causal_wavefront_02 import call_input


SAMPLE_POSITIONS = tuple(27*r+c for r in (1, 5, 9, 13) for c in (3, 10, 17, 24))


class HostTree:
    """Untimed complete backing-storage snapshot, preserving views and aliases."""
    def __init__(self, root):
        self.containers = []
        self.storages = {}
        self.tensors = []
        self.seen = set()
        self.bytes = 0
        self.capture(root)

    @staticmethod
    def identity(t):
        s = t.untyped_storage()
        return (t.shape, t.stride(), t.dtype, t.device, t.storage_offset(), s._cdata, s.nbytes())

    def capture(self, value):
        if value is None or isinstance(value, (bool, int, float, str, torch.dtype, torch.device)):
            return
        if id(value) in self.seen:
            return
        self.seen.add(id(value))
        if isinstance(value, torch.Tensor):
            assert value.layout == torch.strided
            storage = value.untyped_storage()
            key = (value.device, storage._cdata)
            if key not in self.storages:
                raw = torch.empty(0, dtype=torch.uint8, device=value.device).set_(storage, 0, (storage.nbytes(),), (1,))
                saved = raw.to('cpu', copy=True)
                self.storages[key] = (raw, saved)
                self.bytes += saved.numel()
            self.tensors.append((value, self.identity(value)))
        elif isinstance(value, dict):
            contents = dict(value)
            self.containers.append((value, contents))
            for item in contents.values():
                self.capture(item)
        elif isinstance(value, list):
            contents = list(value)
            self.containers.append((value, contents))
            for item in contents:
                self.capture(item)
        elif isinstance(value, tuple):
            for item in value:
                self.capture(item)
        else:
            raise TypeError(type(value))

    def restore(self):
        for tensor, identity in self.tensors:
            assert self.identity(tensor) == identity, 'Snapshot binding resized/replaced'
        for raw, saved in self.storages.values():
            raw.copy_(saved)
        for value, contents in self.containers:
            if isinstance(value, dict):
                value.clear()
                value.update(contents)
            else:
                value[:] = contents


def state_tree(s, gen):
    assert s.vae_backend == 'taehv'
    return dict(
        kv=s.kv, cross=s.xc, context=s.context,
        sage=[vars(gen._windows[id(k['k'])]) for k in s.kv],
        text=[vars(gen._text[id(c['k'])]) for c in s.xc],
        encoder=encoder_state(s.vae), decoder=decoder_state(s.vae),
        rng=[g.get_state() for g in (s.initial_rng, s.racing_rng, s.renoise_rng)],
        stream=dict(index=s.index, frame=s.frame, failed=s.failed, closed=s.closed,
                    sink_offset=s.sink_offset, max_latents=s.max_latents,
                    steps=[float(x) for x in s.steps], first_steps=[float(x) for x in s.steps_first]),
    )


def state_digest(s, gen):
    torch.cuda.synchronize()
    return digest(state_tree(s, gen))


class FullFork:
    def __init__(self, s, gen):
        torch.cuda.synchronize()
        self.s, self.gen = s, gen
        self.root = state_tree(s, gen)
        self.tree = HostTree(self.root)
        self.expected = digest(self.root)
        self.decoder = s.vae.base._streaming_decoder
        self.restores = 0

    def restore(self):
        torch.cuda.synchronize()
        s = self.s
        assert s.vae.base._streaming_decoder is self.decoder
        self.tree.restore()
        meta = self.root['stream']
        for key in ('index', 'frame', 'failed', 'closed'):
            setattr(s, key, meta[key])
        s.vae.base._streaming_encode_frames = self.root['encoder']['frames']
        s.vae.base._streaming_encode_batch = self.root['encoder']['batch']
        self.decoder.n_frames_decoded = self.root['decoder']['frames']
        for generator, saved in zip((s.initial_rng, s.racing_rng, s.renoise_rng), self.root['rng']):
            generator.set_state(saved)
        assert state_digest(s, self.gen) == self.expected, 'Complete fork restoration mismatch'
        self.restores += 1


def parent_history_indices(cache):
    """Sample the 19 real retained history blocks, before B's eviction/write.

    Ignore the rotating sink and the not-yet-written child. Remove the oldest
    ring block which B will evict. The parent's last-slot keys remain available.
    This is a relative sampled-history affinity, NOT native attention mass.
    """
    assert cache['k'].shape == (1, 8505, 24, 128)
    assert cache['local_end_index'] == 8505
    oldest = 1 + (cache['ring_slot'] or 0)
    blocks = [b for b in range(1, 21) if b != oldest]
    assert len(blocks) == 19 and blocks[-1] == 20
    return [405*b+p for b in blocks for p in SAMPLE_POSITIONS]


def affinity_from_samples(q, keys):
    assert q.shape == (16, 24, 128) and keys.shape == (304, 24, 128)
    logits = torch.matmul(q.float().permute(1, 0, 2), keys.float().permute(1, 2, 0)) / math.sqrt(128)
    probability = logits.softmax(dim=-1)
    return probability[:, :, -16:].sum(dim=-1).mean()


class QueryWitness:
    def __init__(self, runner, parent_position):
        self.runner = runner
        self.parent_position = parent_position
        self.original = runner.query.run
        self.record = None
        self.raw = None

    def run(self, state):
        q = self.original(state)
        cache = self.runner.kv[20]
        assert cache['global_end_index'] == (self.parent_position+1)*405
        assert self.record is None
        indices = parent_history_indices(cache)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter_ns()
        begin.record()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast('cuda', enabled=False):
                qs = q[0, list(SAMPLE_POSITIONS)].contiguous()
                ks = cache['k'][0, indices].contiguous()
                score = affinity_from_samples(qs, ks)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        end.record()
        end.synchronize()
        value = float(score)
        self.record = dict(score=value, gpu_ms=begin.elapsed_time(end),
            wall_ms=(time.perf_counter_ns()-wall)/1e6,
            parent_position=self.parent_position, history_key_indices=indices,
            scope='Sample gather, FP32 affinity and scalar synchronization; diagnostic implementation, not deployment cost. Raw witness copies below excluded.')
        self.raw = dict(query=qs.cpu(), keys=ks.cpu(), score=value)
        return q

    def install(self):
        self.runner.query.run = self.run

    def close(self):
        self.runner.query.run = self.original


@torch.no_grad()
def serial_partial_clean(s, gen, parent):
    """Independent eager clean20 followed by unmodified native child calls."""
    call = call_input(parent['latent'], parent['timestep'], None, parent['position'], s.sink_rope_mode)
    executor = type('PrepareOnly', (), {'gen': gen, 'cross': s.xc})()
    with torch.autocast('cuda', dtype=s.dtype):
        state = CausalWavefront.prepare(executor, call)
        plan = gen._plan_kv(s.kv[:20], state.position, state.grid)
        layers = [LayerBuffers(k['k'], k['v'], c['k'], c['v'], k['sink_k']) for k,c in zip(s.kv[:20], s.xc[:20])]
        run_block_stack(gen.model.blocks[:20], layers, plan,
            state.x.clone(memory_format=torch.contiguous_format), state.e0.clone(memory_format=torch.contiguous_format),
            state.rotations.clone(memory_format=torch.contiguous_format), gen.graphs.block_fn,
            kv_only=True, sink_rotations=None if state.sink_rotations is None else state.sink_rotations.clone(memory_format=torch.contiguous_format))
