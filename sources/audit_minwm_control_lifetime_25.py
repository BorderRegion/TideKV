"""Execute the inspected AR loop with CPU-only control/ownership spies.

No third-party module imports, tensors, checkpoints, GPU work or numerical
inference. Only the original generate method AST is executed; decorators are
removed. A separate diagnostic variant clears the final local cache reference.
"""
import argparse
import ast
import contextlib
import copy
import gc
import hashlib
import json
import weakref
from pathlib import Path
from types import SimpleNamespace


class StubTensor:
    def __init__(self, observer, kind, indices=None, shape=None):
        self.observer, self.kind = observer, kind
        self.indices = list(range(20)) if indices is None else list(indices)
        self.shape = shape or (1, len(self.indices), 16, 60, 104)
        self.device = SimpleNamespace(type='cpu')
        self.dtype = 'bfloat16_stub'

    def __getitem__(self, index):
        assert isinstance(index, tuple) and isinstance(index[1], slice)
        chosen = self.indices[index[1]]
        if self.kind in {'viewmats', 'Ks', 'action', 'noise'}:
            assert chosen and max(chosen) < self.observer.admitted_end, 'future input access'
            assert min(chosen) >= self.observer.admitted_end - 4, 'noncurrent chunk input'
            self.observer.reads.append(dict(kind=self.kind, indices=chosen))
        return StubTensor(self.observer, self.kind, chosen)

    def __setitem__(self, index, value):
        assert self.kind == 'output'
        assert value.indices == self.indices[index[1]]
        self.observer.outputs.append(value.indices)

    def __mul__(self, other):
        return self

    __rmul__ = __mul__

    def __add__(self, other):
        return self

    def clamp(self, *_):
        return self


class CacheMarker:
    pass


class AdapterSpy:
    def __init__(self, observer):
        self.o = observer

    def conditioning(self, *args):
        return {'context': 'stub'}

    def rollout_init_cache(self, generator, **kwargs):
        assert kwargs['use_local_window'] and kwargs['use_prope_cache']
        marker = CacheMarker()
        self.o.cache_refs.append(weakref.ref(marker))
        self.o.init_flags.append({k:kwargs[k] for k in ['use_local_window','use_prope_cache','num_frames','frame_seqlen']})
        return {'marker': marker}

    def rollout_forward(self, generator, **kwargs):
        meta = kwargs['meta']
        for key in ['viewmats', 'Ks', 'action']:
            assert kwargs[key].indices == list(range(meta['f_start'], meta['f_end']))
        self.o.events.append(('forward', meta['block_idx']))
        return kwargs['noisy_block']

    def rollout_refresh_cache(self, generator, **kwargs):
        meta = kwargs['meta']
        assert meta['context_noise'] == 0
        self.o.events.append(('refresh', meta['block_idx']))
        self.o.admitted_end += 4

    def decode_latents(self, vae, output):
        gc.collect()
        self.o.live_at_decode = sum(r() is not None for r in self.o.cache_refs)
        self.o.decode_after_blocks = len(self.o.outputs)
        return StubTensor(self.o, 'video')


def extract(source, clear_local):
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ARGenerationLoop')
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'generate'))
    method.decorator_list = []
    edits = 0
    if clear_local:
        # Test the ownership explanation; do not modify upstream on disk.
        body = []
        for statement in method.body:
            body.append(statement)
            if (isinstance(statement, ast.Assign) and
                any(isinstance(t, ast.Name) and t.id == 'branches' for t in statement.targets) and
                isinstance(statement.value, ast.Constant) and statement.value.value is None):
                body.extend(ast.parse('cache = None').body)
                edits += 1
        method.body = body
        assert edits == 1
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),method],type_ignores=[])
    return compile(ast.fix_missing_locations(module), '<inspected_minwm_generate>', 'exec')


def run_variant(source, clear_local):
    o = SimpleNamespace(admitted_end=4, reads=[], outputs=[], events=[], cache_refs=[], init_flags=[], live_at_decode=None, decode_after_blocks=None)
    fake_torch = SimpleNamespace(zeros_like=lambda noise:StubTensor(o, 'output'))
    namespace = {'torch':fake_torch, '_inference_autocast':lambda *args:contextlib.nullcontext()}
    exec(extract(source, clear_local), namespace)
    adapter = AdapterSpy(o)

    def sample(*, forward, noise, **kwargs):
        result = noise
        for _ in range(4):
            result = forward(result, None)
        return result

    loop = SimpleNamespace(generator=SimpleNamespace(patch_size=(1,2,2)), adapter=adapter,
                           sampler=SimpleNamespace(step=sample), guidance_scale=1.0,
                           num_frame_per_block=4, context_noise=0, offload_before_decode=False, vae=object())
    batch = {kind:StubTensor(o,kind) for kind in ['noise','viewmats','Ks','action']}
    namespace['generate'](loop,batch)
    gc.collect()
    live_after_return = sum(r() is not None for r in o.cache_refs)
    assert len(o.outputs)==5 and len(o.reads)==20 and o.decode_after_blocks==5
    assert o.events == [event for i in range(5) for event in [('forward',i)]*4+[('refresh',i)]]
    assert live_after_return == 0
    return {'diagnostic_clear_local_cache':clear_local,'generated_blocks':len(o.outputs),
            'forward_calls':20,'refresh_calls':5,'current_chunk_read_checks':len(o.reads),
            'live_cache_markers_at_decode':o.live_at_decode,'live_cache_markers_after_return':live_after_return,
            'decode_called_after_blocks':o.decode_after_blocks,'init_flags':o.init_flags,
            'events':[list(e) for e in o.events]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    source=Path(args.source).read_text()
    assert hashlib.sha1(b'blob '+str(len(source.encode())).encode()+b'\0'+source.encode()).hexdigest()=='30eb9df1fd531b24a34c2cce0c5a01a43a8f1071'
    original=run_variant(source,False);fixed=run_variant(source,True)
    assert original['live_cache_markers_at_decode']==1 and fixed['live_cache_markers_at_decode']==0
    result={'status':'CPU_control_and_reference_lifetime_audit_completed','source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'source_url':'https://github.com/shengshu-ai/minWM/blob/main/minwm/engine/inference/loop.py',
            'variants':[original,fixed],
            'inference':'At guidance1, branches=None alone leaves the last cache reachable through local cache until generate returns. Clearing that local removes the observed retention.',
            'scope':'Actual generate control flow with spies. Denoiser, adapter tensor math, memory allocator and VAE replaced; not a GPU memory measurement, model causal proof, speed or quality result.',
            'GPU_runs':0,'weights_downloaded':0}
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','GPU_runs','weights_downloaded']}))


if __name__=='__main__':
    main()
