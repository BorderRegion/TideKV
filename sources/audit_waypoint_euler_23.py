"""CPU Torch execution of extracted, unchanged official Euler/cache methods."""
import ast
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from waypoint_euler_subset_23 import EulerSubset23, ORIGINAL, INDICES


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    root = Path(__file__).parent / 'Waypoint_Official_Source_01'
    source = root / 'src/world_engine.py'
    patch = root / 'src/patch_model.py'
    entries = json.loads((root / 'manifest.json').read_text())['files']
    for p in (source, patch):
        expected = next(x['sha256'] for x in entries if x['path'] == str(p.relative_to(root)))
        assert sha(p) == expected
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WorldEngine')
    methods = []
    for name in ('_denoise_pass', '_cache_pass'):
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
        fn.decorator_list = []
        methods.append(fn)
    patches = ast.parse(patch.read_text())
    wanted = ('_bf16_u16', 'CachedDenoiseStepEmb', 'CachedCondHead')
    definitions = [n for n in patches.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
    ns = {'torch': torch, 'nn': torch.nn, 'Tensor': torch.Tensor, 'Dict': dict}
    exec(compile(ast.Module(body=definitions + methods, type_ignores=[]), str(source), 'exec'), ns)

    class NoiseBase(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(1, 5).float(), requires_grad=False)
        def forward(self, levels):
            return levels[..., None] * self.weight

    class CondBase(torch.nn.Module):
        def forward(self, emb):
            return tuple(emb * (i + 1) for i in range(6))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.125), requires_grad=False)
            self.denoise_step_emb = ns['CachedDenoiseStepEmb'](NoiseBase(), list(ORIGINAL))
            self.cond_head = ns['CachedCondHead'](CondBase(), self.denoise_step_emb)
            self.calls = []
        def forward(self, x, sigma, **kwargs):
            self.calls.append(float(sigma.item()))
            cond = self.cond_head(self.denoise_step_emb(sigma))[0].mean(dim=-1)
            return (x * self.weight + cond[..., None, None, None]).to(torch.bfloat16)

    class Cache:
        def set_frozen(self, value):
            self.frozen = value

    def engine():
        return SimpleNamespace(model_cfg=SimpleNamespace(scheduler_sigmas=list(ORIGINAL)),
            scheduler_sigmas=torch.tensor(ORIGINAL, dtype=torch.bfloat16), model=Model())

    e = engine()
    adapter = EulerSubset23(e)
    base_buffers = {n: (v.data_ptr(), v.clone()) for n, v in e.model.named_buffers()}
    base_weight = e.model.weight.clone()
    cache = Cache()
    x = torch.linspace(-1, 1, 8, dtype=torch.bfloat16).reshape(1, 1, 2, 2, 2)
    original = ns['_denoise_pass'](e, x, {}, cache)
    assert e.model.calls == adapter.original[:-1].float().tolist() and cache.frozen
    e.model.calls.clear()
    adapter.select('three')
    actual = ns['_denoise_pass'](e, x, {}, cache)
    three_calls = e.model.calls.copy()
    assert three_calls == adapter.three[:-1].float().tolist() and len(three_calls) == 3
    manual = x.clone()
    sigmas = adapter.original[list(INDICES)]
    for sigma, delta in zip(sigmas[:-1], sigmas.diff(), strict=True):
        v = e.model(manual, sigma.reshape(1, 1), kv_cache=cache)
        manual = (manual.float() + delta.float() * v.float()).to(torch.bfloat16)
    assert torch.equal(actual, manual)
    e.model.calls.clear()
    ns['_cache_pass'](e, actual, {}, cache)
    assert e.model.calls == [0.] and cache.frozen is False
    e.model.calls.clear()
    adapter.select('four')
    restored = ns['_denoise_pass'](e, x, {}, cache)
    assert torch.equal(original, restored) and e.scheduler_sigmas is adapter.original
    assert torch.equal(e.model.weight, base_weight)
    for n, v in e.model.named_buffers():
        assert v.data_ptr() == base_buffers[n][0] and torch.equal(v, base_buffers[n][1])
    guards = []
    cases = [
        ('unknown_mode', lambda a: a.select('two')),
        ('foreign_tensor', lambda a: setattr(a.engine, 'scheduler_sigmas', a.original.clone())),
        ('original_mutation', lambda a: a.original.fill_(0)),
        ('subset_mutation', lambda a: a.three.fill_(0)),
        ('conditioning_change', lambda a: setattr(a.engine.model_cfg, 'scheduler_sigmas', [1., .75, .3, 0.])),
    ]
    for name, change in cases:
        a = EulerSubset23(engine())
        try:
            change(a)
            a.select('three')
        except (RuntimeError, ValueError):
            guards.append(name)
        else:
            raise AssertionError(name)
    bad = engine()
    bad.scheduler_sigmas = bad.scheduler_sigmas.float()
    try:
        EulerSubset23(bad)
    except RuntimeError:
        guards.append('wrong_dtype')
    else:
        raise AssertionError('Wrong dtype accepted')
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='passed_CPU_Euler_subset23_audit', CUDA_initialized=False,
        actual_three_sigmas=adapter.three.float().tolist(), model_calls=three_calls,
        exact_manual_Euler=True, exact_fourstep_restore=True, clean_call_sigma_zero=True,
        cached_condition_buffers_and_weight_unchanged=True, rejected_guards=guards,
        sources=[dict(path=str(p), sha256=sha(p)) for p in (source, patch, Path(__file__), Path(__file__).with_name('waypoint_euler_subset_23.py'))],
        scope='Actual official control flow and cache lookup on CPU with a small deterministic model; no real-model quality or GPU speed claim.'), indent=2))


if __name__ == '__main__':
    main()
