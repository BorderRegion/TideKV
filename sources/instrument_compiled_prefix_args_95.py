"""Observe existing compiled buffers before the first self-attention only.

No kernel/graph source is changed or recompiled. The generated Python launcher
gets CPU snapshots after its existing launches. Diagnostic use only, never timing.
"""
import ast
import hashlib
from pathlib import Path
import types
import torch
from torch._inductor.codecache import PyCodeCache

arm = None
enabled = False
rows = []
reference = []
modules = []
outdir = None
saved = False


def begin(name):
    global arm, enabled, rows
    arm = name
    enabled = True
    rows = []


def stop():
    global enabled
    enabled = False


def tap(path, kernel, buffers, details=None):
    global saved
    if not enabled:
        return
    extra = {}
    if details is not None:
        executable, arguments = details
        extra['argument_metadata'] = [dict(shape=list(v.shape), stride=list(v.stride()), dtype=str(v.dtype)) if isinstance(v,torch.Tensor) else v for v in arguments]
        extra['launcher_configurations'] = [dict(kwargs=x.config.kwargs, num_warps=x.config.num_warps, num_stages=x.config.num_stages) for x in getattr(executable,'launchers',[]) if hasattr(x,'config')]
        for i,v in enumerate(arguments):
            if isinstance(v,torch.Tensor):buffers[f'actual_argument_{i}']=v
    current = {k: v.detach().cpu().clone() for k, v in buffers.items()
               if isinstance(v, torch.Tensor)}
    index = len(rows)
    row = dict(index=index, module=path, kernel=kernel,
               shapes={k: list(v.shape) for k, v in current.items()}, **extra)
    if arm == 'native_cold':
        reference.append((kernel, current))
    elif index < len(reference):
        old_kernel, old = reference[index]
        row['reference_kernel'] = old_kernel
        row['buffer_names_equal'] = old.keys() == current.keys()
        row['exact'] = {k: k in old and old[k].dtype == v.dtype
                        and old[k].shape == v.shape
                        and torch.equal(old[k].contiguous().view(torch.uint8),
                                        v.contiguous().view(torch.uint8))
                        for k, v in current.items()}
        row['relative_RMS'] = {
            k: float((old[k].float()-v.float()).square().mean().sqrt()
                     / old[k].float().square().mean().sqrt().clamp_min(1e-8))
            for k, v in current.items() if k in old and old[k].shape == v.shape}
        if arm == 'native_repeat':
            reference[index] = (kernel, current)
        if arm == 'ring' and not all(row['exact'].values()) and not saved:
            torch.save(dict(row=row, native=old, ring=current),
                       outdir/'first_compiled_buffer_difference.pt')
            saved = True
    rows.append(row)


class AddTaps:
    def __init__(self, path):
        self.path = path
        self.done = False
        self.count = 0

    def body(self, statements):
        result = []
        for statement in statements:
            if isinstance(statement, (ast.With, ast.If, ast.For, ast.While)):
                statement.body = self.body(statement.body)
                if hasattr(statement, 'orelse'):
                    statement.orelse = self.body(statement.orelse)
                result.append(statement)
                continue
            result.append(statement)
            if self.done:
                continue
            calls = [n for n in ast.walk(statement) if isinstance(n, ast.Call)]
            if any('sage_attention' in ast.unparse(n.func)
                   or 'ring_v_sage' in ast.unparse(n.func) for n in calls):
                self.done = True
                continue
            launches = [n for n in calls if
                        isinstance(n.func, ast.Attribute) and n.func.attr == 'run'
                        or ast.unparse(n.func).startswith('extern_kernels.')]
            if not launches:
                continue
            names = sorted({n.id for n in ast.walk(statement)
                            if isinstance(n, ast.Name) and n.id.startswith('buf')})
            if not names:
                continue
            kernel = ast.unparse(launches[0].func)
            call = ast.Expr(ast.Call(ast.Name('_tidekv_prefix_tap', ast.Load()),
                [ast.Constant(self.path), ast.Constant(kernel),
                 ast.Dict([ast.Constant(n) for n in names],
                          [ast.Name(n, ast.Load()) for n in names])], []))
            if kernel.endswith('native_layer_norm_permute_split_view_6.run'):
                launch=launches[0]
                call.value.args.append(ast.Tuple([launch.func.value, ast.List(launch.args, ast.Load())], ast.Load()))
            result.append(call)
            self.count += 1
        return result


def instrument(module):
    if getattr(module, '_tidekv_prefix_observed', False):
        return module
    path = getattr(module, '__file__', None)
    if not path or not hasattr(module, 'call'):
        return module
    source = Path(path).read_text()
    if 'sage_attention.default' not in source and 'ring_v_sage.default' not in source:
        return module
    method = module.call
    if not isinstance(method, types.MethodType):
        return module
    tree = ast.parse(source)
    runner = next((n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == type(method.__self__).__name__), None)
    if runner is None:
        return module
    fn = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == 'call')
    transform = AddTaps(path)
    fn.body = transform.body(fn.body)
    if not transform.count:
        return module
    fn.name = '_tidekv_observed_call'
    fn.decorator_list = []
    unit = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = method.__func__.__globals__
    namespace['_tidekv_prefix_tap'] = tap
    exec(compile(unit, path+'::prefix_observer', 'exec'), namespace)
    module.call = types.MethodType(namespace['_tidekv_observed_call'], method.__self__)
    module._tidekv_prefix_observed = True
    modules.append(dict(path=path, sha256=hashlib.sha256(source.encode()).hexdigest(),
                        observed_launches=transform.count))
    return module


def install(output):
    global outdir
    outdir = output
    original = PyCodeCache.load_by_key_path

    def load(cls, *args, **kwargs):
        return instrument(original(*args, **kwargs))

    PyCodeCache.load_by_key_path = classmethod(load)
    for module in PyCodeCache.modules:
        instrument(module)
