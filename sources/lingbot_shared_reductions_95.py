"""Share observed native configs for byte-identical reduction source/ABI.

Only generated function names are normalized in the key. Arithmetic, dtype,
size hints, alignment and compiler metadata are retained. The first native use
selects a config; equivalent later kernels reuse it without a new search.
This is common runtime qualification, not a TideKV-specific optimization.
"""
import ast
import copy
import hashlib
from pathlib import Path
from torch._inductor.codecache import PyCodeCache


profiles = {}
events = []
arm = 'startup'
installed = False


def set_arm(value):
    global arm
    arm = value


def config_record(config):
    return dict(kwargs=config.kwargs, num_warps=config.num_warps,
                num_stages=config.num_stages, num_ctas=getattr(config, 'num_ctas', 1),
                maxnreg=getattr(config, 'maxnreg', None))


def prepare_kernel(kernel, source, name, path):
    if getattr(kernel, '_tidekv_shared_reduction', False):
        return
    if getattr(getattr(kernel, 'heuristic_type', None), 'name', None) not in {
            'REDUCTION', 'PERSISTENT_REDUCTION', 'SPLIT_SCAN'}:
        return
    canonical = source.replace(name, '_tidekv_same_reduction')
    key = hashlib.sha256(canonical.encode()).hexdigest()
    original_run = kernel.run

    def first_run(*args, **kwargs):
        if key in profiles:
            config = copy.deepcopy(profiles[key]['config'])
            result = next((r for r in kernel.compile_results
                           if config_record(r.config) == config_record(config)), None)
            if result is None:
                # Async compilation removes the Python function for pickling.
                # Follow Inductor's own reduction-retuning reload path before
                # requesting a config absent from the compiled candidate set.
                if kernel.fn.fn is None:
                    assert callable(getattr(kernel, '_reload_kernel', None))
                    kernel.fn = kernel._reload_kernel().fn
                assert kernel.fn.fn is not None
                result = kernel._precompile_config(config)
            kernel.configs = [config]
            kernel.compile_results = [result]
            kernel.launchers = [result.make_launcher()]
            kernel.inductor_meta = dict(kernel.inductor_meta)
            kernel.inductor_meta['coordinate_descent_tuning'] = False
            kernel.inductor_meta.pop('combo_tuning_groups', None)
            kernel.save_cache_hook = None
            origin = 'reuse_native_config'
        else:
            origin = 'record_native_config' if arm.startswith('native') else 'unmatched_non_native'
        # Remove this observer before steady execution. The underlying original
        # run method and generated GPU math are unchanged.
        kernel.run = original_run
        output = original_run(*args, **kwargs)
        assert len(kernel.launchers) == 1
        selected = kernel.launchers[0].config
        if key not in profiles and arm.startswith('native'):
            profiles[key] = dict(config=copy.deepcopy(selected), first_arm=arm,
                                 first_kernel=name, first_module=path)
        elif key in profiles:
            assert config_record(selected) == config_record(profiles[key]['config'])
        kernel.inductor_meta = dict(kernel.inductor_meta)
        kernel.inductor_meta['coordinate_descent_tuning'] = False
        events.append(dict(arm=arm, key=key, kernel=name, module=path,
                           origin=origin, config=config_record(selected),
                           source_first_arm=profiles.get(key, {}).get('first_arm')))
        return output

    kernel.run = first_run
    kernel._tidekv_shared_reduction = True


def instrument(module):
    if getattr(module, '_tidekv_shared_reductions_loaded', False):
        return module
    path = getattr(module, '__file__', None)
    if not path:
        return module
    source = Path(path).read_text()
    if 'sage_attention.default' not in source and 'ring_v_sage.default' not in source:
        return module
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        if len(node.value.args) < 2 or not isinstance(node.value.args[1], ast.Constant):
            continue
        text = node.value.args[1].value
        if not isinstance(text, str) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if hasattr(module, name):
            prepare_kernel(getattr(module, name), text, name, path)
    module._tidekv_shared_reductions_loaded = True
    return module


def install():
    global installed
    assert not installed
    original = PyCodeCache.load_by_key_path

    def load(cls, *args, **kwargs):
        return instrument(original(*args, **kwargs))

    PyCodeCache.load_by_key_path = classmethod(load)
    for module in list(PyCodeCache.modules):
        instrument(module)
    installed = True


def summary():
    return dict(profiles=len(profiles), events=events,
                new_ring_profiles=sum(e['arm']=='ring' and e['origin']=='unmatched_non_native'
                                      for e in events),
                reused_ring_profiles=sum(e['arm']=='ring' and e['origin']=='reuse_native_config'
                                         for e in events),
                scope='Common first-observed config for identical source except generated name; no GPU arithmetic edits and no steady observer wrapper.')
