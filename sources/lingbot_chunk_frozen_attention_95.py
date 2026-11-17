"""Common runtime fix: reuse measured attention tiles without online searches.

Uses existing hardware autotune records, never output quality or action traces.
Actual Q/K/V lengths and quantization stay unchanged. Unseen query lengths use
the nearest frozen profile with identical other geometry/dtype metadata.
Four-frame geometry extends the existing one-frame lookup to6240 queries and
up to24 retained latentframes. This optimization belongs to every baseline,
not to TideKV. No query/precision/threshold change is made by the lookup.
"""
import argparse
import bisect
import hashlib
import importlib
import json
import math
from pathlib import Path
import types

KERNELS = {
    '_flash_attention_2_tma_kernel':
        'flashdreams.accelerated.multi_head_attention.triton.flash_attention_2_tma_kernel',
    '_flash_attention_2_kernel':
        'flashdreams.accelerated.multi_head_attention.triton.flash_attention_2_kernel',
}
MAX_QUERIES = 6240
MAX_KEYS = 37440
TARGET_QUERIES = [1,8,16,32,64] + list(range(128,MAX_QUERIES,128)) + [MAX_QUERIES]


def group_key(key):
    return tuple(key[:1] + key[2:])


def freeze_profiles(root):
    result = {}
    for name in KERNELS:
        groups = {}
        for p in sorted(Path(root).rglob(name+'.autotune.json')):
            d = json.loads(p.read_text())
            key = d['key']
            if key[0] != 12 or not 0 < key[1] <= MAX_QUERIES or key[2] > MAX_KEYS:
                continue
            choices = [(cfg,t) for cfg,t in d['configs_timings']
                       if all(math.isfinite(v) for v in t) and cfg.get('pre_hook') is None]
            if not choices:
                continue
            cfg, timing = min(choices, key=lambda x:x[1])
            row = dict(key=key,config=cfg,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                       profile_median_ms=timing[0])
            groups.setdefault(group_key(key),{})[key[1]] = row
        selected = []
        for rows in groups.values():
            queries = sorted(rows)
            keep = {min(queries,key=lambda q:(abs(q-target),q<target,q)) for target in TARGET_QUERIES}
            # Full native shape remains exact in the frozen hardware lookup.
            if MAX_QUERIES in rows:
                keep.add(MAX_QUERIES)
            selected.extend(rows[q] for q in sorted(keep))
        result[name] = selected
    assert result['_flash_attention_2_tma_kernel']
    return dict(schema='tidekv_fourframe_attention_tile_lookup/v1',kernels=result,
                query_targets=TARGET_QUERIES,selection='nearest query length, identical other geometry and dtypes',
                no_padding=True,no_quality_based_selection=True,tidekv_specific=False)


class FrozenDispatch:
    def __init__(self, tuner, rows, query_bucket=0):
        self.tuner = tuner
        self.original_run = tuner.run
        self.original_bench = tuner._bench
        self.calls = self.exact_profile_calls = self.nearest_profile_calls = 0
        self.forbidden_bench_calls = 0
        self.query_bucket = query_bucket
        self.groups = {}
        import triton
        for row in rows:
            key = row['key']
            self.groups.setdefault(group_key(key),{})[key[1]] = triton.Config(**row['config'])
        assert tuner.keys[:3] == ['num_heads','query_length','key_length']

    def run(self, *args, **kwargs):
        all_args = {**dict(zip(self.tuner.arg_names,args)),**kwargs}
        used = {k:v for k,v in all_args.items() if k in self.tuner.arg_names}
        key = [used[k] for k in self.tuner.keys if k in used]
        key += [str(v.dtype) for v in used.values() if hasattr(v,'dtype')]
        candidates = self.groups.get(group_key(key))
        if not candidates:
            raise RuntimeError('Frozen attention has no profile for geometry '+str(key))
        query = key[1]
        target = min(MAX_QUERIES,((query+self.query_bucket-1)//self.query_bucket)*self.query_bucket) if self.query_bucket else query
        selected = min(candidates,key=lambda q:(abs(q-target),q<target,q))
        self.tuner.cache[tuple(key)] = candidates[selected]
        self.calls += 1
        self.exact_profile_calls += int(selected==query)
        self.nearest_profile_calls += int(selected!=query)
        return self.original_run(*args,**kwargs)

    def forbidden_bench(self,*args,**kwargs):
        self.forbidden_bench_calls += 1
        raise RuntimeError('Online attention benchmarking is forbidden in this run')

    def install(self):
        self.tuner.run = self.run
        self.tuner._bench = self.forbidden_bench

    def restore(self):
        self.tuner.run = self.original_run
        self.tuner._bench = self.original_bench

    def counters(self):
        return dict(calls=self.calls,exact_profile_calls=self.exact_profile_calls,
                    nearest_profile_calls=self.nearest_profile_calls,
                    forbidden_bench_calls=self.forbidden_bench_calls)


def install(path,query_bucket=0):
    assert query_bucket in (0,128)
    data = json.loads(Path(path).read_text())
    dispatches = []
    for name,module in KERNELS.items():
        tuner = getattr(importlib.import_module(module),name)
        dispatch = FrozenDispatch(tuner,data['kernels'][name],query_bucket=query_bucket)
        dispatch.install()
        dispatches.append(dispatch)
    return dispatches


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a = parser.parse_args()
    assert not a.output.exists()
    d = freeze_profiles(a.cache_root)
    a.output.write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps(dict(output=str(a.output),sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),
        profiles={k:len(v) for k,v in d['kernels'].items()},bytes=a.output.stat().st_size)))
