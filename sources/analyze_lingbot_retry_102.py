"""Verify recorded output and compute paired contrasts from device-side JSON records."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

p = argparse.ArgumentParser()
p.add_argument('data', type=Path)
p.add_argument('protocol', type=Path)
p.add_argument('out', type=Path)
args = p.parse_args()
args.out.mkdir(exist_ok=True)
load = lambda file: json.loads(file.read_text())
protocol = load(args.protocol)
complete = load(args.data/'complete.json')
assert complete['passed'] and complete['formal'] == 25
arms = protocol['arms']
reference = load(args.data/'qualification_reference.json')
assert len(reference['rgb']) == 48 and set(map(int, reference['cache'])) == set(protocol['cache_digest_at'])
keyset = ['rgb', 'frames', 'initial_rng', 'rng', 'pose']
rows, peaks = [], defaultdict(list)
cancel = protocol['cancel']
for arm in arms:
    qual = load(args.data/f'qualification_{arm}.json')
    assert all(reference[k] == qual[k] for k in [*keyset, 'cache'])
    for r in range(1, 6):
        rec = load(args.data/f'formal_{r}_{arm}.json')
        assert all(reference[k] == rec[k] for k in keyset)
        assert rec['new_graphs'] == rec['new_kernels'] == 0
        assert [e['index'] for e in rec['events']] == cancel
        peaks[arm].append(rec['peak'] / 2**20)
        retries = {s['index']: s for s in rec['snapshots'] if s['retry']}
        first = {s['index']: s for s in rec['snapshots'] if not s['retry']}
        assert list(retries) == cancel and len(first) == 30
        for e in rec['events']:
            i = e['index']
            snap = retries[i]
            assert e['refresh'] == snap['refresh'] == ((i-18)%4 == 0)
            bytes_new = snap['new_KV_copy_bytes']
            if not e['refresh']:
                assert snap['owned_KV_bytes'] > 0
            expected = snap['owned_KV_bytes'] if arm in ('roll_copy', 'row') else 0
            assert bytes_new == expected
            assert e['gate_ns'] < e['recovered_ns'] < e['host_ns'] < e['committed_ns']
            def ms(k): return (e[k]-e['gate_ns'])/1e6
            rows.append(dict(round=r, arm=arm, index=i, refresh=e['refresh'],
                        recover_ms=ms('recovered_ns'), host_ms=ms('host_ns'), commit_ms=ms('committed_ns'),
                        first_new_KV_MiB=first[i]['new_KV_copy_bytes']/2**20,
                        retry_new_KV_MiB=bytes_new/2**20))
with (args.out/'events.csv').open('w') as f:
    w = csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

groups = dict(all=cancel, refresh=[i for i in cancel if (i-18)%4 == 0],
              nonrefresh=[i for i in cancel if (i-18)%4])
means, comparisons = {}, {}
for group, indices in groups.items():
    by_arm = {a: [v for v in rows if v['arm']==a and v['index'] in indices] for a in arms}
    means[group] = {a:{k: mean(v[k] for v in by_arm[a]) for k in
                   ['recover_ms','host_ms','commit_ms','first_new_KV_MiB','retry_new_KV_MiB']} for a in arms}
    comparisons[group] = {}
    for a,b in [('row','tide'),('row','row_share'),('row_share','tide'),('row','roll_copy'),
                ('roll_copy','tide'),('ordinary_direct','tide')]:
        left={(v['round'],v['index']): v['host_ms'] for v in by_arm[a]}
        right={(v['round'],v['index']): v['host_ms'] for v in by_arm[b]}
        assert left.keys() == right.keys()
        delta={k:left[k]-right[k] for k in left}
        round_deltas=[mean(v for (r,i),v in delta.items() if r==round_id) for round_id in range(1,6)]
        comparisons[group][a+'__'+b] = dict(mean_saved_ms=mean(delta.values()),
            percent_saved=100*mean(delta.values())/mean(left.values()),
            paired_median_ms=median(delta.values()), positive=sum(v>0 for v in delta.values()),
            total=len(delta), round_means_ms=round_deltas)
summary = dict(schema='tidekv_lingbot_retry102/summary/v1', protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
               completed=complete, groups=groups, means=means, paired=comparisons,
               peak_MiB={a:dict(min=min(v),max=max(v)) for a,v in peaks.items()},
               checks=dict(cache_blocks=sorted(map(int,reference['cache'])), rgb_blocks=len(reference['rgb']),
                           reference_rgb_frames=sum(reference['frames']), final_rng_match=True,
                           formal_no_new_graphs_or_kernels=True),
               reference_cache_sha256=reference['cache'])
(args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.data.glob('*.json'))}
assert len(files)==32
(args.out/'manifest.json').write_text(json.dumps(dict(raw=str(args.data), sha256=files),indent=2)+'\n')
for group in groups:
    print(group, {a:round(m['host_ms'],3) for a,m in means[group].items()})
