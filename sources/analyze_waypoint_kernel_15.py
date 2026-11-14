"""Single perturbed kernel trace, with complete interval and name accounting."""
from collections import Counter,defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path

R=Path('/home/ws/work/kv_video_exp');B=R/'runs/waypoint_kernel_15';O=R/'reports/Waypoint_Kernel_15'
PROTOCOL_SHA='808e8bfb816d1c7e4a4faa7e0e8100aa036d6351b292968e1ac8f948bf2d156e'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def intervals(rows):
    edges=defaultdict(int)
    for r in rows:edges[r['start_ns']]+=1;edges[r['start_ns']+r['duration_ns']]-=1
    if not edges:return dict(sum_ns=0,union_ns=0,overlap_ns=0,span_ns=0)
    active=0;last=min(edges);union=overlap=0
    for t in sorted(edges):
        delta=t-last
        if active:union+=delta
        if active>1:overlap+=delta
        active+=edges[t];assert active>=0;last=t
    assert active==0
    return dict(sum_ns=sum(r['duration_ns'] for r in rows),union_ns=union,overlap_ns=overlap,span_ns=max(edges)-min(edges))


def main():
    assert intervals([dict(start_ns=0,duration_ns=10),dict(start_ns=5,duration_ns=10)])==dict(sum_ns=20,union_ns=15,overlap_ns=5,span_ns=15)
    status=json.loads((B/'status.json').read_text());assert status['status']=='completed_kernel15' and status['same_engine_all_modes_exact']
    assert sha(B/'sources/Waypoint_Kernel_15_protocol.json')==PROTOCOL_SHA
    reference=None;windows=[];raw=[]
    for i,mode in enumerate(['observed_before','profiled','observed_after']):
        d=json.loads((B/f'run{i}.json').read_text());raw.append(d)
        assert d['mode']==mode and d['ordinal']==i and d['protocol_sha256']==PROTOCOL_SHA
        assert d['new_graphs']==0 and d['tasks_drained'] and d['private_tasks_created']==0
        assert len(d['rows'])==16 and all(r['finite'] for r in d['rows'])
        key=[d['prefix'],d['prefix_KV'],[r['rgb_sha256'] for r in d['rows']],d['final_KV'],d['final_rng']]
        if reference is None:reference=key
        else:assert reference==key
        wall=(d['window_end_ns']-d['window_start_ns'])/1e6
        windows.append(dict(mode=mode,wall_ms=wall,ms_per_block=wall/16,diagnostic_window_fps=64000/wall))
    assert sha(B/'trace.json')==raw[1]['trace']['sha256']
    trace=json.loads((B/'trace.json').read_text())
    events=[e for e in trace['traceEvents'] if e.get('ph')=='X' and e.get('cat') in ['kernel','gpu_memcpy','gpu_memset']]
    assert any(e['cat']=='kernel' for e in events),'No actual GPU kernel events; attribution is not qualified'
    origin=min(Decimal(str(e['ts'])) for e in events);rows=[]
    for i,e in enumerate(events):
        args=e['args'];assert args.get('device',0)==0
        row=dict(source_index=i,name=e['name'],event_type=e['cat'],
            start_ns=int((Decimal(str(e['ts']))-origin)*1000),duration_ns=int(Decimal(str(e['dur']))*1000),
            stream=args.get('stream'),graph_id=args.get('graph id',0),bytes=args.get('bytes',0))
        assert row['duration_ns']>=0;rows.append(row)
    kernels=[r for r in rows if r['event_type']=='kernel'];names=defaultdict(list);graphs=defaultdict(list)
    for r in kernels:names[r['name']].append(r);graphs[str(r['graph_id'])].append(r)
    totals=[dict(name=n,count=len(v),sum_ms=sum(r['duration_ns'] for r in v)/1e6,
        mean_us=sum(r['duration_ns'] for r in v)/len(v)/1000) for n,v in names.items()]
    totals.sort(key=lambda x:x['sum_ms'],reverse=True)
    graph_results=[]
    for gid,rr in graphs.items():
        counts=Counter(r['name'] for r in rr)
        graph_results.append(dict(graph_id=gid,events=len(rr),intervals=intervals(rr),names=dict(counts)))
    out=dict(status='completed_kernel15_attribution',protocol_sha256=PROTOCOL_SHA,windows=windows,
        trace_sha256=sha(B/'trace.json'),trace_bytes=(B/'trace.json').stat().st_size,
        exact_same_engine_blocks=48,kernel_count=len(kernels),all_GPU_events=len(rows),
        all_GPU_intervals=intervals(rows),kernel_intervals=intervals(kernels),graphs=graph_results,
        kernel_names=totals,
        scope=['One instrumented16block replay, not unbiased kernel timings or a measuredoptimization.',
               'SummedGPU durations and intervalunion are descriptive, not predicted removablecriticalpath time.',
               'Three same-input windows verify model state and show profilerperturbation; no backend/schedulecomparison.',
               'Kernel names may combine multipleoperations; classification requiresgeneratedsource, not substring speedupclaims.'])
    O.mkdir(exist_ok=False)
    (O/'summary.json').write_text(json.dumps(out,indent=2)+'\n');(O/'events.json').write_text(json.dumps(rows)+'\n')
    paths=[B/'status.json',B/'trace.json',B/'source_manifest.json',Path(__file__)]+[B/f'run{i}.json' for i in range(3)]
    (O/'manifest.json').write_text(json.dumps(dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in paths]),indent=2)+'\n')
    print(json.dumps(dict(status=out['status'],windows=windows,kernel_count=len(kernels),trace_bytes=out['trace_bytes'],intervals=out['kernel_intervals'],top=totals[:25],graphs=[dict(id=x['graph_id'],events=x['events'],intervals=x['intervals']) for x in graph_results])))


if __name__=='__main__':main()
