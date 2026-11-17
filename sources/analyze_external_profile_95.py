"""Account actual trace kernels once; user annotation device spans overlap work."""
from collections import defaultdict


def summarize_trace(events):
    ranges=[e for e in events if e.get('cat')=='user_annotation'
            and e.get('name','').startswith('TideKV.') and e.get('ph')=='X']
    host={e['args']['External id']:e for e in events
          if e.get('cat') in ('cpu_op','cuda_runtime','cuda_driver','user_annotation')
          and 'External id' in e.get('args',{}) and e.get('ph')=='X'}
    kernels={};stages=defaultdict(lambda:dict(kernel_ms=0.,memcpy_ms=0.,memset_ms=0.,memcpy_bytes=0,calls=0))
    category=defaultdict(float)
    for event in events:
        cat=event.get('cat')
        if cat not in ('kernel','gpu_memcpy','gpu_memset'):continue
        ms=float(event['dur'])/1000
        category[cat]+=ms
        launch=host.get(event.get('args',{}).get('External id'))
        stage='unattributed'
        if launch:
            containing=[r for r in ranges if r['pid']==launch['pid'] and r['tid']==launch['tid']
                        and r['ts']<=launch['ts']<r['ts']+r['dur']]
            if containing:stage=min(containing,key=lambda r:r['dur'])['name']
        record=stages[stage];record['calls']+=1
        record[{'kernel':'kernel_ms','gpu_memcpy':'memcpy_ms','gpu_memset':'memset_ms'}[cat]]+=ms
        if cat=='gpu_memcpy':record['memcpy_bytes']+=event.get('args',{}).get('bytes',0)
        if cat=='kernel':
            key=(stage,event['name'])
            r=kernels.setdefault(key,dict(stage=stage,name=event['name'],calls=0,total_device_ms=0.))
            r['calls']+=1;r['total_device_ms']+=ms
    return dict(kernels=sorted(kernels.values(),key=lambda r:r['total_device_ms'],reverse=True),
                stages=dict(stages),device_categories_ms=dict(category),
                total_device_kernel_ms=category['kernel'],
                interpretation='Sum of actual kernel durations, not elapsed wall time; excludes overlapping GPU user-annotation spans. CPU launch External id associates work with stages.')


if __name__=='__main__':
    import argparse,gzip,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('trace',type=Path);a=p.parse_args()
    raw=gzip.decompress(a.trace.read_bytes()) if a.trace.suffix=='.gz' else a.trace.read_bytes()
    print(json.dumps(summarize_trace(json.loads(raw)['traceEvents']),indent=2))
