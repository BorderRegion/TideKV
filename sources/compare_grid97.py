"""Small paired and stratified summaries derived from the registered endpoints."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean,median

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def compare(path,output):
    s=json.loads((path/'summary.json').read_text())
    assert s['complete'] and s['completed_runs']==144
    stats={x['arm']:x for x in s['by_arm']}
    pairs=read(path/'pairs.csv')
    cells={(r['scene'],r['motion'],r['timing'],r['arm']):r for r in s['cells']}
    matched=read(path/'matched_cancellations.csv')
    arm_summary={}
    for col in ['latency_ms_p95','latency_ms_mean','mean_run_gap_P95_ms','worst_gap_ms','frames_3s_mean','peak_MiB_mean','kv_copy_MiB_per_run']:
        row,tide=[stats[a][col] for a in ('row','tide')]
        arm_summary[col]=dict(row=row,tide=tide,change_percent=100*(tide-row)/row)
    for col in ['gap_p95_ms','gap_max_ms','misses','frames_3s']:
        data=[float(r['delta_'+col]) for r in pairs if r['baseline']=='row']
        assert len(data)==36
        arm_summary[col+'_paired']=dict(lower=sum(x<0 for x in data),equal=data.count(0),higher=sum(x>0 for x in data))
    recovery={}
    for name,rs in [('all',matched),('refresh',[r for r in matched if r['refresh']=='True']),('retain',[r for r in matched if r['refresh']=='False'])]:
        block=dict(count=len(rs))
        for kind in ['recovery','replacement']:
            if not rs:continue
            a=[float(r[f'row_{kind}_ms']) for r in rs]
            b=[float(r[f'tide_{kind}_ms']) for r in rs]
            ds=[x-y for x,y in zip(a,b,strict=True)]
            block[kind]=dict(row_mean_ms=mean(a),tide_mean_ms=mean(b),paired_saving_mean_ms=mean(ds),
                             paired_saving_median_ms=median(ds),paired_positive=sum(x>0 for x in ds),
                             reduction_percent=100*mean(ds)/mean(a))
        recovery[name]=block
    cell_rows=[]
    for scene,motion,timing in sorted({k[:3] for k in cells}):
        values={arm:cells[(scene,motion,timing,arm)] for arm in stats}
        x=dict(scene=scene,motion=motion,timing=timing)
        for arm,r in values.items():x[arm+'_misses']=r['misses']
        for arm in ('row','tide'):
            r=values[arm]
            for col in ('latency_ms_p95','mean_run_gap_P95_ms','frames_3s_mean'):
                x[arm+'_'+col]=r[col]
        cell_rows.append(x)
    out=dict(base_comparison=arm_summary,matched_cancel=recovery,cells=cell_rows,
             tide_lower_latency_p95_cells=sum(x['row_latency_ms_p95']>x['tide_latency_ms_p95'] for x in cell_rows),
             tide_lower_gap_p95_cells=sum(x['row_mean_run_gap_P95_ms']>x['tide_mean_run_gap_P95_ms'] for x in cell_rows))
    output.write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();compare(a.folder,a.output)
