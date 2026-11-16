"""Read existing CUDA traces locally on5080; no new GPU or model execution.

The lane-preserving calculation is deliberately a restricted scheduling
relaxation. It is NOT an upper bound on arbitrary ROB, batching, kernel changes,
stream reassignment, or a different quality/workload policy.
"""
from collections import defaultdict
import csv
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'
P=R/'runs/active_kv_quality_profile_01'
OUT=R/'reports/Active_KV_Scheduling_Headroom_01'
PROTOCOL=D/'Active_KV_Scheduling_Headroom_Protocol_01.json'


def load(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def merged(intervals):
    result=[]
    for start,end in sorted(intervals):
        assert end>=start
        if result and start<=result[-1][1]:result[-1]=(result[-1][0],max(end,result[-1][1]))
        else:result.append((start,end))
    return result


def duration(intervals):return sum(b-a for a,b in merged(intervals))


def independent_partition(ks,hs,start,end):
    events=defaultdict(lambda:[0,0])
    for which,intervals in enumerate((ks,hs)):
        for a,b in intervals:events[a][which]+=1;events[b][which]-=1
    active=[0,0];cursor=start;parts=defaultdict(int)
    for t,delta in sorted(events.items()):
        parts[tuple(n>0 for n in active)]+=t-cursor
        active=[active[i]+delta[i] for i in range(2)];assert min(active)>=0;cursor=t
    parts[tuple(n>0 for n in active)]+=end-cursor
    assert active==[0,0]
    return parts


def main():
    protocol=load(PROTOCOL);old=load(P/'analysis_01.json')
    assert old['status']=='audited_actual_KV_prefetch_copy_compute_overlap'
    trace=P/'trace.sqlite';trace_sha=sha(trace);assert trace_sha==old['trace_sqlite_sha256']
    application=P/'application';status=load(application/'status.json');assert status['status']=='completed_active_KV_quality_bench'
    con=sqlite3.connect('file:'+str(trace)+'?mode=ro',uri=True)
    enums={name:i for i,name,label in con.execute('select * from ENUM_CUDA_MEMCPY_OPER')};htod=enums['CUDA_MEMCPY_KIND_HTOD']
    ranges=con.execute("select coalesce(n.text,s.value),n.start,n.end from NVTX_EVENTS n left join StringIds s on n.textId=s.id where coalesce(n.text,s.value) like 'KVRT_QUALITY_QUERY_%' and n.end is not null order by n.start").fetchall()
    assert len(ranges)==9
    all_tables=[r[0] for r in con.execute("select name from sqlite_master where type='table'")]
    rows=[];details=[]
    for label,start,end in ranges:
        cellindex,qindex=map(int,label.rsplit('_',2)[1:]);cell=status['cells'][cellindex];query=cell['queries'][qindex]
        previous=next(x for x in old['rows'] if x['arm']==cell['arm'] and x['position']==query['position'])
        assert previous['exact_main_output_match']
        k=con.execute('select start,end,deviceId,contextId,globalPid,streamId from CUPTI_ACTIVITY_KIND_KERNEL where start<? and end>?',(end,start)).fetchall()
        c=con.execute('select start,end,deviceId,contextId,globalPid,streamId,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where start<? and end>?',(end,start)).fetchall()
        memset=[]
        if 'CUPTI_ACTIVITY_KIND_MEMSET' in all_tables:
            memset=con.execute('select start,end,deviceId,contextId,globalPid,streamId from CUPTI_ACTIVITY_KIND_MEMSET where start<? and end>?',(end,start)).fetchall()
        clip=lambda event:(max(start,event[0]),min(end,event[1]))
        ks=[clip(x) for x in k];hs=[clip(x) for x in c if x[7]==htod]
        ku,hu,union=duration(ks),duration(hs),duration(ks+hs)
        overlap=ku+hu-union;span=end-start;neither=span-union
        assert min(overlap,neither)>=0
        sweep=independent_partition(ks,hs,start,end)
        assert [sweep[(True,False)],sweep[(False,True)],sweep[(True,True)],sweep[(False,False)]]==[ku-overlap,hu-overlap,overlap,neither]
        for key,value in [('kernel_union_ms',ku/1e6),('H2D_union_ms',hu/1e6),('copy_kernel_overlap_ms',overlap/1e6)]:
            assert abs(value-previous[key])<1e-5,(label,key,value,previous[key])
        lanes=defaultdict(list)
        for event in k+c+memset:lanes[tuple(event[2:6])].append(clip(event))
        lane_service={str(key):sum(b-a for a,b in intervals) for key,intervals in lanes.items()}
        lane_overlap={str(key):sum(b-a for a,b in intervals)-duration(intervals) for key,intervals in lanes.items()}
        overlap_lanes={key:v for key,v in lane_overlap.items() if v>0}
        bound=max(lane_service.values()) if not overlap_lanes else None
        if bound is not None:assert 0<bound<=span
        kinds={}
        for kind in sorted({x[7] for x in c}):kinds[str(kind)]=dict(activities=sum(x[7]==kind for x in c),bytes=sum(x[6] for x in c if x[7]==kind))
        crossing=sum(x[0]<start or x[1]>end for x in k+c+memset)
        assert crossing==0,'Boundary-crossing work requires a separately scoped interpretation'
        row=dict(arm=cell['arm'],position=query['position'],profiled_NVTX_span_ms=span/1e6,
            kernel_only_ms=(ku-overlap)/1e6,H2D_only_ms=(hu-overlap)/1e6,
            kernel_and_H2D_ms=overlap/1e6,neither_traced_kernel_nor_H2D_ms=neither/1e6,
            H2D_union_ms=hu/1e6,kernel_union_ms=ku/1e6,H2D_hidden_fraction=overlap/hu,
            H2D_DMA_bytes=sum(x[6] for x in c if x[7]==htod),kernel_activities=len(k),
            observed_activity_lanes=len(lanes),lanes_with_overlapping_activity_intervals=len(overlap_lanes),
            restricted_fixed_observed_lane_service_lower_bound_ms=None if bound is None else bound/1e6,
            restricted_fixed_lane_best_case_speedup_cap=None if bound is None else span/bound,
            restricted_fixed_lane_max_time_reduction_fraction=None if bound is None else 1-bound/span,
            primary_performance_sample=False,arbitrary_ROB_upper_bound_identified=False,
            exact_unprofiled_output_match=True)
        assert abs(row['kernel_only_ms']+row['H2D_only_ms']+row['kernel_and_H2D_ms']+row['neither_traced_kernel_nor_H2D_ms']-row['profiled_NVTX_span_ms'])<1e-8
        rows.append(row);details.append(dict(label=label,range_start_ns=start,range_end_ns=end,
            lane_service_ns=lane_service,lane_overlap_ns=overlap_lanes,
            copy_kind_counts=kinds,boundary_crossings=crossing,selected_result_sha256=sha(application/cell['name']/query['position']/'result.json')))
    con.close();assert sha(trace)==trace_sha
    for position in ('early','middle','late'):
        group=[r for r in rows if r['position']==position]
        assert len(group)==3 and len({r['H2D_DMA_bytes'] for r in group})==1
    OUT.mkdir(exist_ok=False)
    with (OUT/'profile_interval_accounting.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(status='completed_CPU_trace_scheduling_headroom_diagnostic',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        rows=rows,details=details,trace_sha256=trace_sha,trace_bytes=trace.stat().st_size,
        previous_profile_analysis_sha256=sha(P/'analysis_01.json'),protocol_sha256=sha(PROTOCOL),source_sha256=sha(__file__),
        query_count=9,unique_question_positions=3,input_context_groups=1,independent_integer_sweep_checks=9,
        new_GPU_jobs=0,new_model_download_bytes=0,network_raw_trace_bytes=0,
        arbitrary_ROB_upper_bound_identified=False,stream_reassignment_or_kernel_work_change_bounded=False,
        CUDA_graph_dependency_edges_reconstructed=False,
        key_scope='Each reported cap assumes identical measured operation durations and a frozen sequential order for every observed lane. It is not a physical CUDA dependency DAG or an unrestricted ROB bound.',
        limits=protocol['limits'])
    write(OUT/'analysis.json',result);shutil.copy2(PROTOCOL,OUT/PROTOCOL.name);shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    lines=['真实KV内存卸载轨迹：剩余调度空间诊断','',
        '仅分析既有9个development请求区间；SQLite与原始输出保持不变，无新GPU运行或模型下载。',
        '按同一early/middle/late位置，三种搬运方法H2D DMA字节数完全相同。按需双缓冲已隐藏大部分搬运时间。',
        'kernel-only、H2D-only、重叠、两者皆无四部分严格相加为NVTX区间；“两者皆无”不等于GPU空闲或全部可省CPU开销。',
        '下列cap仅是假设每个活动的已测时长不变，并冻结每个观察lane的串行顺序，允许免费完美重叠/移除其余约束时的乐观值。',
        'trace未重建CUDA graph物理依赖边；换stream、改变batch/工作量/精度/质量策略，或减少拷贝竞争导致kernel时长变化，都不受此cap约束。绝不称为任意ROB方法的理论上限。','']
    for r in rows:
        cap=r['restricted_fixed_lane_best_case_speedup_cap']
        lines.append(f"{r['arm']} {r['position']}: span={r['profiled_NVTX_span_ms']:.3f}ms, H2D隐藏={100*r['H2D_hidden_fraction']:.1f}%, 单独暴露拷贝={r['H2D_only_ms']:.3f}ms, 受限cap="+('不计算（同lane有重叠）' if cap is None else f'{cap:.3f}x'))
    lines += ['','这些区间有profiling开销且仅一个开发context，不是主要性能、独立确认或最终交付/物理呈现。',
        'DMA字节不包含GPU对mapped hostKV的直接读写，因此不能拿它当全部PCIe流量或带宽饱和证明。',
        '如果新的生命周期/ROB只是更早发相同搬运，必须优于已重叠的普通双缓冲；若改变必需字节/批处理/近似质量，需要单独对照与适用质量验证。',
        '这份诊断不依赖也不合并旧100或新24人工评分；LLM事实题质量与视频复合Q仍分开。']
    (OUT/'真实KV压力与剩余调度空间.txt').write_text('\n'.join(lines)+'\n')
    write(OUT/'manifest.json',{p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.iterdir() if p.is_file()})
    print(json.dumps(dict(report=str(OUT),analysis_sha256=sha(OUT/'analysis.json'),manifest_sha256=sha(OUT/'manifest.json'),
        files=len(load(OUT/'manifest.json')),
        compact_rows=[{k:r[k] for k in ['arm','position','H2D_hidden_fraction','H2D_only_ms',
            'restricted_fixed_lane_best_case_speedup_cap','lanes_with_overlapping_activity_intervals']} for r in rows]),ensure_ascii=False))


if __name__=='__main__':main()
