"""CPU audit and paired cost summaries; host readiness is not physical display."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def tensor_sha(tensor):
    array=tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


def comparable(record):
    return dict(rows=[{k:v for k,v in row.items() if k not in ['host_ns','maintenance']}
                      for row in record['rows']],
                final=record['final_state_signature'],events=record['events'])


def main(root,report):
    assert not torch.cuda.is_initialized() and not report.exists()
    status=json.loads((root/'status.json').read_text())
    assert status['status']=='completed_costP8_33' and status['sampler_pid'] is None
    assert not Path('/proc',str(status['pid'])).exists()
    assert len(status['runs'])==12 and status['total_generated_blocks']==831
    pp=root/'sources/Waypoint_Cost_P8_33_protocol.json'
    protocol=json.loads(pp.read_text())
    assert protocol['timed_indices']==list(range(164,228))
    assert protocol['quality_basis']['matched_acceptance_band']=='borderline'
    source=json.loads((root/'source_manifest.json').read_text())
    assert source['protocol_sha256']==sha(pp)
    manifest=[dict(path=str(pp),sha256=sha(pp)),dict(path=str(root/'status.json'),sha256=sha(root/'status.json'))]
    for name,expected in protocol['sources'].items():
        path=root/'sources'/name;assert sha(path)==expected
        manifest.append(dict(path=str(path),sha256=expected))
    samples=[]
    with (root/'gpu.csv').open() as stream:
        for item in csv.DictReader(stream,skipinitialspace=True):
            timestamp=datetime.datetime.strptime(item['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc)
            samples.append(dict(time=timestamp,gpu_percent=float(item['utilization.gpu [%]'].split()[0]),
                board_memory_MiB=float(item['memory.used [MiB]'].split()[0]),power_W=float(item['power.draw [W]'].split()[0])))
    manifest.append(dict(path=str(root/'gpu.csv'),sha256=sha(root/'gpu.csv')))
    records={};windows=[];raw_blocks=0;raw_bytes=0
    for entry in status['runs']:
        path=Path(entry['record']);record=json.loads(path.read_text());rows=record['rows']
        assert {k:record[k] for k in ['ordinal','episode','repeat','arm']}==protocol['windows'][record['ordinal']]
        assert record['protocol_sha256']==sha(pp) and record['new_graphs']==0
        assert record['tasks_drained'] and record['final_latest']==227 and record['final_frame_ts']==228
        assert [row['index'] for row in rows]==list(range(164,228))
        assert record['total_clean_groups']==32 and record['final_sync_inside_window']
        assert sum(row['maintenance']['started'] for row in rows)==8
        assert sum(row['maintenance']['completed'] for row in rows)==8
        for row in rows:
            expected=int(row['index']%8<4) if record['arm']=='progressive_P8' else 4*int(row['index']%8==0)
            assert row['maintenance']['clean_units']==expected
        if record['arm']=='native_P8':
            assert not record['events'] and record['sampled_task_owned_peak_bytes']==0
        else:
            assert [x['event'] for x in record['events']]==['retire_group']*32
            assert [(x['parent'],x['part'],x['at']) for x in record['events']]==[(p,k,p+k) for p in range(168,225,8) for k in range(4)]
        start,end=record['window_start_ns'],record['window_end_ns']
        host=np.array([row['host_ns'] for row in rows],dtype=np.int64)
        assert start<host[0]<host[-1]<end and np.all(np.diff(host)>0)
        raw=record['raw']
        if raw is not None:
            pathraw=Path(raw['path']);assert pathraw.stat().st_size==raw['bytes'] and sha(pathraw)==raw['sha256']
            payload=torch.load(pathraw,map_location='cpu',weights_only=False)
            assert set(payload)=={'rgb','latent','noise'} and all(len(x)==64 for x in payload.values())
            for index,row in enumerate(rows):
                for key in ['rgb','latent','noise']:
                    value=payload[key][index]
                    assert tensor_sha(value)==row[key+'_sha256']
                    if key=='rgb':assert tuple(value.shape)==(4,512,1024,3) and value.dtype==torch.uint8
                    else:assert torch.isfinite(value).all().item()
            raw_blocks+=64;raw_bytes+=raw['bytes'];manifest.append(raw);del payload
        elif record['repeat']==0:assert record['arm']=='private_progressive_P8'
        oldpath=root.parent/f"waypoint_complete_p8_32/{record['episode']}_{record['arm']}.json"
        assert sha(oldpath)==protocol['metadata_sha256'][str(oldpath)]
        old=json.loads(oldpath.read_text());oldrows={r['index']:r for r in old['rows']}
        differences={k:sum(row[k]!=oldrows[row['index']][k] for row in rows) for k in ['rgb_sha256','latent_sha256','noise_sha256']}
        assert differences==record['bridge32']['mismatched_rows'] and differences['noise_sha256']==0
        assert old['normal_start_sha256']==record['normal_start_sha256']
        duration_ms=(end-start)/1e6;gaps_ms=np.diff(host)/1e6
        lo=datetime.datetime.fromisoformat(record['wall_start_utc']);hi=datetime.datetime.fromisoformat(record['wall_end_utc'])
        active=[s for s in samples if lo<=s['time']<=hi]
        bar=None if not active else dict(samples=len(active),GPU_utilization_mean_percent=float(np.mean([s['gpu_percent'] for s in active])),
            GPU_utilization_max_percent=max(s['gpu_percent'] for s in active),
            sampled_board_memory_max_MiB=max(s['board_memory_MiB'] for s in active),
            power_mean_W=float(np.mean([s['power_W'] for s in active])))
        windows.append(dict(ordinal=record['ordinal'],episode=record['episode'],repeat=record['repeat'],arm=record['arm'],
            complete_window_ms=duration_ms,mean_complete_block_ms=duration_ms/64,service_fps=256000/duration_ms,
            host_gap_p95_ms=float(np.percentile(gaps_ms,95)),host_gap_max_ms=float(gaps_ms.max()),host_gap_samples=len(gaps_ms),
            maintenance_groups=32,sampled_task_owned_peak_bytes=record['sampled_task_owned_peak_bytes'],
            correction_payload_peak_bytes=record['max_correction_payload_bytes'],allocator_peaks=record['allocator_peaks'],
            retained_diagnostic_GPU_bytes=record['retained_diagnostic_GPU_bytes'],GPU_samples_within_timed_window=bar,
            bridge32=record['bridge32']))
        records[(record['episode'],record['repeat'],record['arm'])]=record
        manifest.append(dict(path=str(path),sha256=sha(path)))
    for episode in [466,467]:
        for arm in ['native_P8','private_progressive_P8','progressive_P8']:
            assert comparable(records[(episode,0,arm)])==comparable(records[(episode,1,arm)])
        for repeat in [0,1]:
            assert comparable(records[(episode,repeat,'private_progressive_P8')])==comparable(records[(episode,repeat,'progressive_P8')])
            inputs=lambda r:[(x['index'],x['buttons'],x['mouse_dx'],x['noise_sha256']) for x in r['rows']]
            reference=records[(episode,repeat,'native_P8')]
            assert all(inputs(records[(episode,repeat,a)])==inputs(reference) for a in ['private_progressive_P8','progressive_P8'])
    paired=[]
    for episode in [466,467]:
        for repeat in [0,1]:
            candidate=next(w for w in windows if (w['episode'],w['repeat'],w['arm'])==(episode,repeat,'progressive_P8'))
            for baseline in ['native_P8','private_progressive_P8']:
                reference=next(w for w in windows if (w['episode'],w['repeat'],w['arm'])==(episode,repeat,baseline))
                paired.append(dict(episode=episode,repeat=repeat,baseline=baseline,
                    service_fps_gain_percent=100*(candidate['service_fps']/reference['service_fps']-1),
                    mean_complete_block_ms_saved=reference['mean_complete_block_ms']-candidate['mean_complete_block_ms'],
                    host_gap_p95_reduction_percent=100*(1-candidate['host_gap_p95_ms']/reference['host_gap_p95_ms']),
                    host_gap_max_reduction_percent=100*(1-candidate['host_gap_max_ms']/reference['host_gap_max_ms'])))
    ranges={}
    for baseline in ['native_P8','private_progressive_P8']:
        selected=[p for p in paired if p['baseline']==baseline]
        ranges[baseline]={k:[min(p[k] for p in selected),max(p[k] for p in selected)] for k in
            ['service_fps_gain_percent','mean_complete_block_ms_saved','host_gap_p95_reduction_percent','host_gap_max_reduction_percent']}
    assert raw_blocks==256 and not torch.cuda.is_initialized()
    summary=dict(status='completed_costP8_33_CPU_audit',checks=dict(timed_windows=12,timed_blocks=768,
        raw_blocks_verified=raw_blocks,raw_bytes=raw_bytes,same_arm_repeat_blocks=384,same_publication_blocks=256,
        no_new_graphs=True,all_tasks_drained=True,CUDA_initialized=False),windows=windows,paired=paired,paired_ranges=ranges,
        quality_basis=protocol['quality_basis'],interpretation='Host-ready gaps and full service costs at equal complete-P8 work. Four paired comparisons per baseline; frame intervals are not independent trials. Board samples include common diagnostic retention/allocator cache. No native60 or physical-display claim; exact32 bridges reported separately from reviewed configuration evidence.')
    report.mkdir(parents=True)
    (report/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (report/'manifest.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n')
    print(json.dumps(dict(status=summary['status'],checks=summary['checks'],paired_ranges=ranges)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/home/ws/work/kv_video_exp/runs/waypoint_cost_p8_33'))
    parser.add_argument('--report',type=Path,default=Path('/home/ws/work/kv_video_exp/reports/Waypoint_Cost_P8_33'))
    args=parser.parse_args();main(args.root,args.report)
