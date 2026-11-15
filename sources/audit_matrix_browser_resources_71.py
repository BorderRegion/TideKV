"""Post-run resource/capacity accounting on the fixed browser observation window."""
import csv, datetime, json, statistics
from pathlib import Path
from audit_tidekv_endpoint_69 import sha
R=Path('/home/ws/work/kv_video_exp');D=R/'research'

def main():
    summary_path=R/'reports/TideKV_Browser_71_r1/summary.json'
    s=json.loads(summary_path.read_text());assert s['status']=='audited_complete'
    rows=[]
    for trial in s['runs']:
        root=Path(trial['reuse_root']) if 'reuse_root' in trial else R/'runs/matrix_browser_71_r1'/trial['id']
        raw=json.loads((root/'browser/raw.json').read_text())
        injected=[e for e in raw['events'] if e['kind']=='input_inject']
        origin=injected[0]['planned_ms']-10000
        clock=trial['clock'];mono_offset=(clock['offset_lower_ns']+clock['offset_upper_ns'])/2
        wall_offsets=[]
        for e in raw['events']:
            if e['kind']=='server_message' and e['message'].get('type')=='webrtc_frames':
                for f in e['message']['frames']:
                    wall_offsets.append(f['capture_wall_ms']-f['game']['capture_monotonic']*1000)
        wall_offset=statistics.median(wall_offsets)
        # Wall time is used only to select coarse one-second GPU samples;
        # no wall clock is used for callback/latency measurements.
        start=(origin+15000)+mono_offset/1e6+wall_offset
        end=(origin+90000)+mono_offset/1e6+wall_offset
        gpu=[]
        with (root/'gpu.csv').open() as handle:
            for row in csv.reader(handle):
                if len(row)!=5:continue
                try:
                    t=datetime.datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f').timestamp()*1000
                    values=[float(x.strip()) for x in row[1:]]
                except ValueError:continue
                if start<=t<=end:gpu.append(values)
        assert len(gpu)>=65,(trial['id'],len(gpu))
        util,memory,power,clocks=zip(*gpu)
        fps=trial['host_chunk_rate_fps']
        rows.append(dict(id=trial['id'],arm=trial['arm'],visit=trial['visit'],gpu_samples=len(gpu),
            gpu_util_mean_percent=statistics.mean(util),gpu_util_median_percent=statistics.median(util),
            nvidia_memory_mean_MiB=statistics.mean(memory),nvidia_memory_max_MiB=max(memory),
            power_mean_W=statistics.mean(power),sm_clock_median_MHz=statistics.median(clocks),
            host_service_fps=fps,chunk_service_mean_ms=4000/fps,native60_chunk_budget_ms=4000/60,
            additional_service_speedup_required_percent=100*(60/fps-1),
            native_progress_per_wall_second=trial['native_simulation_progress_per_wall_second'],
            gpu_csv_sha256=sha(root/'gpu.csv'),raw_sha256=sha(root/'browser/raw.json'),
            wall_offset_range_ms=max(wall_offsets)-min(wall_offsets)))
    o=R/'reports/TideKV_Browser_71_r1/resources.json'
    assert not o.exists()
    result=dict(schema='tidekv_browser71_resources/v1',status='completed',source_summary_sha256=sha(summary_path),
        auditor_sha256=sha(Path(__file__)),rows=rows,
        scope='nvidia-smi coarse whole-device utilization/memory over fixed75s window, not SM occupancy or model-only utilization. Mean service capacity is distinct from callback pacing. Post-run accounting, no new GPU jobs.')
    o.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
