"""Read observed quality/RTC counters. Never equate missing callbacks with drops."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run_id');a=p.parse_args()
r=Path.home()/'work/kv_video_exp';d=r/'runs'/a.run_id;rawpath=d/'raw.json'
raw=json.loads(rawpath.read_text());s=json.loads((d/'long_summary.json').read_text())
start=s['observation_start_browser_ms'];end=s['observation_end_browser_ms']
events=[x for x in raw['events'] if start<=x['browser_ms']<=end]
quality=[x for x in events if x['kind']=='playback_quality'];rtc=[x for x in events if x['kind']=='rtc_inbound_video_stats']
assert len(quality)>=60,'missing quality samples'
first,last=quality[0],quality[-1];duration=(last['browser_ms']-first['browser_ms'])/1000
delta={k:last['quality'][k]-first['quality'][k] for k in ['totalVideoFrames','droppedVideoFrames','corruptedVideoFrames']}
assert duration>0 and all(v>=0 for v in delta.values()),'quality reset or invalid interval'
groups={}
for e in rtc:
 for x in e['reports']:groups.setdefault(x['id'],[]).append((e['browser_ms'],x))
fields=['framesReceived','framesDecoded','framesDropped','keyFramesDecoded','freezeCount','totalFreezesDuration','pauseCount','totalPausesDuration','totalDecodeTime','totalProcessingDelay','jitterBufferDelay','jitterBufferEmittedCount','packetsLost','packetsReceived']
reports=[]
for report_id,rows in groups.items():
 if len(rows)<2:continue
 t0,x0=rows[0];t1,x1=rows[-1];values={}
 for k in fields:
  if isinstance(x0.get(k),(int,float)) and isinstance(x1.get(k),(int,float)):
   values[k]=dict(first=x0[k],last=x1[k],delta=x1[k]-x0[k])
 reports.append(dict(report_id=report_id,observed_interval_s=(t1-t0)/1000,samples=len(rows),counters=values))
result=dict(run_id=a.run_id,quality_samples=len(quality),quality_observed_interval_s=duration,quality_counter_deltas=delta,quality_total_minus_dropped_rate=(delta['totalVideoFrames']-delta['droppedVideoFrames'])/duration,rtc_sample_events=len(rtc),rtc_video_reports=reports,errors=[e for e in events if e['kind']=='playback_quality_error'],scope='Browser API counters over observed1Hz sampling intervals. RTC and playback-quality counters have distinct pipeline scope; do not merge drop counts. No missing-frame timestamps, physical photons, or correct-action responses reconstructed.',raw_sha256=hashlib.sha256(rawpath.read_bytes()).hexdigest())
(d/'browser_quality_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

