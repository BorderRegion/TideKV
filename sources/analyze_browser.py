"""Summarize observation coverage and explicitly named conditioned-frame proxies."""
import argparse,json,statistics,collections
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();r=json.loads((a.run/'raw.json').read_text());events=r['events'];frames=[x for x in events if x['kind']=='frame_present'];messages=[x for x in events if x['kind']=='server_message'];mapping={}
for event in messages:
 m=event['message']
 if m['type']=='webrtc_frames':
  for x in m['frames']:mapping[x['rtp_timestamp']]=x
sends=[x for x in events if x['kind']=='input_send'];injected=[x for x in events if x['kind']=='input_inject'];proxies=[]
for index,x in enumerate(injected):
 send=next((y for y in sends if y['browser_ms']>=x['browser_ms']),None)
 seq=send['message']['sequence'] if send else None
 candidates=[f for f in frames if send and f['browser_ms']>=send['browser_ms'] and mapping.get(f['meta'].get('rtpTimestamp'),{}).get('game',{}).get('input_sequence',-1)>=seq]
 f=candidates[0] if candidates else None
 proxies.append(dict(event_id=index,code=x['code'],edge=x['type'],sequence=seq,injection_jitter_ms=x['browser_ms']-x['planned_ms'],conditioned_frame_callback_ms=f['browser_ms']-send['browser_ms'] if f else None,visual_correctness='unresolved',note='Metadata watermark proxy; not correct-action response latency'))
cal={}
for phase in ['before','after']:
 rows=[x for x in r['clock_calibration'] if x['phase']==phase]
 lo=max(x['host_start_ns']-x['browser_ms']*1e6-100000 for x in rows);hi=min(x['host_end_ns']-x['browser_ms']*1e6+100000 for x in rows)
 cal[phase]={'offset_lower_ns':lo,'offset_upper_ns':hi,'intersection_valid':lo<=hi,'width_ms':(hi-lo)/1e6,'browser_rounding_allowance_ms':.1}
summary={'run':a.run.name,'scope':'development observation calibration only','counts':dict(collections.Counter(x['kind'] for x in events)),'decoded_video_frames':r['video'],'callback_rate_hz':(len(frames)-1)*1000/(frames[-1]['now']-frames[0]['now']),'unmatched_callbacks':sum(f['meta'].get('rtpTimestamp') not in mapping for f in frames),'clock_calibration':cal,'page_errors':r['page_errors'],'visual_correctness_labels':'unresolved; no correct-response P95 computed'}
(a.run/'observation_summary.json').write_text(json.dumps(summary,indent=2));(a.run/'conditioned_frame_proxies.json').write_text(json.dumps(proxies,indent=2));print(json.dumps(summary,indent=2))
