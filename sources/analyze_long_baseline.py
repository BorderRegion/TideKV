"""Analyze all observation time, preserving early termination and idle tails.
Headless callback metrics are not physical display or correct-action labels.
"""
import argparse,json,math,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--actions',type=Path,required=True);p.add_argument('--duration',type=float,default=480);p.add_argument('--fps',type=float,default=40);a=p.parse_args();assert a.fps>0
r=json.loads((a.run/'raw.json').read_text());events=r['events'];actions=json.loads(a.actions.read_text())
injected=[e for e in events if e['kind']=='input_inject']
assert len(injected)==len(actions), 'Incomplete injection schedule: retain raw run and investigate'
assert all((e['type'],e['code'])==tuple(v[1:]) for e,v in zip(injected,actions))
bases=[e['planned_ms']-v[0] for e,v in zip(injected,actions)]
assert max(bases)-min(bases)<.001
start=statistics.median(bases);end=start+a.duration*1000
mapping={};generations=set()
for e in events:
 m=e.get('message',{})
 if e['kind']=='server_message' and isinstance(m,dict) and m.get('type')=='webrtc_frames':
  generations.add(m['generation_id'])
  for f in m['frames']:
   key=f['rtp_timestamp']
   if key in mapping: assert mapping[key]['game']==f['game'], 'Ambiguous RTP'
   mapping[key]=f
assert len(generations)==1, 'Multiple sessions must be analyzed separately'
frames=[e for e in events if e['kind']=='frame_present' and start<=e['browser_ms']<=end]
matched=[(e,mapping.get(e['meta'].get('rtpTimestamp'))) for e in frames]
missing=sum(m is None for e,m in matched)
fresh=[];seen=set()
for e,m in matched:
 key=e['meta'].get('rtpTimestamp')
 if key not in seen:
  fresh.append((e,m));seen.add(key)
gaps=[b[0]['browser_ms']-x[0]['browser_ms'] for x,b in zip(fresh,fresh[1:])]
# Bin clipped stall intervals: permit 1.5 target periods, then count full
# excess until the next fresh frame, including right-censored idle tail.
grace_ms=1500/a.fps
points=[start]+[x[0]['browser_ms'] for x in fresh]+[end]
stalls=[(x+grace_ms,y) for x,y in zip(points,points[1:]) if y>x+grace_ms]
bins=[]
for i in range(math.ceil(a.duration/30)):
 lo=start+i*30000;hi=min(end,lo+30000);fs=[(e,m) for e,m in fresh if lo<=e['browser_ms']<hi];valid=[(e,m) for e,m in fs if m]
 sim=None
 if len(valid)>1:
  dt=(valid[-1][0]['browser_ms']-valid[0][0]['browser_ms'])/1000
  if dt:sim=(valid[-1][1]['game']['simulation_time']-valid[0][1]['game']['simulation_time'])/dt
 bins.append(dict(start_s=i*30,duration_s=(hi-lo)/1000,fresh_callbacks=len(fs),fresh_callback_fps=len(fs)*1000/(hi-lo),stall_excess_fraction=sum(max(0,min(hi,y)-max(lo,x)) for x,y in stalls)/(hi-lo),simulation_progress_per_browser_second=sim,last_game_frame=valid[-1][1]['game']['frame'] if valid else None))
clocks=[]
for phase in dict.fromkeys(x['phase'] for x in r['clock_calibration']):
 xs=[x for x in r['clock_calibration'] if x['phase']==phase]
 # Browser timer quantization allowance matches analyze_browser.py.
 low=max(x['host_start_ns']-x['browser_ms']*1e6-100000 for x in xs)
 high=min(x['host_end_ns']-x['browser_ms']*1e6+100000 for x in xs)
 clocks.append(dict(phase=phase,offset_lower_ns=low,offset_upper_ns=high,consistent=low<=high,width_ms=(high-low)/1e6))
ref=clocks[0]
for c in clocks:
 c['offset_change_lower_ms']=(c['offset_lower_ns']-ref['offset_upper_ns'])/1e6
 c['offset_change_upper_ms']=(c['offset_upper_ns']-ref['offset_lower_ns'])/1e6
server=r.get('debug',{}).get('server',{}) or {}
terminal_events=[e for e in events if e['kind']=='server_message' and isinstance(e.get('message'),dict) and e['message'].get('type')=='ended']
end_reason=terminal_events[-1]['message'].get('reason') if terminal_events else server.get('ended')
last=fresh[-1][0]['browser_ms'] if fresh else start
last_game=next((m['game'] for e,m in reversed(fresh) if m),None)
summary=dict(run=a.run.name,scope='B0 long development diagnostic, headless same-host browser callbacks; no visual response labels',requested_observation_s=a.duration,target_fps=a.fps,stall_grace_ms=grace_ms,observation_start_browser_ms=start,observation_end_browser_ms=end,session_ids=sorted(generations),session_end_reason=end_reason,terminal_events=terminal_events,fresh_frame_coverage_s=(last-start)/1000,unobserved_fresh_tail_s=(end-last)/1000,complete_requested_trajectory=bool(fresh and last>=end-1000 and not end_reason),complete_eight_minute_trajectory=bool(a.duration>=480 and fresh and last>=end-1000 and not end_reason),callback_count=len(frames),unique_rtp_count=len(fresh),missing_metadata=missing,total_decoded_frames=r['video'],max_inter_callback_gap_ms=max(gaps) if gaps else None,stall_excess_fraction_including_idle_tail=sum(y-x for x,y in stalls)/(end-start),last_game_state=last_game,injected_edges=len(injected),injected_after_last_fresh_frame=sum(e['browser_ms']>last for e in injected),injection_lateness_ms_max=max(e['browser_ms']-e['planned_ms'] for e in injected),server=server,page_errors=r['page_errors'],visual_correct_response='UNRESOLVED',bins=bins,clock_calibration=clocks)
(a.run/'long_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:summary[k] for k in ('run','complete_requested_trajectory','complete_eight_minute_trajectory','session_end_reason','fresh_frame_coverage_s','unobserved_fresh_tail_s','unique_rtp_count','injected_edges','injected_after_last_fresh_frame','missing_metadata','page_errors')}))
