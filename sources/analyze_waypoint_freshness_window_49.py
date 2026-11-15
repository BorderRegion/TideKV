"""Supplemental fixed9-24s arrival-window check; no GPU or new model output."""
import json,hashlib,statistics
from pathlib import Path
from analyze_lingbot_continuous_playout_01 import replay
R=Path('/home/ws/work/kv_video_exp');B=R/'runs/waypoint_freshness_calendar_49';O=R/'reports/Waypoint_Freshness_Calendar_49'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 summary=O/'summary.json';s=json.loads(summary.read_text());assert s['status']=='completed_freshness49_analysis'
 manifest=json.loads((O/'manifest.json').read_text());hashes={a['path']:a['sha256'] for a in manifest['files']}
 results=[]
 for n in range(4):
  p=B/f'run{n}.json';assert sha(p)==hashes[str(p)];d=json.loads(p.read_text());origin=d['origin_ns']
  chunks=[dict(index=136,released_ns=origin-1,frames=1,input={'consumed_ids':[],'admitted_ns':origin-1})]+[dict(index=r['index'],released_ns=r['publication']['published_ns'],frames=4,input=r['input']) for r in d['rows']]
  rows,_,_=replay(chunks,origin,'fifo4',0,26,60);first={}
  for row in rows:
   for eid in row['input']['consumed_ids']:first.setdefault(eid,row['released_ns'])
  events=[e for e in d['events'] if 9e9<=e['arrived_ns']-origin<24e9 and e['kind'] in ['mouse_delta','keyboard_change']]
  assert len(events)==(723 if d['episode']==466 else 724)
  delays=[(first[e['id']]-e['arrived_ns'])/1e6 for e in events]
  late=[dict(index=r['index'],relative_publication_seconds=(r['publication']['published_ns']-origin)/1e9) for j,r in enumerate(d['rows']) if r['publication']['published_ns']>origin+round(4*(j+1)*1e9/60)]
  results.append(dict(episode=d['episode'],policy=d['policy'],steady_arrival_event_count=len(events),steady_arrival_mean_ms=statistics.mean(delays),late_publications=late,run_sha256=sha(p)))
 pairs=[]
 for ep in (466,467):
  values={r['policy']:r for r in results if r['episode']==ep}
  pairs.append(dict(episode=ep,ROB_minus_ordinary_mean_ms=values['rob']['steady_arrival_mean_ms']-values['ordinary']['steady_arrival_mean_ms']))
 result=dict(status='completed_freshness49_fixed_window_supplement',source_summary_sha256=sha(summary),script_sha256=sha(Path(__file__)),runs=results,pairs=pairs,scope='Frozen9to24s arrival-window stratification in addition to main all-event endpoint; not a new selection, GPUrun, or changed promotion rule.')
 with (O/'steady_window_supplement.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':main()
