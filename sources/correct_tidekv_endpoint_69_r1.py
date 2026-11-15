"""Correct browser-wire parsing in69 without changing its frozen report.

The browser sends sequence/drive or sequence/forward, without type. Upstream
server validation adds type=controls only after receiving the WebSocket body.
"""
import datetime, json
from pathlib import Path
from audit_tidekv_endpoint_69 import sha
R=Path('/home/ws/work/kv_video_exp');D=R/'research'

def main():
    p=json.loads((D/'TideKV_Endpoint_69_r1_protocol.json').read_text())
    for name,h in p['source_sha256'].items():assert sha(R/name)==h,name
    old=json.loads((R/'reports/TideKV_Endpoint_Coverage_69/summary.json').read_text())
    runs=[]
    for r in old['runs']:
        f=R/'runs'/r['run_id']/'raw.json';assert sha(f)==r['raw_sha256']
        raw=json.loads(f.read_text());events=raw['events']
        sends=[e for e in events if e['kind']=='input_send' and isinstance(e.get('message'),dict)
            and isinstance(e['message'].get('sequence'),int)
            and ('drive' in e['message'] or 'forward' in e['message'])]
        injections=[e for e in events if e['kind']=='input_inject'];assert len(injections)==6
        callbacks=[e for e in events if e['kind']=='frame_present']
        metadata={}
        for e in events:
            if e['kind']=='server_message' and e['message'].get('type')=='webrtc_frames':
                for m in e['message']['frames']:metadata[m['rtp_timestamp']]=m
        expected=[(1,0),(1,1),(1,0),(1,-1),(1,0),(0,0)];proxies=[]
        for index,(event,want) in enumerate(zip(injections,expected)):
            send=next(x for x in sends if x['browser_ms']>=event['browser_ms'])
            m=send['message'];drive=m['drive'][:2] if 'drive' in m else [m['forward'],m['right']]
            assert tuple(drive)==want
            sequence=m['sequence']
            first=next((x for x in callbacks if x['browser_ms']>=send['browser_ms'] and
                metadata.get(x['meta'].get('rtpTimestamp'),{}).get('game',{}).get('input_sequence',-1)>=sequence),None)
            game=None if first is None else metadata[first['meta']['rtpTimestamp']]['game']
            proxies.append(dict(event_id=index,code=event['code'],edge=event['type'],sequence=sequence,
                actual_controls=drive,injection_to_send_ms=send['browser_ms']-event['browser_ms'],
                send_to_conditioned_callback_ms=None if first is None else first['browser_ms']-send['browser_ms'],
                first_condition_frame=None if game is None else game['frame'],semantic_image_status='unresolved'))
        runs.append(dict(run_id=r['run_id'],raw_sha256=r['raw_sha256'],actual_control_messages=len(sends),
            corrected_conditioned_callback_proxies=proxies))
    result=dict(schema='tidekv_endpoint69_correction/v1',status='completed',checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(D/'TideKV_Endpoint_69_r1_protocol.json'),runs=runs,
        correction='Only derived input association in69 was erroneous; original messages omit type, which upstream adds later. Corrected sequence and game.frame lookup; preserve original69.',
        unaffected=['Actual native/browser runtime','Clock intersection results','No newest-method measurements in old runs','No correct-image response labels'],
        new_GPU_runs=0,new_Q_labels=0)
    o=R/'reports/TideKV_Endpoint_Coverage_69_r1';o.mkdir(exist_ok=False)
    (o/'summary.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
