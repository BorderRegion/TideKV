"""CPU audit of callback endpoint qualification; descriptive, unpaired trials."""
import collections, json, statistics
from pathlib import Path
from audit_tidekv_endpoint_69 import span, sha

R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_browser_82'
def read(p):return json.loads(p.read_text())
def percentile(values,q):
    x=sorted(values);a=(len(x)-1)*q;i=int(a)
    return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(a-i)

def analyze(trial):
    root=Path(trial['reuse_root']) if 'reuse_root' in trial else B/trial['id'];raw=read(root/'browser/raw.json')
    audit=read(root/'adapter/audit.json');attempts=read(root/'adapter/attempts.json')
    session=read(root/'server'/('session-'+audit['session_id']+'.json'))
    assert not raw['page_errors'] and not audit['failed'] and not session.get('error')
    assert audit['arm']==trial['arm'] and audit['pushes']==audit['final_index']>64
    assert audit['rejected']==0 and audit['quality_gate'] is False
    payloads=read(root/'adapter/snapshot_payloads.json')
    assert audit['checkpoint_payload_bytes']==sum(x['bytes'] for x in payloads)
    assert audit['checkpoint_KV_payload_bytes']==sum(x['KV_bytes'] for x in payloads)
    if trial['arm'].endswith('_eager'):
        expected=30481920 if trial['arm']=='live_eager' else 254430720
        assert audit['peak_journal_bytes']==expected
        assert len(payloads)==len(attempts) and all(x['bytes']==expected for x in payloads)
        if trial['arm']=='live_eager':assert all(x['KV_bytes']==0 for x in payloads)
    else:assert not payloads and audit['peak_journal_bytes']==0
    assert [x['index'] for x in attempts]==list(range(32,audit['final_index']))
    assert all(not x['rejected'] and x['started_ns']<=x['callback_ns']<=x['external_callback_end_ns']<=x['returned_ns'] for x in attempts)
    injected=[e for e in raw['events'] if e['kind']=='input_inject'];assert len(injected)==6
    origin=injected[0]['planned_ms']-10000
    start,end=origin+15000,origin+90000
    calibration=span(raw['clock_calibration'])
    assert calibration['common_offset_intersection_valid'] and calibration['width_ms']<=1
    offset=(calibration['offset_lower_ns']+calibration['offset_upper_ns'])/2
    # The exclusion window is fixed before data collection, not chosen by FPS.
    assert all(x['host_ns']<=start*1e6+calibration['offset_lower_ns'] for x in audit['capture_changes']), 'Graph capture entered measured window'
    events=[e for e in raw['events'] if start<=e['browser_ms']<=end]
    callbacks=[e for e in events if e['kind']=='frame_present']
    assert len(callbacks)>100
    ids=[x['meta'].get('rtpTimestamp') for x in callbacks]
    assert None not in ids and len(ids)==len(set(ids))
    gaps=[b['browser_ms']-a['browser_ms'] for a,b in zip(callbacks,callbacks[1:])]
    metadata={}
    for e in raw['events']:
        if e['kind']=='server_message' and e['message'].get('type')=='webrtc_frames':
            for m in e['message']['frames']:metadata[m['rtp_timestamp']]=m
    sends=[e for e in raw['events'] if e['kind']=='input_send' and isinstance(e.get('message'),dict) and isinstance(e['message'].get('sequence'),int) and 'drive' in e['message']]
    proxies=[]
    all_callbacks=[e for e in raw['events'] if e['kind']=='frame_present']
    expected_drives=[[1,0,0,0],[1,1,0,0],[1,0,0,0],[1,-1,0,0],[1,0,0,0],[0,0,0,0]]
    for event,expected in zip(injected,expected_drives):
        send=next(x for x in sends if x['browser_ms']>=event['browser_ms'])
        assert send['message']['drive']==expected, 'Injected key did not change actual controls as specified'
        previous=[x for x in sends if x['browser_ms']<event['browser_ms']]
        assert previous and previous[-1]['message']['drive']!=expected
        seq=send['message']['sequence']
        first=next((x for x in all_callbacks if x['browser_ms']>=send['browser_ms'] and metadata.get(x['meta'].get('rtpTimestamp'),{}).get('game',{}).get('input_sequence',-1)>=seq),None)
        proxies.append(dict(code=event['code'],edge=event['type'],sequence=seq,
            send_to_conditioned_callback_ms=None if first is None else first['browser_ms']-send['browser_ms'],
            visual_response='unresolved'))
    quality=[e for e in events if e['kind']=='playback_quality'];assert len(quality)>=70
    q0,q1=quality[0],quality[-1];qd=(q1['browser_ms']-q0['browser_ms'])/1000
    qdelta={k:q1['quality'][k]-q0['quality'][k] for k in ['totalVideoFrames','droppedVideoFrames','corruptedVideoFrames']}
    assert all(v>=0 for v in qdelta.values())
    rtc=collections.defaultdict(list)
    for e in events:
        if e['kind']=='rtc_inbound_video_stats':
            for x in e['reports']:rtc[x['id']].append((e['browser_ms'],x))
    counters=[]
    for id,rows in rtc.items():
        if len(rows)<2:continue
        t0,x0=rows[0];t1,x1=rows[-1];duration=(t1-t0)/1000
        fields=['framesReceived','framesDecoded','framesDropped','freezeCount','totalFreezesDuration','packetsLost']
        delta={k:x1[k]-x0[k] for k in fields if isinstance(x1.get(k),(float,int)) and isinstance(x0.get(k),(float,int))}
        assert all(v>=0 for v in delta.values())
        counters.append(dict(id=id,interval_s=duration,delta=delta,
            received_fps=delta.get('framesReceived',0)/duration,decoded_fps=delta.get('framesDecoded',0)/duration))
    host=[x for x in attempts if start*1e6+offset<=x['callback_ns']<=end*1e6+offset]
    host_gaps=[(b['callback_ns']-a['callback_ns'])/1e6 for a,b in zip(host,host[1:])]
    matched=[(x,metadata[x['meta']['rtpTimestamp']]['game']) for x in callbacks if x['meta']['rtpTimestamp'] in metadata]
    assert len(matched)>100
    (c0,g0),(c1,g1)=matched[0],matched[-1]
    native_progress_ratio=(g1['simulation_time']-g0['simulation_time'])/((c1['browser_ms']-c0['browser_ms'])/1000)
    return dict(trial,clock=calibration,callback_count=len(callbacks),callback_rate=len(callbacks)/75,
        unmatched_callback_metadata=sum(x not in metadata for x in ids),native_simulation_progress_per_wall_second=native_progress_ratio,
        callback_gap_p50_ms=statistics.median(gaps),callback_gap_p95_ms=percentile(gaps,.95),callback_gap_max_ms=max(gaps),
        callback_gaps_over100ms=sum(x>100 for x in gaps),
        host_chunk_rate_fps=4*(len(host)-1)*1e9/(host[-1]['callback_ns']-host[0]['callback_ns']),
        host_gap_p95_ms=percentile(host_gaps,.95),host_gap_max_ms=max(host_gaps),
        publication_while_clean_pending=sum(x['clean_ready_at_publication'] is False for x in host),
        post_rgb_callback_overhead_median_ms=statistics.median((x['external_callback_end_ns']-x['callback_ns'])/1e6 for x in host),
        slot_wait_count=sum(x['slot_wait_ns']>0 for x in host),quality_counter_delta=qdelta,
        quality_total_minus_dropped_rate=(qdelta['totalVideoFrames']-qdelta['droppedVideoFrames'])/qd,
        rtc_counters=counters,conditioned_proxies=proxies,audit=audit,
        raw_sha256=sha(root/'browser/raw.json'),attempts_sha256=sha(root/'adapter/attempts.json'),session_sha256=sha(root/'server'/('session-'+audit['session_id']+'.json')))

def main():
    p=read(B/'protocol.json');status=read(B/'status.json')
    assert len(status['completed'])==len(p['trials'])
    runs=[analyze(t) for t in p['trials']]
    contrasts=[]
    for visit in sorted({x['visit'] for x in runs}):
        group={x['arm']:x for x in runs if x['visit']==visit};base=group['ordinary']
        for arm in ('wavefront','borrowed_eager','live_eager'):
            v=group[arm]
            contrasts.append(dict(visit=visit,arm=arm,
                host_fps_change_percent=100*(v['host_chunk_rate_fps']/base['host_chunk_rate_fps']-1),
                rtc_received_fps_change_percent=100*(v['rtc_counters'][0]['received_fps']/base['rtc_counters'][0]['received_fps']-1),
                callback_rate_change_percent=100*(v['callback_rate']/base['callback_rate']-1),
                callback_p95_gap_change_percent=100*(v['callback_gap_p95_ms']/base['callback_gap_p95_ms']-1)))
    protected=[]
    for visit in sorted({x['visit'] for x in runs}):
        g={x['arm']:x for x in runs if x['visit']==visit};v=g['live_eager']
        for base_arm in ('borrowed_eager','wavefront'):
            b=g[base_arm]
            protected.append(dict(visit=visit,baseline=base_arm,candidate='live_eager',host_fps_change_percent=100*(v['host_chunk_rate_fps']/b['host_chunk_rate_fps']-1),callback_p95_gap_change_percent=100*(v['callback_gap_p95_ms']/b['callback_gap_p95_ms']-1)))
    o=R/'reports/TideKV_Browser_82';o.mkdir(exist_ok=False)
    result=dict(status='audited_complete',protocol_sha256=sha(B/'protocol.json'),runs=runs,descriptive_contrasts=contrasts,protected_and_scheduling_contrasts=protected,
        scope='Native60 on-model-host headless browser callback qualification. Two visits, unpaired native trajectories; descriptive rates are not stable efficacy or physical scanout. All frames fully computed; no quality gate. Conditioned metadata is not correct visual action.')
    (o/'summary.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
