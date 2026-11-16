"""Bounded ordinary playback policies over already measured production traces."""
import argparse
import bisect
import collections
import datetime
import json
from pathlib import Path
import statistics
from analyze_lingbot_continuous_control_01 import sha, quantile, conditioning_lag

PROTOCOL=Path(__file__).with_name('Lingbot_Continuous_Playout_01_protocol.json')


def replay(chunks,origin,policy,phase,end_seconds=8.0,fps=30):
    queue=collections.deque();outputs=[];drops=[]
    source=[c for c in chunks if c['released_ns']>=origin]
    previous=[c for c in chunks if c['released_ns']<origin][-1]
    held=dict(key=(previous['index'],previous['frames']-1),input=previous['input'],
              producer_release_ns=previous['released_ns'])
    cursor=0;peak=0;last_key=held['key']
    for tick in range(int(end_seconds*fps)+1):
        now=origin+round((tick/fps+phase)*1e9)
        if now>origin+round(end_seconds*1e9):break
        while cursor<len(source) and source[cursor]['released_ns']<=now:
            c=source[cursor];cursor+=1
            if policy=='latest_chunk':
                while queue:drops.append(dict(key=queue.popleft()['key'],at_ns=c['released_ns']))
            for frame in range(c['frames']):
                queue.append(dict(key=(c['index'],frame),input=c['input'],producer_release_ns=c['released_ns']))
            capacity=int(policy[4:]) if policy.startswith('fifo') else 4
            while len(queue)>capacity:drops.append(dict(key=queue.popleft()['key'],at_ns=c['released_ns']))
            peak=max(peak,len(queue))
        repeated=not queue
        if queue:held=queue.popleft()
        assert held['producer_release_ns']<=now
        assert held['key']>=last_key and (held['key']==last_key)==repeated
        last_key=held['key']
        outputs.append(dict(released_ns=now,input=held['input'],key=held['key'],repeated=repeated,
                            producer_release_ns=held['producer_release_ns']))
    return outputs,drops,peak


def analyze(root,output,protocol_path=PROTOCOL):
    protocol=json.loads(protocol_path.read_text());rows=[];sources=[]
    for scene in ['00','01']:
        path=root/f'scene{scene}'/'status.json';data=json.loads(path.read_text())
        assert data['status']=='completed_continuous_control_qualification'
        sources.append(dict(path=str(path),sha256=sha(path)))
        for run in data['runs']:
            if not run['timing_eligible']:continue
            assert run['newly_compiled_graphs']==0
            origin=run['input_clock_origin_ns'];start=origin+10**9;end=origin+8*10**9
            for policy in protocol['policies']:
                for phase in protocol['clock_phase_seconds']:
                    outputs,drops,peak=replay(run['chunks'],origin,policy,phase)
                    measured=[r for r in outputs if start<=r['released_ns']<end]
                    assert len(measured)==210
                    new=[r for r in measured if not r['repeated']]
                    waits=[(r['released_ns']-r['producer_release_ns'])/1e6 for r in new]
                    rows.append(dict(scene=scene,round=run['round'],arm=run['arm'],playout=policy,phase_seconds=phase,
                        slots=len(measured),repeated_slots=len(measured)-len(new),
                        repeat_fraction=(len(measured)-len(new))/len(measured),distinct_presented_fps=len(new)/7,
                        dropped_frames_in_window=sum(start<=r['at_ns']<end for r in drops),
                        mean_queue_wait_ms=statistics.mean(waits),p95_queue_wait_ms=quantile(waits,.95),
                        peak_queued_frames=peak,
                        **conditioning_lag(run['input_events'],outputs,start,end)))
    assert len(rows)==12*len(protocol['policies'])*len(protocol['clock_phase_seconds'])
    metrics=['repeat_fraction','distinct_presented_fps','dropped_frames_in_window','mean_queue_wait_ms','p95_queue_wait_ms',
             'mean_state_staleness_ms','p95_state_staleness_ms','mean_condition_angle_error_deg']
    groups=[]
    for arm in ['p4_fixed','p4_defer','p8_fixed']:
        for policy in protocol['policies']:
            selected=[r for r in rows if r['arm']==arm and r['playout']==policy];assert len(selected)==8
            groups.append(dict(arm=arm,playout=policy,runs=8,
                means={k:statistics.mean(r[k] for r in selected) for k in metrics},
                ranges={k:[min(r[k] for r in selected),max(r[k] for r in selected)] for k in metrics}))
    result=dict(status='completed_ordinary_playout_trace_replay',goal_complete=False,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(protocol_path),
        analyzer_sha256=sha(Path(__file__)),sources=sources,protocol=protocol,runs=rows,groups=groups)
    output.mkdir(parents=True,exist_ok=False)
    (output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],groups=groups)))


def check():
    s=10**9
    def c(index,ms,frames=4):return dict(index=index,released_ns=ms*10**6,frames=frames,input={'input_id':index})
    chunks=[c(0,-10),c(1,0),c(2,50),c(3,200)]
    for policy in ['fifo4','fifo5','fifo6','fifo7','fifo8','latest_chunk']:
        out,drops,peak=replay(chunks,0,policy,0,.3)
        capacity=int(policy[4:]) if policy.startswith('fifo') else 4
        assert len(out)==10 and peak<=capacity
        assert len({r['key'] for r in out})+len(drops)<=12
        assert out[0]['key']==(1,0)
        assert out[2]['key']==((1,2) if capacity>=6 else ((1,3) if capacity==5 else (2,0)))
    out,_,_=replay([c(0,-10),c(1,100)],0,'fifo4',0,.3)
    assert all(r['repeated'] for r in out[:3]) and not out[3]['repeated']
    assert out[3]['key']==(1,0)
    print('Playback checks passed: causal arrivals, simultaneous readiness, overflow, latest-chunk replacement and empty repeats')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--protocol',type=Path,default=PROTOCOL)
    p.add_argument('--cpu-check',action='store_true');a=p.parse_args()
    if a.cpu_check:check()
    else:assert a.root and a.output;analyze(a.root,a.output,a.protocol)
