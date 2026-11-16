"""Frozen 24s input patterns; model consumers receive actual arrivals only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import threading
import time

PROTOCOL=Path(__file__).with_name('Waypoint_Next_08_protocol.json')


def planned_events(episode, protocol_path=PROTOCOL):
    p=json.loads(protocol_path.read_text());c=p['episode_contract']
    assert episode in c['new_rollout_seeds'] and c['arrival_hz']==120
    hz=c['arrival_hz'];duration=c['duration_seconds'];spec=c[f'trace_{episode}']
    period=round(spec['repeat_period_seconds']*hz)
    def ticks(key):
        return tuple(round(x*hz) for x in spec[key])
    w=ticks('W_down_interval_seconds')
    plus=ticks('mouse_plus120px_per_second_interval')
    minus=ticks('mouse_minus120px_per_second_interval')
    old_buttons=[];old_dx=0;events=[]
    for tick in range(duration*hz+1):
        phase=tick%period
        buttons=[87] if w[0]<=phase<w[1] else []
        dx=1 if plus[0]<=phase<plus[1] else -1 if minus[0]<=phase<minus[1] else 0
        if tick==duration*hz:
            assert not buttons and dx==0
            kind='eof'
        elif tick==0:kind='initial'
        elif buttons!=old_buttons:kind='keyboard_change'
        elif dx:kind='mouse_delta'
        elif old_dx:kind='mouse_stop'
        else:kind=None
        if kind is not None:
            macro=('key_down' if buttons else 'key_up') if kind=='keyboard_change' else (
                'turn_start' if kind=='mouse_delta' and old_dx==0 else 'turn_stop' if kind=='mouse_stop' else None)
            events.append(dict(id=len(events),tick=tick,offset_ns=round(tick/hz*10**9),
                               kind=kind,buttons=buttons,mouse_dx=dx,mouse_dy=0,macro=macro))
        old_buttons=buttons;old_dx=dx
    assert Counter(e['kind'] for e in events)==dict(initial=1,eof=1,keyboard_change=6,mouse_delta=1080,mouse_stop=6)
    assert sum(e['mouse_dx'] for e in events)==0 and sum(abs(e['mouse_dx']) for e in events)==1080
    return events


class ArrivalBuffer:
    def __init__(self):
        self.lock=threading.Lock();self.events=[];self.pending=[];self.buttons=[]

    def push(self,spec,scheduled_ns,actual_ns=None):
        with self.lock:
            actual=time.perf_counter_ns() if actual_ns is None else actual_ns
            assert actual>=scheduled_ns
            assert spec['id']==len(self.events)
            if self.events:assert actual>=self.events[-1]['arrived_ns']
            event=dict(spec,scheduled_ns=scheduled_ns,arrived_ns=actual)
            self.events.append(event);self.pending.append(event);self.buttons=spec['buttons'].copy()

    def admit(self,now_ns=None):
        with self.lock:
            now=time.perf_counter_ns() if now_ns is None else now_ns
            if self.pending and self.pending[-1]['arrived_ns']>now:
                raise ValueError('Cannot consume an event before its actual arrival')
            events=self.pending;self.pending=[]
            return dict(admitted_ns=now,buttons=self.buttons.copy(),
                        mouse_dx=sum(e['mouse_dx'] for e in events),mouse_dy=0,
                        consumed_ids=[e['id'] for e in events],
                        latest_id=self.events[-1]['id'] if self.events else -1)

    def has_pending(self):
        with self.lock:return bool(self.pending)


class TimedControls(ArrivalBuffer):
    def __init__(self,episode):
        super().__init__()
        self.schedule=planned_events(episode)
        self.schedule_sha256=hashlib.sha256(json.dumps(self.schedule,sort_keys=True).encode()).hexdigest()
        self.first=threading.Event();self.done=threading.Event();self.abort=threading.Event();self.error=None
        self.origin_ns=time.perf_counter_ns()
        self.thread=threading.Thread(target=self._run,daemon=True)
        self.thread.start()
        if not self.first.wait(2):raise RuntimeError('Input source failed to start')
        if self.error:raise RuntimeError(self.error)

    def _run(self):
        try:
            for spec in self.schedule:
                target=self.origin_ns+spec['offset_ns']
                delay=(target-time.perf_counter_ns())/1e9
                if delay>0 and self.abort.wait(delay):break
                if self.abort.is_set():break
                self.push(spec,target);self.first.set()
        except BaseException as exc:
            self.error=repr(exc);self.first.set()
        finally:self.done.set()

    def finish(self,abort=False):
        if abort:self.abort.set()
        self.thread.join(timeout=10)
        assert not self.thread.is_alive()
        if self.error:raise RuntimeError(self.error)
        with self.lock:result=self.events.copy()
        if not abort:assert len(result)==len(self.schedule)
        return result


def audit_admissions(events,rows):
    assert [j for r in rows for j in r['input']['consumed_ids']]==list(range(len(events)))
    prior=[];coalesced=[];opposed=[]
    for r in rows:
        inp=r['input'];selected=[events[j] for j in inp['consumed_ids']]
        assert all(e['arrived_ns']<=inp['admitted_ns'] for e in selected)
        assert inp['mouse_dx']==sum(e['mouse_dx'] for e in selected)
        if selected:prior=selected[-1]['buttons']
        assert inp['buttons']==prior
        if sum(e['kind']=='keyboard_change' for e in selected)>1:coalesced.append(r['index'])
        if any(e['mouse_dx']>0 for e in selected) and any(e['mouse_dx']<0 for e in selected):opposed.append(r['index'])
    assert not coalesced,('Multiple key edges collapsed into one context',coalesced)
    assert not opposed,('Opposite mouse updates cancelled in one context',opposed)
    assert sum(abs(r['input']['mouse_dx']) for r in rows)==sum(abs(e['mouse_dx']) for e in events)==1080
    assert sum(r['input']['mouse_dx'] for r in rows)==0
    return dict(events=len(events),eligible_updates=sum(e['kind'] in ('mouse_delta','keyboard_change') for e in events),
                macro_events=sum(e['macro'] is not None for e in events),mouse_stops=sum(e['kind']=='mouse_stop' for e in events),
                complete_ordered_event_consumption=True,actual_arrival_causality=True,
                coalesced_key_edges=coalesced,opposite_mouse_contexts=opposed,
                visible_response_verified=False)
