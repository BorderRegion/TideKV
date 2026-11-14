"""Independent input process; the consumer stores only received events.

Child-only future trace; one-host perf_counter clock. Emission timestamp is
taken immediately before the pipe write, with send begin/end and receipt times
retained so IPC/dispatch delay is charged and inspectable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from waypoint_timed_inputs_08 import ArrivalBuffer


def emit(episode):
    # Never called by the consumer process.
    from waypoint_timed_inputs_08 import planned_events
    schedule=planned_events(episode)
    def send(record):
        payload=(json.dumps(record,separators=(',',':'))+'\n').encode()
        sys.stdout.buffer.write(payload);sys.stdout.buffer.flush()
    send(dict(type='ready',pid=os.getpid(),count=len(schedule),
              schedule_sha256=hashlib.sha256(json.dumps(schedule,sort_keys=True).encode()).hexdigest()))
    assert json.loads(sys.stdin.readline())=={'command':'start'}
    origin=time.perf_counter_ns()
    send(dict(type='start',origin_ns=origin))
    spans=[]
    for spec in schedule:
        target=origin+spec['offset_ns']
        delay=(target-time.perf_counter_ns())/1e9
        if delay>0:time.sleep(delay)
        before=time.perf_counter_ns()
        send(dict(type='event',event=spec,scheduled_ns=target,emitted_ns=before))
        spans.append(dict(id=spec['id'],send_begin_ns=before,send_end_ns=time.perf_counter_ns()))
    send(dict(type='complete',emission_intervals=spans))


class ProcessControls(ArrivalBuffer):
    def __init__(self,episode):
        super().__init__()
        if episode not in [466,467]:raise ValueError('Episode outside frozen patterns')
        self.ready=threading.Event();self.first=threading.Event();self.done=threading.Event()
        self.error=None;self.aborting=False;self.origin_ns=None;self.source_metadata=None
        self.emission_intervals=None;self.complete_message=False
        self._finished_result=None
        self.process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--emit',str(episode)],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                      env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        self.reader=threading.Thread(target=self._read,daemon=True)
        self.reader.start()
        try:
            if not self.ready.wait(5):raise RuntimeError('Input process readiness timed out')
            if self.error:raise RuntimeError(self.error)
            assert self.source_metadata['pid']==self.process.pid
            self.process.stdin.write(b'{"command":"start"}\n');self.process.stdin.flush()
            if not self.first.wait(5):raise RuntimeError('Input process first arrival timed out')
            if self.error:raise RuntimeError(self.error)
        except BaseException:
            self.finish(abort=True);raise

    def _read(self):
        try:
            for line in self.process.stdout:
                received=time.perf_counter_ns();packet=json.loads(line)
                kind=packet['type']
                if kind=='ready':
                    assert self.source_metadata is None
                    self.source_metadata=packet;self.ready.set()
                elif kind=='start':
                    assert self.origin_ns is None
                    self.origin_ns=packet['origin_ns']
                elif kind=='event':
                    assert self.origin_ns is not None
                    assert packet['scheduled_ns']==self.origin_ns+packet['event']['offset_ns']
                    assert packet['scheduled_ns']<=packet['emitted_ns']<=received
                    spec=dict(packet['event'],received_ns=received,source_pid=self.process.pid)
                    self.push(spec,packet['scheduled_ns'],packet['emitted_ns'])
                    self.first.set()
                elif kind=='complete':
                    assert not self.complete_message
                    self.emission_intervals=packet['emission_intervals'];self.complete_message=True
                else:raise ValueError('Unknown input packet')
            if not self.aborting:
                assert self.complete_message, 'Input source ended without complete journal'
        except BaseException as exc:
            self.error=repr(exc)
        finally:
            self.ready.set();self.first.set();self.done.set()

    def finish(self,abort=False):
        if self._finished_result is not None:return self._finished_result.copy()
        if abort:
            self.aborting=True
            if self.process.poll() is None:self.process.terminate()
        code=self.process.wait(timeout=5)
        self.reader.join(timeout=5)
        assert not self.reader.is_alive()
        stderr=self.process.stderr.read().decode(errors='replace')
        for stream in [self.process.stdin,self.process.stdout,self.process.stderr]:stream.close()
        with self.lock:self._finished_result=self.events.copy()
        if not abort:
            assert code==0,(code,stderr)
            if self.error:raise RuntimeError(self.error)
            assert self.complete_message and len(self.events)==self.source_metadata['count']
            assert len(self.emission_intervals)==len(self.events)
            for event,span in zip(self.events,self.emission_intervals,strict=True):
                assert event['id']==span['id'] and event['arrived_ns']==span['send_begin_ns']<=span['send_end_ns']
        return self._finished_result.copy()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--emit',type=int,required=True)
    emit(parser.parse_args().emit)
