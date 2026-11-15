"""Exact known-input pipeline with bounded GPU/output ownership.

Shared model history advances in causal enqueue order. This exact-only stage
cannot cancel/replace a chunk after admission: approximate branching requires
isolated state and is deliberately NOT provided here. Decode may overlap clean
KV and subsequent DiT work. Input arrival is the caller's responsibility.
"""
from collections import deque
import time
import torch
from rob_pool_publish_v3 import ROBPool


class PublishPipeline:
    def __init__(self, stream, capacity, mode='overlap'):
        assert stream.index >= 32 and stream.vae_backend == 'taehv'
        assert len(stream.steps) == 1 and not stream.profile
        assert mode in ('serial', 'overlap')
        torch.cuda.synchronize()
        self.s = stream
        self.main = torch.cuda.current_stream()
        self.decode = torch.cuda.Stream() if mode == 'overlap' else self.main
        self.decode.wait_stream(self.main)
        self.pool = ROBPool([dict(host=torch.empty((4,480,864,3), dtype=torch.uint8,
                                                  pin_memory=True)) for _ in range(capacity)],
                            next_position=stream.index, history=str(stream.index - 1))
        self.queue = deque()
        self.records = []
        self.pending_records = []
        self.max_occupancy = 0

    @torch.no_grad()
    def enqueue(self, pixels, frame_start, noise):
        s = self.s
        assert torch.cuda.current_stream() == self.main
        if s.failed or s.closed or s.index >= s.max_latents:
            raise ValueError('closed/failed/budget exhausted')
        if frame_start != s.frame or tuple(pixels.shape) != (4,3,480,864):
            raise ValueError('nonconsecutive input')
        if not s._valid_pixels(pixels) or tuple(noise.shape) != s.shape or not torch.isfinite(noise).all():
            raise ValueError('invalid input/noise')
        i = s.index
        ticket, payload = self.pool.admit(i, parent=str(i-1))
        admitted = time.perf_counter()
        begin = torch.cuda.Event(enable_timing=True); begin.record(self.main)
        param = next(s.vae.parameters())
        x = s._upload_pixels(pixels, param)
        control = s._encode(x, param)
        latent = s._upload_noise(noise)
        step = torch.full((), float(s.steps[0]), device=s.device)
        flow = s._forward(latent, step, control, i+s.sink_offset)
        pred = (latent.double()-s._sigma(step)*flow.double()).to(s.dtype)
        ready = torch.cuda.Event(enable_timing=True); ready.record(self.main)
        with torch.cuda.stream(self.decode):
            self.decode.wait_event(ready)
            pred.record_stream(self.decode)
            decode_begin = torch.cuda.Event(enable_timing=True); decode_begin.record()
            decoded = s.vae.decode_stream(pred.permute(0,2,1,3,4)).sample[0].permute(1,0,2,3)
            packed = ((decoded.float().clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(0,2,3,1).contiguous()
            payload['host'].copy_(packed, non_blocking=True)
            copied = torch.cuda.Event(enable_timing=True); copied.record()
        clean_begin = torch.cuda.Event(enable_timing=True); clean_begin.record(self.main)
        s._forward(pred, torch.zeros((),device=s.device), None, i+s.sink_offset, kv_only=True)
        clean = torch.cuda.Event(enable_timing=True); clean.record(self.main)
        payload.update(latent=pred, chunk=i)
        self.pool.seal(ticket, [copied, clean], publication_events=[copied])
        lease, _, _ = self.pool.lease(ticket)
        self.queue.append(dict(ticket=ticket,lease=lease,chunk=i,admitted=admitted,
                               begin=begin,ready=ready,decode_begin=decode_begin,
                               copied=copied,clean_begin=clean_begin,clean=clean))
        s.index += 1; s.frame += 4
        self.max_occupancy = max(self.max_occupancy, len(self.queue))

    def take(self):
        task = self.queue.popleft()
        task['copied'].synchronize()
        t = task['ticket']
        assert self.pool.commit(t, accept=lambda _: True, new_history=str(task['chunk']))
        payload = self.pool.entry(t).payload
        # Caller owns independent CPU RGB; GPU latent is ref-counted independently.
        result = (task['chunk'], payload['latent'], payload['host'].clone())
        self.pending_records.append((task,time.perf_counter()))
        self.pool.release(t,task['lease'],task['copied'])
        self.pool.reap()
        return result

    def can_admit(self):
        self.pool.reap()
        return any(e.state=='free' for e in self.pool.entries)

    def close(self):
        assert not self.queue, 'drain before close'
        torch.cuda.synchronize()
        for task,published in self.pending_records:
            self.records.append(dict(chunk=task['chunk'],admitted=task['admitted'],published=published,
                timings_ms={name:task['begin'].elapsed_time(task[name])
                    for name in ('ready','decode_begin','copied','clean_begin','clean')}))
        self.pending_records.clear()
        self.pool.reap()
        assert all(e.state == 'free' for e in self.pool.entries)
