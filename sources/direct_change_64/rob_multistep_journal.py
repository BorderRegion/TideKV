"""Single-host-thread event-ordered rollback, explicit-initial-noise one/two-step replay.
KV snapshots use main; encoder/decoder snapshots use their owner streams.
Restoration orders old writers, restores state, then releases subsequent readers.
No host-wide GPU synchronization in checkpoint/restore.
"""
import torch
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS


class CompactKVJournal:
    """Save authoritative KV write set; rebuild derived Sage windows on rejection."""
    def __init__(self,gen,caches):
        self.records=[];self.metadata=[];self.windows=[]
        for cache in caches:
            capacity=cache['k'].shape[1];block=FRAME_TOKENS
            assert cache['local_end_index']==capacity
            target=block+(cache['ring_slot'] or 0)*block
            for name,starts in (('k',{0,target,capacity-block}),('v',{target,capacity-block})):
                for start in sorted(starts):
                    tensor=cache[name][:,start:start+block]
                    self.records.append((tensor,tensor.clone()))
            self.metadata.append((cache,{k:v for k,v in cache.items() if not isinstance(v,torch.Tensor)}))
            window=gen._windows[id(cache['k'])]
            assert window.vperm is not None
            self.windows.append(window)
        self.bytes=sum(v.numel()*v.element_size() for _,v in self.records)

    def restore(self):
        for target,saved in self.records:target.copy_(saved)
        for cache,metadata in self.metadata:cache.update(metadata)
        # prepare() rebuilds from authoritative KV before any subsequent attention.
        # Last range is refreshed by attention itself. Rebuild cost is not free.
        for window in self.windows:window.valid=False


class StreamJournal:
    def __init__(self, stream, gen, decode_stream):
        self.main=torch.cuda.current_stream()
        self.side=stream._side;self.decode=decode_stream
        assert stream.index>=32 and stream.vae_backend=='taehv'
        assert len(stream.steps) in (1,2), 'Only validated one/two-step schedules supported'
        assert all(c['is_init'] for c in stream.xc)
        base=stream.vae.base;decoder=base._streaming_decoder
        assert decoder is not None and not decoder.decoder_work_queue
        self.s=stream;self.base=base;self.decoder=decoder
        self.kv=CompactKVJournal(gen,stream.kv)
        with torch.cuda.stream(self.side):
            self.encoder=[(k,v,v.clone()) for k,v in base._streaming_encode_memory.items()]
        self.decoder_memory=list(decoder.decoder_memory)
        with torch.cuda.stream(self.decode):
            self.decoder_tensors=[(v,v.clone()) for v in self.decoder_memory if isinstance(v,torch.Tensor)]
        self.metadata=dict(index=stream.index,frame=stream.frame,
            encode_frames=base._streaming_encode_frames,encode_batch=base._streaming_encode_batch,
            decode_frames=decoder.n_frames_decoded,failed=stream.failed)
        self.rng=[(g,g.get_state().clone()) for g in (stream.initial_rng,stream.racing_rng,stream.renoise_rng)]
        self.context=stream.context
        self.bytes=self.kv.bytes+sum(v.numel()*v.element_size() for _,_,v in self.encoder)+sum(v.numel()*v.element_size() for _,v in self.decoder_tensors)

    @torch.no_grad()
    def restore(self):
        assert torch.cuda.current_stream()==self.main
        self.main.wait_stream(self.side)
        if self.decode!=self.main:self.main.wait_stream(self.decode)
        s=self.s;m=self.metadata
        assert s.context is self.context, 'dynamic prompt unsupported'
        self.kv.restore()
        self.base._streaming_encode_memory.clear()
        for k,target,saved in self.encoder:
            saved.record_stream(self.main);target.record_stream(self.main)
            target.copy_(saved);self.base._streaming_encode_memory[k]=target
        for target,saved in self.decoder_tensors:
            saved.record_stream(self.main);target.record_stream(self.main);target.copy_(saved)
        self.decoder.decoder_memory[:]=self.decoder_memory
        self.base._streaming_encode_frames=m['encode_frames'];self.base._streaming_encode_batch=m['encode_batch']
        self.decoder.n_frames_decoded=m['decode_frames']
        assert not self.decoder.decoder_work_queue
        s.index=m['index'];s.frame=m['frame'];s.failed=m['failed']
        for generator,state in self.rng:generator.set_state(state)
        self.side.wait_stream(self.main)
        if self.decode!=self.main:self.decode.wait_stream(self.main)


def reject_unpublished_suffix(pipe,journals):
    """Rollback youngest-first, preserve committed prefix, invalidate old tickets."""
    assert len(journals)==len(pipe.queue)>0
    rejected=list(pipe.queue)
    for journal in reversed(journals):journal.restore()
    for task in rejected:
        pipe.pool.cancel(task['ticket'])
        pipe.pool.release(task['ticket'],task['lease'],task['copied'])
    pipe.queue.clear();pipe.pool.advance_epoch();pipe.pool.reap()
    assert pipe.s.index==pipe.pool.next_position
    # Canceled slots remain retiring until their outstanding writer events finish.
    return rejected
