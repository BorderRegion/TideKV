"""Release consumed history before allocating correction outputs.

Pinned segment math, publication order and persistent scratch restoration remain
unchanged. Stream-ordered allocator reuse follows the original single stream.
"""
import waypoint_versioned_pool_03 as versioned
from waypoint_progressive_pool_20 import ProgressiveVersionedPool
from waypoint_versioned_pool_03 import owned_copy,slot_view,tensor_bytes
from tensordict import TensorDict


class LastReaderProgressivePool(ProgressiveVersionedPool):
    def __init__(self,engine,max_span=4):
        super().__init__(engine,max_span)
        self.elided_tail_scratch_bytes=0
        self.elided_mask_scratch_bytes=0
        self.dead_tail_advances=0
        self.last_reader_released_bytes=0

    def reset(self):
        super().reset()
        self.elided_tail_scratch_bytes=0
        self.elided_mask_scratch_bytes=0
        self.dead_tail_advances=0
        self.last_reader_released_bytes=0

    def advance_after_publication(self,lease,frame):
        # maintain48 invokes this immediately after consuming generation's tails.
        # Reject a caller trying to use this API before the agreed publication.
        t=self.require(lease)
        if frame!=self.latest or frame!=t.frame+t.next_part or not t.frame<=frame<=t.deadline or t.next_part>=4:
            raise RuntimeError('Dead-tail advance requires this group publication boundary')
        if t.x is None:
            x,cond,ctrl,rope=versioned.prepare(self.model,t.clean,t.inputs)
            t.x,t.cond,ctrl,t.rope=owned_copy((x,cond,ctrl,rope))
            count=self.model.config.tokens_per_frame
            t.pos=TensorDict({'f_pos':t.inputs['frame_idx'][0,0].expand(1,count),
                't_pos':t.inputs['frame_timestamp'][0,0].expand(1,count),
                'y_pos':self.model._y_pos_1f[None],'x_pos':self.model._x_pos_1f[None]},batch_size=[1,count])
            t.ctx={'ctrl_emb':ctrl,'prompt_emb':t.inputs.get('prompt_emb'),'prompt_pad_mask':t.inputs.get('prompt_pad_mask')}
            t.clean=None
        start=t.next_part*6;scratch={};was_frozen=self.cache._is_frozen
        try:
            for j in range(start,start+6):
                l=self.cache.layers[j];old=t.old.get(j,{})
                current={s:slot_view(l,s).clone() for s in old}
                scratch[j]=dict(slots=current,written=l.written.clone())
                self.elided_tail_scratch_bytes+=tensor_bytes(l.kv[:,:,:,l.L:])
                self.elided_mask_scratch_bytes+=tensor_bytes(l._mask_written)
                for s,saved in old.items():slot_view(l,s).copy_(saved)
                l.written.copy_(t.written[j])
            self.account(scratch)
            x,v=versioned.segment(self.model,self.cache,start,t.x,t.v,t.pos,t.cond,t.ctx,t.rope)
            t.x,t.v=x.clone(),v.clone()
            # All reads of this group have been enqueued on the checked stream.
            # Drop Python loop aliases too; subsequent restoration uses scratch.
            old=None
            saved=None
            self.last_reader_released_bytes+=sum(tensor_bytes(t.old.get(j,{})) for j in range(start,start+6))
            for j in range(start,start+6):
                t.old.pop(j,None)
                t.written[j]=None
            for j in range(start,start+6):
                l=self.cache.layers[j];t.corrections[j]=l.kv[:,:,:,l.L:].clone()
        finally:
            for j,saved in scratch.items():
                l=self.cache.layers[j]
                for s,value in saved['slots'].items():slot_view(l,s).copy_(value)
                l.written.copy_(saved['written'])
            self.cache.set_frozen(was_frozen)
        for j in range(start,start+6):
            t.old.pop(j,None);t.written[j]=None
        t.next_part+=1;self.dead_tail_advances+=1
        if t.next_part==4:t.x=t.v=t.cond=t.ctx=t.pos=t.rope=None
        self.account()


def maintain48(engine,pool,clean,ctx,frame):
    if frame%8>=4:
        if pool.task is not None:raise RuntimeError('P8 task must drain before inactive phase')
        pool.publish_provisional(frame)
        return dict(clean_units=0,started=False,completed=False)
    started=frame%8==0
    if started:pool.begin(clean,ctx,frame)
    pool.publish_provisional(frame)
    completed=False;parts=0
    if pool.task is not None:
        lease=pool.task.lease;parent=pool.task.frame;part=pool.task.next_part
        pool.advance_after_publication(lease,frame)
        pool.retire_group(lease,frame,part)
        parts=1;completed=frame==parent+3
    return dict(clean_units=parts,started=started,completed=completed)
