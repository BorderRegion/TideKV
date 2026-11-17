"""Serial whole-candidate checkpoint after warmup; no concurrent suffix ROB.

Self-attention uses one-row journals. The conservative first implementation
clones the unique backing storages of other cache tensors, including static
context, and charges that storage. It preserves views and addresses on restore. A later immutable
sharing optimization must be separately validated rather than assumed here.
"""
import dataclasses
import hashlib
import torch
from lingbot_kv_journal_01 import KVRowJournal


def cache_digest(root):
    """Diagnostic only: hash all cache tensors/metadata with canonical aliases.

    This copies GPU buffers to CPU and must stay outside performance claims.
    Pointer addresses are excluded; snapshot validation separately preserves
    the addresses of the original mutable buffers during rollback.
    """
    digest=hashlib.sha256();seen={}
    def put(value):digest.update(repr(value).encode());digest.update(b'\0')
    def visit(value,path):
        put(path)
        if value is None or isinstance(value,(str,int,float,bool,torch.dtype,torch.device)):
            put((type(value).__name__,str(value)));return
        if id(value) in seen:put(('alias',seen[id(value)]));return
        seen[id(value)]=path;put((type(value).__module__,type(value).__qualname__))
        if isinstance(value,torch.Tensor):
            put((tuple(value.shape),tuple(value.stride()),str(value.dtype),str(value.device)))
            digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value,dict):
            for key in sorted(value,key=repr):visit(value[key],f'{path}[{key!r}]')
        elif isinstance(value,(list,tuple)):
            for i,item in enumerate(value):visit(item,f'{path}[{i}]')
        elif hasattr(value,'__dict__') and not isinstance(value,torch.nn.Module):
            for key,item in sorted(vars(value).items()):visit(item,f'{path}.{key}')
        else:raise TypeError(type(value))
    visit(root,'cache');return digest.hexdigest()


class MutableTreeSnapshot:
    def __init__(self,root,*,excluded=()):
        self.seen={id(x) for x in excluded}
        self.containers=[];self.tensors=[];self.storages={};self.bytes=0;self.live=True
        self.capture(root)

    @staticmethod
    def tensor_identity(value):
        storage=value.untyped_storage()
        return (tuple(value.shape),tuple(value.stride()),value.dtype,value.device,
                value.data_ptr(),value.storage_offset(),storage._cdata,storage.nbytes())

    def capture(self,value):
        if value is None or isinstance(value,(str,int,float,bool,torch.dtype,torch.device)):
            return
        if id(value) in self.seen:return
        self.seen.add(id(value))
        if isinstance(value,torch.Tensor):
            assert value.layout==torch.strided,'Only strided cache tensors are supported'
            storage=value.untyped_storage()
            key=(value.device,storage._cdata)
            if key not in self.storages:
                # Expanded and other overlapping views cannot receive copy_.
                # Save/restore each backing allocation once through a contiguous
                # byte view; original tensor objects, aliases, offsets and strides
                # remain intact, including bytes outside a particular slice.
                raw=torch.empty(0,dtype=torch.uint8,device=value.device).set_(
                    storage,0,(storage.nbytes(),),(1,))
                saved=raw.clone()
                self.storages[key]=(raw,saved)
                self.bytes+=saved.numel()
            self.tensors.append((value,self.tensor_identity(value)))
        elif isinstance(value,dict):
            contents=dict(value);self.containers.append(('dict',value,contents))
            for item in contents.values():self.capture(item)
        elif isinstance(value,list):
            contents=list(value);self.containers.append(('list',value,contents))
            for item in contents:self.capture(item)
        elif isinstance(value,tuple):
            for item in value:self.capture(item)
        elif dataclasses.is_dataclass(value) or (
            type(value).__module__.startswith(('flashdreams.','lingbot.','prepared_lingbot_image_01'))
            and hasattr(value,'__dict__') and not isinstance(value,torch.nn.Module)):
            contents=dict(vars(value));self.containers.append(('object',value,contents))
            for item in contents.values():self.capture(item)
        else:
            raise TypeError(f'Unsupported mutable cache object: {type(value)}')

    def validate(self):
        assert self.live,'Snapshot already resolved'
        for value,original in self.tensors:
            assert self.tensor_identity(value)==original,'Original cache buffer was resized or moved'

    @torch.no_grad()
    def restore(self):
        self.validate()
        for raw,saved in self.storages.values():raw.copy_(saved)
        for kind,value,contents in self.containers:
            if kind=='list':value[:]=contents
            elif kind=='dict':value.clear();value.update(contents)
            else:vars(value).clear();vars(value).update(contents)

    def release(self):
        assert self.live
        self.containers.clear();self.tensors.clear();self.storages.clear();self.seen.clear();self.live=False


class FinalizableRowJournal(KVRowJournal):
    def abort_finalized(self):
        """Undo the current finalized candidate before any subsequent update."""
        self.validate(finished=True)
        # Re-enter the same native pending bookkeeping only after validating
        # its generation; the existing inverse-roll logic then applies.
        self.cache._prev_chunk_idx=self.old_prev
        self.cache._curr_chunk_idx=self.index
        self.abort()

    def cancel_unused(self):
        entry=self.registry.entry(self.cache)
        assert self.status=='pending' and self.registry.enabled
        assert entry['token'] is self.token and entry['serial']==self.expected_serial-1
        assert self.cache._curr_chunk_idx is None and self.cache._prev_chunk_idx==self.old_prev
        self.resolve('cancelled_unused')


class CandidateCheckpoint:
    @torch.no_grad()
    def __init__(self,pipeline,cache,registry,index):
        assert registry.enabled
        self.pipeline=pipeline;self.cache=cache;self.registry=registry;self.index=index
        self.transformer_cache=cache.transformer_cache
        self.kvs=[b.self_attn for b in self.transformer_cache.network_cache.block_caches]
        assert self.kvs and cache.autoregressive_index==index-1
        assert self.transformer_cache.autoregressive_index==index-1
        assert self.transformer_cache.network_cache_uncond is None
        assert cache.event_profiler is None,'Profiler state requires its own restore contract'
        assert all(c._curr_chunk_idx is None and c._prev_chunk_idx==index-1 and c.size==c._k.shape[c.seq_dim] for c in self.kvs),'Fully initialized committed history required'
        self.device=self.kvs[0]._k.device
        self.stream=torch.cuda.current_stream(self.device).cuda_stream if self.device.type=='cuda' else None
        self.rng=pipeline.diffusion_model.rng
        assert self.rng is not None
        self.rng_state=self.rng.get_state().clone()
        self.tree=MutableTreeSnapshot(cache,excluded=self.kvs)
        self.journals=[FinalizableRowJournal(registry,c,index) for c in self.kvs]
        self.saved_bytes=self.tree.bytes+sum(j.saved_bytes for j in self.journals)+self.rng_state.numel()*self.rng_state.element_size()
        self.status='pending'

    def validate_owner(self):
        assert self.status=='pending','Checkpoint already resolved'
        assert self.cache.transformer_cache is self.transformer_cache
        assert [b.self_attn for b in self.transformer_cache.network_cache.block_caches]==self.kvs
        assert self.pipeline.diffusion_model.rng is self.rng,'RNG owner changed'
        if self.stream is not None:
            assert torch.cuda.current_stream(self.device).cuda_stream==self.stream,'Cross-stream rollback is unsupported'
        self.tree.validate()

    def release(self,status):
        self.tree.release();self.rng_state=None;self.status=status

    def commit(self):
        self.validate_owner()
        assert self.cache.autoregressive_index==self.transformer_cache.autoregressive_index==self.index
        for journal in self.journals:journal.validate(finished=True)
        for journal in self.journals:journal.finish_clean_commit()
        self.release('committed')

    @torch.no_grad()
    def abort(self):
        self.validate_owner()
        if self.cache.autoregressive_index==self.index-1:
            assert self.transformer_cache.autoregressive_index==self.index-1
            for journal in self.journals:
                entry=self.registry.entry(journal.cache)
                assert entry['token'] is journal.token and entry['serial']==journal.expected_serial-1
            for journal in self.journals:journal.cancel_unused()
        else:
            assert self.cache.autoregressive_index==self.transformer_cache.autoregressive_index==self.index
            finished=all(c._curr_chunk_idx is None and c._prev_chunk_idx==self.index for c in self.kvs)
            # Validate every layer before changing any storage or metadata.
            for journal in self.journals:journal.validate(finished=finished)
            for journal in self.journals:
                if finished:journal.abort_finalized()
                else:journal.abort()
        self.tree.restore()
        self.rng.set_state(self.rng_state)
        self.release('aborted')

    def discard_invalidated(self):
        """Release obsolete snapshots without restoring over a new reset."""
        assert self.status=='pending'
        for journal in self.journals:
            entry=self.registry.entry(journal.cache) if self.registry.enabled else None
            assert entry is None or entry['token'] is not journal.token or entry['serial']>journal.expected_serial
        for journal in self.journals:journal.discard_invalidated()
        self.release('discarded_invalidated')
