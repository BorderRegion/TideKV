"""vLLM-owned paged K/V with a reusable staging view for LingBot's dense Sage kernel."""
import contextlib
import os
import pickle
import subprocess
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl
import lingbot_cancellable_control_01 as cc
from lingbot_candidate_checkpoint_01 import MutableTreeSnapshot
from flashdreams.core.attention.kvcache import BlockKVCache
import probe_lingbot_grid97 as grid

S = 1560
H = 1536
PAGE = 16
LAYERS = 30
SINK = 6 * S
TOTAL = 18 * S

class ManagerClient:
    def __init__(self):
        read, write = os.pipe()
        self.out = os.fdopen(read, 'rb')
        py = Path.home()/'vllm-repro/bin/python'
        self.proc = subprocess.Popen([py, Path(__file__).with_name('page_manager.py'),str(write)],
            stdin=subprocess.PIPE, pass_fds=(write,))
        os.close(write)

    def request(self, op, arg=None):
        pickle.dump((op,arg),self.proc.stdin,protocol=5)
        self.proc.stdin.flush()
        return pickle.load(self.out)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.out.close()

@triton.jit
def _move(addresses, pool, table, shift, start_dense, start_table, length,
          pages:tl.constexpr, transpose_v:tl.constexpr, store:tl.constexpr,
          TILE_T:tl.constexpr,TILE_H:tl.constexpr):
    i = tl.program_id(0)*TILE_T + tl.arange(0,TILE_T)
    h = tl.program_id(1)*TILE_H + tl.arange(0,TILE_H)
    layer = tl.program_id(2)
    native = tl.load(addresses+layer).to(tl.pointer_type(tl.uint16))
    position = i+start_table+shift
    page = tl.load(table+position//16, mask=i<length, other=0)
    dense_token = i+start_dense
    if transpose_v and layer>=30:
        idx = dense_token[:,None]+28080*h[None,:]
        page_idx = (page*24576 + position%16)[:,None] + h[None,:]*16
    else:
        idx = dense_token[:,None]*1536+h[None,:]
        page_idx = (page*24576 + (position%16)*1536)[:,None]+h[None,:]
    gpu_page = pool + layer.to(tl.int64)*pages*24576 + page_idx
    if store:
        tl.store(gpu_page,tl.load(native+idx,mask=i[:,None]<length,other=0),mask=i[:,None]<length)
    else:
        tl.store(native+idx,tl.load(gpu_page,mask=i[:,None]<length,other=0),mask=i[:,None]<length)

class Storage:
    def __init__(self, kvs, client, stats):
        self.kvs = kvs
        self.client = client
        self.stats = stats
        self.version,self.pages,parent = self.client.request('reset')
        assert self.version.startswith('0.32.') and len(kvs)==LAYERS
        values = [k._k for k in kvs]+[k._v for k in kvs]
        assert all(tuple(t.shape)==(1,TOTAL,12,128) and t.element_size()==2 for t in values)
        assert all(t.is_contiguous() for t in values[:LAYERS])
        self.transpose_v=not values[-1].is_contiguous()
        assert all(t.is_contiguous() or (self.transpose_v and t.stride()[1:]==(1,128*TOTAL,TOTAL)) for t in values[LAYERS:])
        self.addr=torch.tensor([t.data_ptr() for t in values],device='cuda',dtype=torch.int64)
        self.pool=torch.empty((2*LAYERS,self.pages,PAGE*H),device='cuda',dtype=torch.uint16)
        self.parent=self.map(parent)
        self.transfer(self.parent,SINK,0,12*S,True)
        self.candidate=None
        self.generation=0
        self.staged=None
        self.active_ids={id(k) for k in kvs}
        stats['pool_bytes']=self.pool.numel()*2
        stats['page_size_tokens']=PAGE
        stats['manager_version']=self.version

    def map(self, desc):
        shift, ids = desc
        assert all(0<i<self.pages for i in ids)
        return shift,torch.tensor(ids,dtype=torch.int32,device='cuda')

    def transfer(self, table, dense_start, table_start, length, store):
        offset,gpu=table
        _move[(triton.cdiv(length,16), H//128, 2*LAYERS)](self.addr,self.pool,gpu,offset,
            dense_start,table_start,length,self.pages,self.transpose_v,store,16,128,num_warps=4)
        metric='scatter_bytes' if store else 'gather_bytes'
        self.stats[metric]+=length*H*2*2*LAYERS

    def start(self):
        assert self.candidate is None
        desc,pairs=self.client.request('start')
        self.candidate=self.map(desc)
        for a,b in pairs:
            self.pool[:,b,:].copy_(self.pool[:,a,:])
            self.stats['cow_pairs']+=1
        if self.staged != ('candidate',self.generation):
            self.transfer(self.candidate,SINK,0,11*S,False)
            self.staged=('candidate',self.generation)
        self.stats['attempts']+=1

    def write(self):
        self.transfer(self.candidate,SINK+11*S,11*S,S,True)

    def finish(self,keep):
        self.client.request('finish',keep)
        if keep:
            self.generation+=1
            self.parent=self.candidate
            self.staged=('parent',self.generation)
        self.candidate=None

    def expose_committed(self):
        assert self.candidate is None
        if self.staged!=('parent',self.generation):
            self.transfer(self.parent,SINK,0,12*S,False)
            self.staged=('parent',self.generation)

class Candidate:
    def __init__(self,owner,pipeline,cache,registry,index):
        self.owner,self.cache,self.index=owner,cache,index
        self.tc=cache.transformer_cache
        self.kvs=[b.self_attn for b in self.tc.network_cache.block_caches]
        self.refresh=(index-18)%4==0
        self.abortable=not owner.retry
        owner.retry=False
        self.journals=[]
        state=owner.storage
        assert state is not None and state.kvs[0] is self.kvs[0]
        assert self.tc.autoregressive_index==cache.autoregressive_index==index-1
        self.aux=MutableTreeSnapshot(cache.encoder_cache) if self.abortable else None
        self.rng=pipeline.diffusion_model.rng
        self.rng_state=self.rng.get_state().clone() if self.abortable else None
        self.final,self.rope=cache.final_state,self.tc.rope_freqs
        state.start()
        self.saved_bytes=0 if self.aux is None else self.aux.bytes+self.rng_state.numel()*self.rng_state.element_size()
        owner.snapshots.append(dict(index=index,retry=not self.abortable,refresh=self.refresh,
            owned_KV_bytes=0,new_KV_copy_bytes=0,total_private_bytes=self.saved_bytes))

    def abort(self):
        assert self.abortable
        self.owner.storage.finish(False)
        self.tc.finalize(self.index)
        for kv in self.kvs:
            assert kv._prev_chunk_idx==self.index and kv._curr_chunk_idx is None
            kv._prev_chunk_idx=self.index-1
        self.aux.restore()
        self.cache.autoregressive_index=self.tc.autoregressive_index=self.index-1
        self.cache.final_state,self.tc.rope_freqs=self.final,self.rope
        self.tc.camera_cache_chunk_idx=-1
        self.rng.set_state(self.rng_state)
        self.aux.release()
        self.owner.retry=True

    def commit(self):
        assert self.refresh
        # The refresh rewrote this candidate's noisy tail with clean K/V.
        self.owner.storage.write()
        self.owner.storage.finish(True)
        if self.aux is not None:self.aux.release()

    def commit_retained_history(self):
        assert not self.refresh
        self.owner.storage.finish(False)
        for kv in self.kvs:kv.after_update(self.index)
        if self.aux is not None:self.aux.release()

class PagedControl:
    def __init__(self,client,gate):
        self.client=client
        self.storage=None
        self.snapshots=[]
        self.retry=False
        self.stats=dict(scatter_bytes=0,gather_bytes=0,cow_pairs=0,attempts=0)
        def flushed(index,cache):
            self.storage.write()
            gate(index,cache)
        self.control=cc.CancellableControl('one_retain_p4',snapshots=True,hook=flushed)

    @contextlib.contextmanager
    def install(self,pipeline):
        native_roll=BlockKVCache._roll_local_window_left
        orig=grid.cache_digest
        def roll(kv,shift):
            if self.storage is not None and id(kv) in self.storage.active_ids:
                assert shift==S and self.storage.candidate is not None
                return
            return native_roll(kv,shift)
        def digest(cache):
            if self.storage is not None:self.storage.expose_committed()
            return orig(cache)
        def make(*args):return Candidate(self,*args)
        with patch.object(BlockKVCache,'_roll_local_window_left',roll),patch.object(cc,'RetainableCheckpoint',make),self.control.install(pipeline),patch.object(grid,'cache_digest',digest):
            original_finalize=pipeline.finalize
            def finalize(index,cache):
                result=original_finalize(index,cache)
                if index==17:
                    kvs=[b.self_attn for b in cache.transformer_cache.network_cache.block_caches]
                    self.storage=Storage(kvs,self.client,self.stats)
                return result
            with patch.object(pipeline,'finalize',finalize):
                yield self
            assert self.storage is not None and not self.retry and self.storage.candidate is None
