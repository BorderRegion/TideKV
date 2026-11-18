"""GPU replay of the pinned Hy-Nomas archived rollback, with independent planners."""
import argparse
import ast
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import torch

ROOT = Path(os.environ.get("TIDEKV_ROOT", "/home/ws/work/kv_video_exp"))
UP = ROOT / "src/hy_nomas100"
sys.path.insert(0, str(UP))
from hymm.models.dit.modules import uniform_history_cache as native

KV = ("k", "v", "k_scale", "v_scale")
ARMS = ("official", "fast_full", "incremental", "tide")
ORIGINAL = native.apply_history_rollback
WINDOW = 18
SEG = 4
TEXT = (19, 37, 61, 23)
HEADS, WIDTH = 16, 128
BYTES_PER_ROW = HEADS * (2 * WIDTH + 2 * 4)


def load_entry():
    src = (UP/"hymm/pipeline/causal_ar.py").read_bytes()
    assert hashlib.sha256(src).hexdigest() == "95fe1bae025e5474b185033e12986ab9934bc5054cd95f79df1830ad04c37b9a"
    assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest() == "041c1ce891d89f7271d0182ea4b64fd7d58b777fc5130f9426de1ce8dc753840"
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=="CPTCausalInferencePipeline")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name=="rollback_last_interactive_segment")
    scope = dict(torch=torch, validate_swa_streaming_rollback=native.validate_swa_streaming_rollback,
                 ARCHIVED_HISTORY_SAMPLINGS=native.ARCHIVED_HISTORY_SAMPLINGS, logger=logging.getLogger("nomas"))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(UP/"hymm/pipeline/causal_ar.py"), "exec"), scope)
    return scope[method.name]


def make_records(layers, frames, tpf):
    gen = torch.Generator(device="cuda").manual_seed(980107)
    result = []
    sizes = [SEG*tpf+TEXT[s%4] for s in range(frames//SEG)]
    for layer in range(layers):
        host = {}
        for k in KV + ("mask",):
            scale = k.endswith("scale")
            shape = (1,sum(sizes)) if k=="mask" else (1,sum(sizes),HEADS,1 if scale else WIDTH)
            dtype = torch.bool if k=="mask" else torch.float32 if scale else torch.int8
            dest = torch.empty(shape, dtype=dtype, pin_memory=True)
            if k=="mask":
                values = torch.rand(shape,device="cuda",generator=gen)>0.11
            elif scale:
                values = torch.rand(shape,device="cuda",generator=gen)
            else:
                values = torch.randint(-127,128,shape,dtype=dtype,device="cuda",generator=gen)
            dest.copy_(values)
            host[k]=dest
            del values
        segments=[]
        start=0
        for s,length in enumerate(sizes):
            end=start+length
            segments.append(native.ArchivedSegment(s,SEG*s,SEG,SEG*tpf,TEXT[s%4],TEXT[s%4]//2,
                **{k:host[k][:,start:end] for k in host}))
            start=end
        result.append(segments)
    return result


def allocate(capacity):
    data={}
    for k in KV:
        scale=k.endswith("scale")
        data[k]=torch.empty((1,capacity,HEADS,1 if scale else WIDTH),device="cuda",
                            dtype=torch.float32 if scale else torch.int8)
    return data,torch.empty((1,capacity),device="cuda",dtype=torch.bool)


def required(records, frames, tpf):
    """Token blocks in canonical target order; a text block belongs to its segment."""
    blocks=[]
    layout=[]
    pos=0
    for rec in records:
        selected=[f for f in frames if rec.frame_start<=f<rec.frame_start+rec.frame_count]
        if not selected:
            continue
        begin=pos
        for f in selected:
            blocks.append((rec.segment_index,(f-rec.frame_start)*tpf,tpf,pos))
            pos+=tpf
        video_end=pos
        if rec.text_tokens:
            blocks.append((rec.segment_index,rec.image_tokens,rec.text_tokens,pos))
            pos+=rec.text_tokens
        layout.append((rec.segment_index,begin,video_end,video_end,pos,rec.action_start))
    return blocks,tuple(layout),pos


def incremental(child, target):
    # Ordinary identity-based lookup in the resident packed window.
    entries={(s,off,n):slot for s,off,n,slot in child}
    return [(s,off,n,dst,entries.get((s,off,n))) for s,off,n,dst in target]


def live_ranges(child, target):
    # Intersect ordered version ranges in canonical archive coordinates.
    out=[]
    i=0
    for s,off,n,dst in target:
        while i<len(child) and child[i][:2]<(s,off):
            i+=1
        slot=None
        if i<len(child) and child[i][:2]==(s,off):
            assert child[i][2]==n
            slot=child[i][3]
        out.append((s,off,n,dst,slot))
    return out


def spans(ops):
    # Merge adjacent ranges sharing a source allocation and both coordinates.
    out=[]
    for key,src,dst,n in ops:
        if out and out[-1][0]==key and out[-1][1]+out[-1][3]==src and out[-1][2]+out[-1][3]==dst:
            a,b,c,old=out[-1]
            out[-1]=(a,b,c,old+n)
        else:
            out.append((key,src,dst,n))
    return out


def schedule(arm, child, target):
    if arm=="tide":
        obligations=live_ranges(child,target)
    elif arm=="incremental":
        obligations=incremental(child,target)
    else:
        obligations=[(*item,None) for item in target]
    host=spans((s,off,dst,n) for s,off,n,dst,slot in obligations if slot is None)
    moves=spans((-1,slot,dst,n) for s,off,n,dst,slot in obligations if slot is not None and slot!=dst)
    masks=spans((s,off,dst,n) for s,off,n,dst,slot in obligations)
    # Shared rows have the same chronological order. Left moves are safe front-to-back,
    # right moves back-to-front. Copy self-overlapping individual spans via scratch.
    ordered=[m for m in moves if m[2]<m[1]] + [m for m in reversed(moves) if m[2]>m[1]]
    return host,ordered,masks


def optimized(arm):
    # Official dispatcher validates *every* layer before forwarding its first plan.
    cached=None
    def apply(cache,mask,plan):
        nonlocal cached
        if cached is None:
            child,layout,_=required(cache["swa_archive"],cache["swa_frame_ids"],plan.tokens_per_frame)
            assert layout==cache["swa_uniform_layout"]
            dest,layout,size=required(plan.records,plan.frame_ids,plan.tokens_per_frame)
            assert size==plan.valid_tokens
            host,moves,masks=schedule(arm,child,dest)
            cached=host,moves,masks,layout
        host,moves,masks,layout=cached
        for _,src,dst,n in moves:
            for k in KV:
                data=cache[k]
                view=data[:,src:src+n]
                if abs(src-dst)<n:
                    view=view.clone()
                data[:,dst:dst+n].copy_(view)
        for s,src,dst,n in host:
            rec=plan.records[s]
            for k in KV:
                cache[k][:,dst:dst+n].copy_(getattr(rec,k)[:,src:src+n],non_blocking=True)
        for s,src,dst,n in masks:
            mask[:,dst:dst+n].copy_(plan.records[s].mask[:,src:src+n],non_blocking=True)
        mask[:,plan.valid_tokens:]=False
        mask._action_tail_ranges=[]
        cache.update(swa_archive=plan.records,swa_total_frames=plan.total_frames,swa_archive_bytes=plan.archive_bytes,
                     swa_frame_ids=plan.frame_ids,swa_uniform_layout=layout,swa_valid_len=plan.valid_tokens)
        cache.pop("swa_segment_index",None)
        cache.pop("swa_action_start",None)
        cache["kv_codec_stats"]["h2d_bytes"]+=sum(m[3] for m in host)*BYTES_PER_ROW
    return apply


def make_session(records,work,child_data,ids,tpf):
    n=len(records[0])
    child,layout,count=required(records[0],ids,tpf)
    caches=[];masks=[]
    for recs,(buf,mask),(pr,pm) in zip(records,work,child_data):
        for key in KV:
            buf[key].copy_(pr[key])
        mask.copy_(pm)
        cap=mask.shape[1]
        buf.update(swa_archive=recs,swa_total_frames=n*SEG,swa_past_frames=WINDOW,swa_sampling="temporal_context",
            swa_capacity=cap,swa_valid_len=count,swa_frame_ids=ids,swa_uniform_layout=layout,
            swa_segment_index=n-1,swa_action_start=recs[-1].action_start,kv_codec_stats={"h2d_bytes":0})
        caches.append(buf);masks.append(mask)
    rng=torch.Generator().manual_seed(1000+n)
    parent_state=rng.get_state()
    torch.rand(9,generator=rng)
    return SimpleNamespace(kv_cache=caches,cache_mask_list=masks,_interactive_segment_count=n,
        _interactive_segment_cache_tokens=[r.image_tokens+r.text_tokens for r in records[0]],
        _interactive_segment_latent_lengths=[SEG]*n,
        _interactive_segment_noise_rng_states=[(parent_state,i*SEG) for i in range(n)],
        _interactive_noise_generator=rng,_interactive_noise_bank=torch.arange(n*SEG).view(1,1,-1),
        global_frame_counter=n*SEG,cache_valid_len=count),parent_state


def verify(session,reference,records,plan,ret,rng_state):
    cap=plan.valid_tokens
    assert session.global_frame_counter==plan.total_frames and session.cache_valid_len==cap
    assert ret==dict(remaining_segments=len(records[0])-1,removed_cache_tokens=plan.removed_tokens,removed_latent_frames=SEG)
    assert torch.equal(session._interactive_noise_generator.get_state(),rng_state)
    assert torch.equal(session._interactive_noise_bank.flatten(),torch.arange(plan.total_frames))
    assert len(session._interactive_segment_cache_tokens)==len(records[0])-1
    assert len(session._interactive_segment_noise_rng_states)==len(records[0])-1
    checks=[]
    for c,m,(ref,rm),recs in zip(session.kv_cache,session.cache_mask_list,reference,records):
        for k in KV:
            checks.append(torch.all(c[k][:,:cap]==ref[k][:,:cap]))
        checks.append(torch.all(m==rm))
        for key in ("swa_frame_ids","swa_uniform_layout","swa_valid_len"):
            assert c[key]==ref[key]
        assert c["swa_total_frames"]==plan.total_frames
        assert c["swa_archive_bytes"]==plan.archive_bytes
        assert len(c["swa_archive"])==len(recs)-1 and all(a is b for a,b in zip(c["swa_archive"],recs))
    expected=native.selected_action_tails(reference[0][0]["swa_uniform_layout"],reference[0][1])
    got=session._interactive_cached_action_tails
    assert len(got)==len(expected)
    for a,b in zip(got,expected):
        assert a[:3]==b[:3]
        checks.append(torch.all(a[3]==b[3]))
    assert torch.stack(checks).all().item()


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--out",required=True)
    a.add_argument("--layers",type=int,default=54)
    a.add_argument("--tpf",type=int,default=880)
    a.add_argument("--repeats",type=int,default=8)
    a.add_argument("--cells",type=int,nargs="+",default=[24,32,48,64])
    args=a.parse_args()
    folder=ROOT/"runs/hy_nomas100"/args.out
    folder.mkdir(exist_ok=False)
    entry=load_entry()
    torch.set_num_threads(4)
    print("start",torch.cuda.get_device_name(),args,flush=True)
    with torch.inference_mode():
        all_records=make_records(args.layers,max(args.cells)+SEG,args.tpf)
        cap=WINDOW*args.tpf+WINDOW*max(TEXT)
        child,work,reference=([allocate(cap) for _ in range(args.layers)] for _ in range(3))
        print("resident fixtures, bytes allocated",torch.cuda.memory_allocated(),flush=True)
        ordering=random.Random(1949)
        rows=[]
        for parent in args.cells:
            total=parent+SEG; n=total//SEG
            records=[layer[:n] for layer in all_records]
            ids=native.history_frame_indices(total,WINDOW,"temporal_context")
            target=native.history_frame_indices(parent,WINDOW,"temporal_context")
            for rs,(c,m),(oracle,om) in zip(records,child,reference):
                for dest in (c,oracle):dest["swa_capacity"]=cap
                for k in KV:c[k].fill_(19)
                native._rebuild_history(c,m,rs,ids,args.tpf)
                native._rebuild_history(oracle,om,rs[:-1],target,args.tpf)
            obj,rs=make_session(records,work,child,ids,args.tpf)
            plan=native.prepare_history_rollback(obj.kv_cache[0],obj.cache_mask_list[0],segment_index=n-1,
                                                  latent_frames=SEG,total_frames=total)
            resident,_,_=required(records[0],ids,args.tpf)
            wanted,_,N=required(records[0][:-1],target,args.tpf)
            assert incremental(resident,wanted)==live_ranges(resident,wanted)
            fastplan=schedule("incremental",resident,wanted)
            assert fastplan==schedule("tide",resident,wanted)
            print("cell",total,parent,"overlap",len(set(ids)&set(target)),"valid",N,flush=True)
            order=list(ARMS);ordering.shuffle(order)
            for rep in range(-1,args.repeats):
                seq=order[rep%4:]+order[:rep%4]
                if rep>=4:seq=list(reversed(seq))
                for arm in seq:
                    obj,rs=make_session(records,work,child,ids,args.tpf)
                    native.apply_history_rollback=ORIGINAL if arm=="official" else optimized(arm)
                    torch.cuda.synchronize()
                    t0=time.perf_counter_ns()
                    ret=entry(obj)
                    torch.cuda.synchronize()
                    ms=(time.perf_counter_ns()-t0)/1e6
                    got=sum(c["kv_codec_stats"]["h2d_bytes"] for c in obj.kv_cache)
                    full=arm in ("official","fast_full")
                    expected=(N if full else sum(x[3] for x in fastplan[0]))*BYTES_PER_ROW*args.layers
                    assert got==expected
                    verify(obj,reference,records,plan,ret,rs)
                    row=dict(arm=arm,rep=rep,child=total,parent=parent,elapsed_ms=ms,kv_h2d=got,
                        mask_h2d=N*args.layers,valid=N,overlap_frames=len(set(ids)&set(target)),
                        d2d_relocated_rows=(0 if full else sum(x[3] for x in fastplan[1]))*args.layers,
                        scratch_clone_rows=(0 if full else sum(x[3] for x in fastplan[1] if abs(x[1]-x[2])<x[3]))*args.layers,
                        exact=True)
                    with (folder/"rows.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
                    rows.append(row)
                if rep in (-1,3,args.repeats-1):print("verified",parent,rep,flush=True)
        (folder/"result.json").write_text(json.dumps(dict(args=vars(args),gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,rows=rows,shared_schedules_equal=True),indent=2))
        print("complete",len(rows),flush=True)


if __name__=="__main__":
    main()
