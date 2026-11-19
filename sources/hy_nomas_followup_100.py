"""Official INT8 commits, two user undos, and a new commit vs a fresh shorter history."""
import hashlib
import json
from types import SimpleNamespace
import torch
import hy_nomas_rollback_100 as runner

F=880
L=2


def digest(items):
    h=hashlib.sha256()
    for t in items:
        h.update(t.contiguous().cpu().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def state():
    cap=18*(F+max(runner.TEXT))
    obj=SimpleNamespace(kv_cache=[],cache_mask_list=[],_interactive_segment_count=0,
        _interactive_segment_cache_tokens=[],_interactive_segment_latent_lengths=[],
        _interactive_segment_noise_rng_states=[],_interactive_noise_generator=torch.Generator().manual_seed(338),
        _interactive_noise_bank=torch.empty((1,1,0)),global_frame_counter=0,cache_valid_len=0,
        _interactive_cached_action_tails=[],_interactive_cached_seg_video_ranges=[])
    for _ in range(L):
        c,m=runner.allocate(cap); c.update(swa_capacity=cap,swa_sampling='temporal_context',swa_past_frames=18)
        obj.kv_cache.append(c);obj.cache_mask_list.append(m)
    return obj


def commit(o,tag):
    i=o._interactive_segment_count
    size=4*F+runner.TEXT[i%4]
    old_size=o._interactive_noise_bank.shape[2]
    o._interactive_segment_noise_rng_states.append((o._interactive_noise_generator.get_state(),old_size))
    noise=torch.rand((1,1,4),generator=o._interactive_noise_generator)
    o._interactive_noise_bank=torch.cat((o._interactive_noise_bank,noise),dim=2)
    for layer,(c,m) in enumerate(zip(o.kv_cache,o.cache_mask_list)):
        g=torch.Generator(device="cuda").manual_seed(17428+tag*41+layer)
        dims=(1,size,runner.HEADS,runner.WIDTH)
        k=torch.randn(dims,dtype=torch.bfloat16,device='cuda',generator=g)
        v=torch.randn(dims,dtype=torch.bfloat16,device='cuda',generator=g)
        valid=torch.rand((1,size),device='cuda',generator=g)>.07
        c.update(swa_segment_index=i,swa_action_start=runner.TEXT[i%4]//2)
        runner.native.commit_uniform_history(c,m,k,v,valid,4*F,runner.TEXT[i%4],F)
    o._interactive_segment_cache_tokens.append(size)
    o._interactive_segment_latent_lengths.append(4)
    o._interactive_segment_count+=1
    o.global_frame_counter+=4
    o.cache_valid_len=o.kv_cache[0]['swa_valid_len']


def snapshot(o):
    n=o.cache_valid_len
    archives=[r for c in o.kv_cache for r in c['swa_archive']]
    return dict(kv=digest(c[k][:,:n] for c in o.kv_cache for k in runner.KV),
        mask=digest(o.cache_mask_list),rng=digest([o._interactive_noise_generator.get_state()]),
        noise=digest([o._interactive_noise_bank]),archive=digest(getattr(r,k) for r in archives for k in (*runner.KV,'mask')),
        frames=[list(c['swa_frame_ids']) for c in o.kv_cache],
        layout=[c['swa_uniform_layout'] for c in o.kv_cache],
        size=[c['swa_archive_bytes'] for c in o.kv_cache],
        count=o._interactive_segment_count,total_frames=o.global_frame_counter,tokens=n)


def main():
    entry=runner.load_entry()
    out=runner.ROOT/'runs/hy_nomas100/followup01';out.mkdir(exist_ok=False)
    with torch.inference_mode():
        oracle=state();refs={}
        for i in range(7):
            commit(oracle,i)
            if i in (5,6):refs[i+1]=snapshot(oracle)
        oracle=state()
        for i in range(6):commit(oracle,i)
        commit(oracle,99);refs["replacement"]=snapshot(oracle)
        results={}
        for arm in ("official","incremental","tide"):
            o=state()
            for i in range(8):commit(o,i)
            receipts=[]
            for remain in (7,6):
                runner.native.apply_history_rollback=runner.ORIGINAL if arm=="official" else runner.optimized(arm)
                ret=entry(o);sig=snapshot(o);assert sig==refs[remain],(arm,remain)
                receipts.append(ret)
            commit(o,99);sig=snapshot(o)
            assert sig==refs["replacement"],arm
            results[arm]=receipts
        (out/'result.json').write_text(json.dumps(dict(layers=L,tokens_per_frame=F,exact=True,
                  references=refs,undo_returns=results,weights_loaded=False),indent=2))
        print("two undos and replacement commit exact",flush=True)


if __name__=="__main__":
    main()
