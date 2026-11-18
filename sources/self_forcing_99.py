"""Same-position replacement on the official Self Forcing DMD model, on one GPU."""
import argparse
import gc
import hashlib
import inspect
import json
import textwrap
import time

import torch

from self_forcing_99_setup import ROOT, RUN, configure

BLOCK = 4680
CAP = 2 * BLOCK
DTYPE = torch.bfloat16
DEVICE = "cuda"
SHAPE = (1, 3, 16, 60, 104)


def digest(items):
    h = hashlib.sha256()
    for value in items:
        if isinstance(value, torch.Tensor):
            x = value.detach().contiguous().cpu()
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


def fast_forward(cls, attn):
    # Transplant only the pinned cache-manager region. All projections, math and outputs
    # come directly from the upstream attention class.
    def update(q, k, v, cache, start):
        end = start + k.shape[1]
        assert k.shape[1] == BLOCK and start % BLOCK == 0
        previous = cache["cursor"]
        assert end in (previous, previous + BLOCK)
        if end > previous and previous >= CAP:
            for key in ("k", "v"):
                data = cache[key]
                data[:, :BLOCK].copy_(data[:, BLOCK:])
        length = min(end, CAP)
        cache["k"][:, length - BLOCK:length].copy_(k)
        cache["v"][:, length - BLOCK:length].copy_(v)
        cache["cursor"] = end
        cache["global_end_index"].fill_(end)
        cache["local_end_index"].fill_(length)
        return attn(q, cache["k"][:, :length], cache["v"][:, :length])

    source = textwrap.dedent(inspect.getsource(cls.forward))
    begin = source.index("        current_end = current_start + roped_query.shape[1]")
    finish = source.index("    # output", begin)
    assert "num_rolled_tokens" in source[begin:finish]
    code = source[:begin] + "        x = update(roped_query, roped_key, v, kv_cache, current_start)\n\n" + source[finish:]
    namespace = dict(cls.forward.__globals__, update=update)
    exec(compile(code, "<two-block-sliding-cache>", "exec"), namespace)
    return namespace["forward"]


def load(window=6):
    configure()
    from utils.wan_wrapper import WanDiffusionWrapper, CausalWanModel, FlowMatchScheduler, WanVAEWrapper
    from wan.modules import attention as kernels, model
    from wan.modules.causal_model import CausalWanSelfAttention

    def cross(q, k, v, k_lens=None):
        assert k_lens is None, "the tested T2V path has full-length padded cross conditioning"
        return kernels.attention(q, k, v)
    model.flash_attention = cross
    config = json.loads((RUN / "stage/config.json").read_text())
    gen = WanDiffusionWrapper.__new__(WanDiffusionWrapper)
    torch.nn.Module.__init__(gen)
    gen.model = CausalWanModel(**{k:v for k,v in config.items() if not k.startswith("_")},
                               local_attn_size=window, sink_size=0)
    gen.model.num_frame_per_block = 3
    gen.uniform_timestep = False
    gen.scheduler = FlowMatchScheduler(shift=5., sigma_min=0., extra_one_step=True)
    gen.scheduler.set_timesteps(1000, training=True)
    gen.seq_len = 32760
    gen.post_init()
    ckpt = ROOT / "resources/self_forcing99/self_forcing_dmd.pt"
    weights = torch.load(ckpt, mmap=True, map_location="cpu", weights_only=True)
    name = "generator_ema" if "generator_ema" in weights else "generator"
    print("checkpoint", list(weights)[:6], name, flush=True)
    gen.load_state_dict(weights[name], strict=True)
    del weights
    gen.to(device=DEVICE, dtype=DTYPE).eval()
    vae = WanVAEWrapper().to(device=DEVICE, dtype=DTYPE).eval()
    ctx = torch.load(RUN / "context.pt", weights_only=True).to(DEVICE)
    steps = torch.cat((gen.scheduler.timesteps.cpu(), torch.zeros(1)))[torch.tensor([0,250,500,750])]
    cls = CausalWanSelfAttention
    return gen, vae, ctx, steps, cls, cls.forward, fast_forward(cls, kernels.attention), name


def caches():
    def tensor():
        return torch.zeros((1,CAP,12,128), device=DEVICE,dtype=DTYPE)
    kv = [dict(k=tensor(),v=tensor(),global_end_index=torch.zeros(1,device=DEVICE,dtype=torch.long),
               local_end_index=torch.zeros(1,device=DEVICE,dtype=torch.long),cursor=0) for _ in range(30)]
    return kv, [dict(is_init=False) for _ in range(30)]


def copy_tree(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, copy=True)
    if isinstance(x, list):
        return [copy_tree(v, device) for v in x]
    if isinstance(x, dict):
        return {k:copy_tree(v, device) for k,v in x.items()}
    return x


def sample(gen, ctx, steps, kv, cross, start, seed, clean):
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    def noise():
        return torch.randn(SHAPE, generator=rng, dtype=DTYPE, device=DEVICE)
    x = noise()
    cond = {"prompt_embeds":ctx}
    for i, step in enumerate(steps):
        t = torch.ones((1,3),device=DEVICE,dtype=torch.long)*step
        _, out = gen(x, cond, t, kv, cross, current_start=start)
        if i + 1 < len(steps):
            nt = torch.ones(3,device=DEVICE,dtype=torch.long)*steps[i+1]
            x = gen.scheduler.add_noise(out.flatten(0,1), noise().flatten(0,1), nt).unflatten(0,(1,3))
    if clean:
        gen(out,cond,torch.zeros_like(t),kv,cross,current_start=start)
    return out, rng.get_state()


def decode(vae, latent):
    out = vae.decode_to_pixel(latent.contiguous(), use_cache=True)
    return ((out + 1) * 127.5).clamp(0,255).to(torch.uint8).cpu()


def snapshot_state(kv, cross, vae, latent, pixels, rng):
    return dict(self_kv=digest(c[k] for c in kv for k in ("k","v")),
                positions=digest(c[k] for c in kv for k in ("global_end_index","local_end_index")),
                cross_kv=digest(c[k] for c in cross for k in ("is_init","k","v")),
                decoder=digest(vae.model._feat_map), rng=digest([rng]),latent=digest([latent]),
                rgb=digest([pixels]))


def synced():
    torch.cuda.synchronize()
    return time.perf_counter()


def do_run(env, parent, arm, seed, audit):
    gen, vae, ctx, steps, cls, native, fast, _ = env
    cls.forward = native if arm == "native" else fast
    kv, cross, features = copy_tree(parent, DEVICE)
    vae.model.clear_cache()
    vae.model._feat_map = features
    torch.cuda.reset_peak_memory_stats()
    begin = synced()
    backup = None
    backup_bytes = 0
    if arm == "undo":
        backup = [(c["k"][:,:BLOCK].clone(), c["v"][:,:BLOCK].clone()) for c in kv]
        backup_bytes = sum(t.numel()*t.element_size() for pair in backup for t in pair)
    rejected = None
    if arm != "oracle":
        rejected, _ = sample(gen, ctx[0:1], steps, kv, cross, CAP, seed, False)
    synced()
    peak_to_decision = torch.cuda.max_memory_allocated()
    live_at_decision = torch.cuda.memory_allocated()
    decision = time.perf_counter()
    recover_begin, recover_end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    recover_begin.record()
    if arm == "undo":
        for c,(k,v) in zip(kv,backup):
            for key,old in (("k",k),("v",v)):
                c[key][:,BLOCK:].copy_(c[key][:,:BLOCK])
                c[key][:,:BLOCK].copy_(old)
            c["cursor"] = CAP
            c["local_end_index"].fill_(CAP)
            c["global_end_index"].fill_(CAP)
        # Drop the loop variables as well as the list before starting the retry.
        del backup, k, v, old
    for c in cross:
        c["is_init"] = False
    recover_end.record()
    replacement,rng = sample(gen, ctx[1:2], steps, kv, cross, CAP, seed, True)
    first = decode(vae, replacement[:,:1])
    first_time = time.perf_counter()
    rest = decode(vae, replacement[:,1:])
    finished = time.perf_counter()
    peak = torch.cuda.max_memory_allocated()
    accepted = torch.cat((first,rest),dim=1)
    if not replacement.isfinite().all() or first.max() == first.min():
        raise RuntimeError("non-finite or constant replacement")
    result = dict(arm=arm, seed=seed, backup_bytes=backup_bytes,
                  recovery_gpu_ms=recover_begin.elapsed_time(recover_end),
                  decision_first_ms=1000*(first_time-decision),decision_full_ms=1000*(finished-decision),
                  candidate_first_ms=1000*(first_time-begin), peak_allocated=peak, frames=accepted.shape[1],
                  peak_to_decision=peak_to_decision, live_at_decision=live_at_decision,
                  first_frames=first.shape[1],
                  rejected_differs=None if rejected is None else not torch.equal(rejected,replacement))
    if audit:
        result["accepted"] = snapshot_state(kv,cross,vae,replacement,accepted,rng)
    follow_start = synced()
    follow,rng = sample(gen,ctx[1:2],steps,kv,cross,CAP+BLOCK,seed+100000,True)
    pixels = decode(vae,follow)
    result["following_ms"] = 1000*(time.perf_counter()-follow_start)
    if audit:
        result["following"] = snapshot_state(kv,cross,vae,follow,pixels,rng)
    vae.model.clear_cache()
    return result


def make_parent(env, seed):
    gen, vae, ctx, steps, cls, native, fast, _ = env
    cls.forward = fast
    kv, cross = caches()
    vae.model.clear_cache()
    for pos in (0,BLOCK):
        z,_ = sample(gen,ctx[:1],steps,kv,cross,pos,seed+pos,True)
        decode(vae,z)
    snapshot = copy_tree([kv,cross,vae.model._feat_map],"cpu")
    vae.model.clear_cache()
    return snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    args = parser.parse_args()
    directory = RUN / args.out
    directory.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    with torch.inference_mode():
        env = load()
        print("loaded",list(map(float,env[3])),flush=True)
        rows = []
        # Each seed includes an independent parent and a no-candidate oracle.
        orders = [["oracle","native","undo","direct"],["undo","direct","native","oracle"],
                  ["direct","native","oracle","undo"],["native","oracle","undo","direct"]]
        for index, arms in enumerate(orders):
            seed = 20990 + index * 101
            parent = make_parent(env,seed)
            print("parent ready",index,flush=True)
            for arm in arms:
                row = do_run(env,parent,arm,seed+50,True)
                row["warmup"] = index == 0
                rows.append(row)
                with (directory/"rows.jsonl").open("a") as f:
                    f.write(json.dumps(row)+"\n")
                print(index,arm,round(row["decision_first_ms"],2),round(row["recovery_gpu_ms"],3),flush=True)
            group = rows[-4:]
            reference = next(i for i in group if i["arm"]=="oracle")
            for row in group:
                for field in ("accepted","following"):
                    diff = [k for k,v in reference[field].items() if row[field][k]!=v]
                    if diff:
                        raise RuntimeError(f"{index} {row['arm']} {field} mismatch {diff}")
                if row["arm"] != "oracle" and not row["rejected_differs"]:
                    raise RuntimeError("candidate not distinct")
            del parent
            gc.collect()
        (directory/"result.json").write_text(json.dumps(dict(rows=rows,checkpoint=env[-1],
             steps=env[3].tolist(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),all_exact=True),indent=2))
        print("all exact",flush=True)


if __name__ == "__main__":
    main()
