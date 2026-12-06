"""Test direct vLLM paged attention on a real LingBot layer, separately from the timing grid."""
import argparse
import dataclasses
import json
from pathlib import Path
from unittest.mock import patch


def capture(path):
    import torch
    from lingbot.impl.transformer.impl import modules
    import probe_lingbot_grid97 as grid
    import probe_lingbot_retry_102 as fixed

    base = grid.base
    grid.args = argparse.Namespace(scene="00", out=path.parent)
    base.ARGS = argparse.Namespace(length=1, decoder="compiled", scene="00", blocks=48,
                                   warmup=24, compare_native=False)
    original_config = base.config

    def config(args):
        decoder = grid.TaehvVAEDecoderConfig(checkpoint_path=str(base.A / "taehv/lighttaew2_1.pth"),
                                             use_compile=True, use_cuda_graph=False)
        return dataclasses.replace(original_config(args), decoder=decoder)

    original_attention = modules.scaled_fp8_attention
    hits = 0
    def save_layer(q, k, v, **kwargs):
        nonlocal hits
        result = original_attention(q, k, v, **kwargs)
        if q.shape[1] == 1560 and k.shape[1] == 28080:
            hits += 1
            if hits == 1:
                snapshot = {name: tensor.detach().cpu().contiguous()
                            for name, tensor in zip(("q", "k", "v", "sage"), (q, k, v, result))}
                torch.save(snapshot, path)
        return result

    trace_file = base.R / "runs/tidekv_grid97_v2/scene00/formal_1_smooth_uniform_row.json"
    recorded = json.loads(trace_file.read_text())["attempts"]
    trace = [[a for a in recorded if a["index"] == i] for i in range(20)]
    app = grid.Probe()
    try:
        with grid.dynamo_config.patch(**grid.OPTIONS), base.continued_image_encoding(), \
                patch.object(base, "config", config), patch.object(modules, "scaled_fp8_attention", save_layer):
            app.init(["--total-blocks", "48", "--warmup-blocks", "24", "--no-ui", "--seed", "20261108"])
            fixed.rollout(app, "reference", trace, [], {"count": 0})
        assert hits > 0 and path.exists(), "The original full-window Sage kernel was not observed"
    finally:
        app.close()


def compare(path, output):
    import hashlib
    import torch
    import vllm
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    samples = torch.load(path, weights_only=True)
    q, k, v, sage = [samples[name].squeeze(0).cuda() for name in ("q", "k", "v", "sage")]
    nq, nk = len(q), len(k)
    size = 16
    assert nk % size == 0 and q.dtype == torch.bfloat16 and k.shape == v.shape
    gen = torch.Generator().manual_seed(105)
    table = torch.randperm(nk // size, generator=gen, dtype=torch.int32).cuda()
    def page(x):
        physical = torch.empty_like(x).view(-1, size, *x.shape[1:])
        physical[table.long()] = x.view_as(physical)
        assert torch.equal(physical[table.long()].reshape_as(x), x)
        return physical
    pk, pv = page(k), page(v)
    cuq = torch.tensor([0, nq], device="cuda", dtype=torch.int32)
    cuk = torch.tensor([0, nk], device="cuda", dtype=torch.int32)
    def metrics(a, b):
        diff = (a.float() - b.float())
        return dict(equal=torch.equal(a, b), differing_elements=int((a != b).sum()),
                    elements=a.numel(), max_abs=diff.abs().max().item(),
                    relative_rms=(diff.square().mean()/b.float().square().mean()).sqrt().item())
    data = dict(shape_q=list(q.shape),shape_kv=list(k.shape),page_size=size,version=vllm.__version__,
                device=torch.cuda.get_device_name(),reference="Original compiled LingBot Sage FP8, first full-window attention",
                source_sha256=hashlib.file_digest(path.open("rb"), "sha256").hexdigest())
    try:
        dense = flash_attn_varlen_func(q,k,v,nq,cuq,nk,cu_seqlens_k=cuk,causal=False,fa_version=2)
        paged = flash_attn_varlen_func(q,pk,pv,nq,cuq,nk,seqused_k=cuk[1:].contiguous(),
                                      block_table=table[None],causal=False,fa_version=2)
        data["backend"] = "vllm.vllm_flash_attn.flash_attn_varlen_func/fa2"
    except (RuntimeError, NotImplementedError) as error:
        # Some FA2 wheel/device combinations require a larger page granularity.
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper, single_prefill_with_kv_cache
        data["vllm_fa2_error"] = str(error)
        workspace = torch.empty(128*2**20,dtype=torch.uint8,device="cuda")
        wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
        ptr = torch.tensor([0,len(table)],dtype=torch.int32,device="cuda")
        last = torch.tensor([size],dtype=torch.int32,device="cuda")
        wrapper.plan(cuq,ptr,table,last,q.shape[1],k.shape[1],k.shape[2],size,
                     causal=False,q_data_type=q.dtype,kv_data_type=k.dtype)
        paged = wrapper.run(q,(pk,pv))
        dense = single_prefill_with_kv_cache(q,k,v,causal=False,backend="fa2")
        data["backend"] = "FlashInfer/fa2"
    assert torch.isfinite(paged).all() and torch.isfinite(dense).all()
    data.update(paged_vs_original_sage=metrics(paged, sage), paged_vs_same_family_dense=metrics(paged, dense))
    output.write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture","compare"))
    parser.add_argument("sample", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        assert not args.sample.exists()
        capture(args.sample)
    else:
        compare(args.sample, args.result)
