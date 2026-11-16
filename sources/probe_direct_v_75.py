"""Finite correctness and CUDA-graph operator qualification, all artifacts remote."""
import argparse, hashlib, json, time, traceback
from pathlib import Path
import torch
from matrix_game.inference.rtx5090_sage.sage_attention import SageWindow, _fused
from matrix_direct_v_75 import direct_v, DirectVWindow


def bits(x):
    return x.view(torch.uint8)


def same(a, b):
    return torch.equal(bits(a), bits(b))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True, type=Path); args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    report = dict(status='running', checks=[], timings=[], started=time.time())
    def save():
        (args.out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    try:
        for seed in (75, 76, 77):
            torch.manual_seed(seed)
            x = torch.randn((1, 1215, 24, 128), device='cuda', dtype=torch.bfloat16)
            if seed == 76:
                x *= torch.logspace(-4, 4, 128, device='cuda', dtype=torch.bfloat16)
            if seed == 77:
                x[:, :, 0, 0] = 0
            perm = torch.zeros((1,128,24,1216), device='cuda', dtype=x.dtype)
            ref = torch.zeros_like(perm, dtype=torch.float8_e4m3fn)
            cand = torch.zeros_like(ref)
            rs = torch.ones((1,24,128), device='cuda'); cs = torch.ones_like(rs)
            _fused.transpose_pad_permute_cuda(x, perm, 0)
            _fused.scale_fuse_quant_cuda(perm, ref, rs, 1215, 2.25, 0)
            direct_v(x, cand, cs)
            ok = same(ref,cand) and same(rs,cs)
            report['checks'].append(dict(seed=seed, quant_bits=same(ref,cand), scale_bits=same(rs,cs),
                quant_mismatch=int((bits(ref)!=bits(cand)).sum()), scale_max_diff=float((rs-cs).abs().max())))
            save(); assert ok, report['checks'][-1]
        torch.manual_seed(75001)
        k=torch.randn((1,8505,24,128),device='cuda',dtype=torch.bfloat16)
        v=torch.randn_like(k); newv=torch.randn_like(v[:,:405]); q=torch.randn_like(newv)
        a,b=SageWindow(parts=7),DirectVWindow()
        for i in range(44):
            slot=405+(i%19)*405
            if i:
                k[:,slot:slot+405].copy_(k[:,-405:]); v[:,slot:slot+405].copy_(v[:,-405:])
            if i in (20,40): a.valid=b.valid=False
            for w in (a,b): w.prepare(k,v,8100,8505,0,slot if i else None)
            # Exercise repeated forwards on the same current block.
            for step in range(2):
                k[:,0:405].mul_(-1); k[:,-405:].add_(0.01); v[:,-405:].copy_(newv)
                ya=a.attention(q,k,newv,8100,sink_rotated=bool(i%2))
                yb=b.attention(q,k,newv,8100,sink_rotated=bool(i%2))
                for name in ('v_fp8','v_scale','k_int8','k_scale','key_mean'):
                    assert same(getattr(a,name),getattr(b,name)), (i,step,name)
                assert same(ya,yb),(i,step,'attention')
        report['ring_attention_checks']=88
        report['original_permutation_bytes']=a.vperm.numel()*a.vperm.element_size()
        report['candidate_permutation_bytes']=b.vperm.numel()*b.vperm.element_size()
        # Shared raw V producer write included in both paths.
        graphs={}; ys={}
        for label,w in [('original',a),('direct',b)]:
            work=torch.cuda.Stream(); work.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(work):
                for _ in range(4):
                    v[:,-405:].copy_(newv); w.attention(q,k,newv,8100,True)
            torch.cuda.current_stream().wait_stream(work)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                v[:,-405:].copy_(newv); ys[label]=w.attention(q,k,newv,8100,True)
            graphs[label]=g
        for repeat in range(3):
            for label in (['original','direct'] if repeat%2==0 else ['direct','original']):
                g=graphs[label]
                for _ in range(20): g.replay()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(100): g.replay()
                end.record(); end.synchronize()
                report['timings'].append(dict(repeat=repeat,arm=label,mean_ms=start.elapsed_time(end)/100))
        report.update(status='completed',exact=True,ended=time.time());save()
        print(json.dumps(report,indent=2))
    except BaseException:
        report.update(status='failed',error=traceback.format_exc());save();raise


if __name__=='__main__': main()
