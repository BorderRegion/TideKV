"""Finite V-only movement probe; no model rollout or ROB speed claim.

Keep K and its reductions unchanged. Address V circularly while producing the
same logically ordered quantized tensor required by the existing attention.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import traceback

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from flashdreams.accelerated.multi_head_attention.triton.scaled_fp8_attention import _quantize_value_channels


@triton.jit
def quantize_ring(value_ptr,output_ptr,scale_ptr,offset_ptr,
                  stride_b:tl.constexpr,stride_h:tl.constexpr,stride_d:tl.constexpr,
                  LENGTH:tl.constexpr,PADDED:tl.constexpr,HEADS:tl.constexpr,DIM:tl.constexpr,
                  SINK:tl.constexpr,WINDOW:tl.constexpr,BLOCK:tl.constexpr):
    channel=tl.program_id(0)
    batch=channel//(HEADS*DIM);head=(channel//DIM)%HEADS;feature=channel%DIM
    sequence=tl.arange(0,BLOCK)
    offset=tl.load(offset_ptr)
    physical=tl.where(sequence<SINK,sequence,SINK+(sequence-SINK+offset)%WINDOW)
    values=tl.load(value_ptr+batch*stride_b+head*stride_h+feature*stride_d+physical,
                   mask=sequence<LENGTH,other=0.).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(values),axis=0)/2.,1.1754943508222875e-38)
    quantized=tl.maximum(tl.minimum(libdevice.div_rn(values,scale),448.),-448.)
    tl.store(output_ptr+channel*PADDED+sequence,quantized,mask=sequence<LENGTH)
    tl.store(scale_ptr+channel,scale)


def quantize(value,offset,sink,window):
    b,n,h,d=value.shape
    assert value.stride(1)==1 and n==sink+window and n<=32768
    padded=triton.cdiv(n,64)*64
    out=torch.empty((b,h,d,padded),device=value.device,dtype=torch.float8_e4m3fn)[...,:n].permute(0,3,1,2)
    scale=torch.empty((b,1,h,d),device=value.device,dtype=torch.float32)
    quantize_ring[(b*h*d,)](value,out,scale,offset,value.stride(0),value.stride(2),value.stride(3),
                           n,padded,h,d,sink,window,triton.next_power_of_2(n),num_warps=16)
    return out,scale


def exact(a,b):
    return torch.equal(a[0].view(torch.uint8),b[0].view(torch.uint8)) and torch.equal(a[1],b[1])


def logical(value,offset,sink):
    if offset==0:return value
    return torch.cat([value[:,:sink],value[:,sink+offset:],value[:,sink:sink+offset]],dim=1)


def run(output):
    torch.manual_seed(95)
    chunk=1560;sink=6*chunk;window=12*chunk;length=sink+window
    # Match native transposed Vstorage (sequence stride1).
    initial=torch.randn((1,12,128,length),device='cuda',dtype=torch.bfloat16).permute(0,3,1,2)
    new=torch.randn((1,12,128,chunk),device='cuda',dtype=torch.bfloat16).permute(0,3,1,2)
    offset=torch.zeros((),device='cuda',dtype=torch.int32)
    checks=[]
    for phase in range(12):
        reference=initial.clone()
        physical=initial.clone()
        physical[:,sink:]=torch.roll(initial[:,sink:],phase*chunk,dims=1)
        reference[:,sink:-chunk].copy_(reference[:,sink+chunk:].clone())
        reference[:,-chunk:].copy_(new)
        physical[:,sink+phase*chunk:sink+(phase+1)*chunk].copy_(new)
        next_offset=((phase+1)%12)*chunk;offset.fill_(next_offset)
        a=_quantize_value_channels(reference,scale_max=2.,transpose_output=True)
        b=quantize(physical,offset,sink,window)
        row=dict(phase=phase,logical_V_exact=torch.equal(reference,logical(physical,next_offset,sink)),
                 quantized_V_and_scale_exact=exact(a,b))
        checks.append(row);assert row['logical_V_exact'] and row['quantized_V_and_scale_exact'],row
        del reference,physical,a,b
    results=[];count=48
    for repetition in range(6):
        arms=['native_roll','ring_read'] if repetition%2==0 else ['ring_read','native_roll']
        outputs={};buffers={}
        for arm in arms:
            values=initial.clone();offset.zero_();torch.cuda.synchronize()
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record()
            for i in range(count):
                if arm=='native_roll':
                    values[:,sink:-chunk].copy_(values[:,sink+chunk:].clone())
                    values[:,-chunk:].copy_(new)
                    result=_quantize_value_channels(values,scale_max=2.,transpose_output=True)
                else:
                    phase=i%12
                    values[:,sink+phase*chunk:sink+(phase+1)*chunk].copy_(new)
                    offset.fill_(((phase+1)%12)*chunk)
                    result=quantize(values,offset,sink,window)
            end.record();end.synchronize()
            results.append(dict(repetition=repetition,arm=arm,updates=count,
                                mean_cuda_stream_ms=start.elapsed_time(end)/count))
            outputs[arm]=result;buffers[arm]=values
        assert exact(outputs['native_roll'],outputs['ring_read'])
        assert torch.equal(buffers['native_roll'],buffers['ring_read']) #48 is4full cycles
        del outputs,buffers,values,result
    # First pair may include cold allocator/runtime behavior; exclude it explicitly.
    paired=[]
    for i in range(1,6):
        a=next(r['mean_cuda_stream_ms'] for r in results if r['repetition']==i and r['arm']=='native_roll')
        b=next(r['mean_cuda_stream_ms'] for r in results if r['repetition']==i and r['arm']=='ring_read')
        paired.append(dict(repetition=i,native_ms=a,ring_ms=b,saved_ms=a-b,ratio=a/b))
    return dict(status='completed_operator_probe',checks=checks,measurements=results,paired=paired,
                median_saved_ms_per_layer_update=statistics.median(x['saved_ms'] for x in paired),
                all_pairs_faster=all(x['saved_ms']>0 for x in paired),
                shape=list(initial.shape),stride=list(initial.stride()),dtype=str(initial.dtype),
                model_runs=0,human_quality_claim=False,ROB_increment_claim=False,
                scope='One layer Vroll+current write+mandatory quantization, with ring-offset update cost included. CUDA stream times include host submission gaps. Not end-to-end FPS.',
                integration_gate='Only proceed on exact qualification and all five warm pairs faster. Fullmodelcache/sparsewrites/filling and actual compilation qualification remain required.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    profile=json.loads(args.profile.read_text());r=profile['runs'][0]
    # R26 did not reproduce R20's bitwise trajectory. Its own uncompiled trace
    # still establishes the actual copy operations in this pinned runtime.
    # This probe compares identical Vinputs directly and makes no R20cost claim.
    assert profile['status']=='completed_operator_profile'
    assert r['profile_new_torch_graphs']==0 and r['profile_new_triton_kernels']==0
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    args.output.mkdir(exist_ok=False)
    state=dict(status='running',profile=str(args.profile),profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save():
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        (args.output/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:state.update(run(args.output))
    except BaseException:state.update(status='failed',error=traceback.format_exc());raise
    finally:save()
