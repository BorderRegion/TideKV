"""Two fixed actual parent/child pairs: native K/V exactness and complete pair cost."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback

import torch
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from kv_stage_v2_suite import SeededModel,noise_for,push
from kv_policy_v3_suite import inputs
from rob_dit_headroom_suite_03 import caches_digest
from long_state_stress import digest
from launch_facts import capture,digest_file
from probe_matrix_causal_wavefront_02 import call_input
from matrix_producer_boundary_63 import ProducerBoundaryPair

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
def read(p):return json.loads(p.read_text())
def write(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();add_model_arguments(parser)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();resolve_model_arguments(args)
    assert args.dit_runtime=='rtx5080-sage' and tuple(args.steps)==tuple(args.first_steps)==(1000,500)
    args.out.mkdir(exist_ok=False)
    state=dict(status='running_producer_boundary63',pid=os.getpid(),qualifications=[],warmups=[],event_witnesses=[],runs=[])
    stream=None;runner=None
    def progress(phase,**kw):
        state.update(phase=phase,**kw);write(args.out/'status.json',state);print(phase,kw,flush=True)
    try:
        p=read(D/'Matrix_Producer_Boundary_63_protocol.json');assert args.scene in p['scenes']
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=R/'src/Matrix-Game-4',text=True).strip()==p['matrix_commit']
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=R/'src/Matrix-Game-4',text=True).strip()
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        for n,h in p['research_source_sha256'].items():assert digest_file(D/n)==h,n
        for n,h in p['upstream_sha256'].items():assert digest_file(R/'src/Matrix-Game-4'/n)==h,n
        write(args.out/'protocol.json',p)
        ep=next(e for e in read(D/'kv_policy_v3_protocol.json')['episodes'] if e['scene']==args.scene and e['index']==8)
        dataset=R/'datasets/kv_policy_v3'/ep['id'];complete=read(dataset/'COMPLETE.json')
        assert digest_file(dataset/'chunks.jsonl')==complete['chunks_sha256']
        for n,h in complete['array_sha256'].items():assert digest_file(dataset/n)==h,n
        source=R/'runs/matrix_causal_wavefront_02'/args.scene
        captured=read(source/'capture.json')
        assert digest_file(source/'dependency_capture.pt')==p['capture_sha256'][args.scene]==captured['sha256']
        saved=torch.load(source/'dependency_capture.pt',map_location='cpu',weights_only=False)
        pre=saved['pre'];expected_full=captured['expected']
        write(args.out/'launch.json',capture(R,args.scene,args.out.name,dataset))
        progress('loading')
        base=ModelComponents(args);base.load();model=SeededModel(base,ep['model_seed'])
        stream=model.stream(profile=False);gen=base.gen;write(args.out/'model_config.json',base.config())
        rows,data=inputs(ep,True);noises=noise_for(stream,rows)
        for i in range(32):push(stream,data,rows,noises,i)
        torch.cuda.synchronize()
        calls={r:call_input(v['latent'],v['timestep'],v['control'],v['position'],saved['sink_rope_mode']) for r,v in saved['calls'].items()}
        del rows,data,noises
        gen.graphs.clear();gc.collect();torch.cuda.empty_cache()
        def restore():
            torch.cuda.synchronize()
            for dst,src in zip(stream.kv,pre['kv']):
                for k,v in src.items():
                    if isinstance(v,torch.Tensor):dst[k].copy_(v)
                    else:dst[k]=v
            for dst,src in zip(stream.xc,pre['cross']):
                for k,v in src.items():
                    if isinstance(v,torch.Tensor):dst[k].copy_(v)
                    else:dst[k]=v
            stream.context.copy_(pre['context'])
            for w in gen._windows.values():w.valid=False
            gen._plan_kv(stream.kv,calls['A']['position'],(1,15,27));torch.cuda.synchronize()
        def native(role):
            c=calls[role]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return gen(c['x'],c['t'],stream.context,c['y'],stream.kv,stream.xc,c['position'],
                           kv_only=c['kv_only'],sink_position=c['sink_position'])
        def proof(flow):
            torch.cuda.synchronize()
            return dict(flow=digest(flow.permute(0,2,1,3,4)),state=caches_digest(stream.kv,stream.xc,gen))
        progress('native_reference')
        restore();native('A');torch.cuda.synchronize()
        reference=dict(clean_k=stream.kv[20]['k'][:,-405:].cpu().clone(),
                       clean_v=stream.kv[20]['v'][:,-405:].cpu().clone(),
                       old_k=pre['kv'][20]['k'][:,-405:].clone(),old_v=pre['kv'][20]['v'][:,-405:].clone())
        value=native('B');assert proof(value)==expected_full
        path=args.out/'native_parent_KV.pt';torch.save(reference,path)
        write(args.out/'native_parent_KV.json',dict(path=str(path),sha256=digest_file(path),digests=digest(reference),
              independent_original_full_pair_exact=True,layer=20,position=saved['calls']['A']['position']))
        runner=ProducerBoundaryPair(gen,stream.kv,stream.xc)
        restore();value=runner.partial_serial_reference(calls);expected_partial=proof(value)
        old_reference=read(R/'runs/matrix_consumer_query_59_r1'/args.scene/'references.json')
        assert expected_partial==old_reference['partial'] and expected_full==old_reference['full']
        write(args.out/'references.json',dict(full=expected_full,partial=expected_partial,exact59_reuse=True))
        runner.observe(True)
        for mode in p['modes']:
            progress('qualifying',mode=mode)
            restore();value,origin,spans=runner.execute(calls,mode,record_events=True)
            actual=proof(value);partial=mode.endswith('skip_upper')
            write(args.out/(mode+'_raw_proof.json'),actual)
            assert actual==(expected_partial if partial else expected_full),('Pair/full-state mismatch',mode)
            row=dict(mode=mode,reference='partial' if partial else 'full',exact=True,
                events=[dict(role=r,group=g,begin_ms=origin.elapsed_time(b),end_ms=origin.elapsed_time(e)) for r,g,b,e in spans])
            raw={}
            if mode!='wavefront_full':
                assert torch.equal(runner.early,runner.observed_q)
                raw.update(early_query=runner.early.cpu(),actual_query=runner.observed_q.cpu())
                row['child_query_exact']=True
            if mode.startswith('producer_'):
                k,v=runner.producer.entry[3:5]
                assert torch.equal(k.cpu(),reference['clean_k']) and torch.equal(v.cpu(),reference['clean_v'])
                forbidden={c[n].untyped_storage()._cdata for c in stream.kv for n in ('k','v')}
                forbidden.update(t.untyped_storage()._cdata for t in runner.query.entry[:6])
                assert all(t.untyped_storage()._cdata not in forbidden for t in (k,v))
                raw.update(producer_k=k.cpu(),producer_v=v.cpu())
                storages={t.untyped_storage()._cdata:t.untyped_storage().nbytes() for t in runner.producer.entry[:6]}
                row.update(producer_KV_exact=True,producer_KV_owned=True,
                    producer_retained_entry_storage_bytes=sum(storages.values()),
                    producer_KV_bytes=k.numel()*k.element_size()+v.numel()*v.element_size(),
                    memory_scope='Explicit entry storages only; graph intermediates and allocator/pool overhead excluded.')
            if raw:
                path=args.out/(mode+'_witness.pt');torch.save(raw,path)
                row.update(raw_path=str(path),raw_sha256=digest_file(path),raw_digests=digest(raw))
            state['qualifications'].append(row);write(args.out/(mode+'_qualification.json'),row);write(args.out/'status.json',state)
        runner.observe(False)
        for mode in p['modes']:
            progress('warming',mode=mode);restore();value,_,_=runner.execute(calls,mode)
            assert proof(value)==(expected_partial if mode.endswith('skip_upper') else expected_full)
            state['warmups'].append(dict(mode=mode,exact=True));write(args.out/'status.json',state)
        frozen=runner.capture_counts()
        for mode in ('producer_query_full','producer_query_skip_upper'):
            progress('warm_dependency_witness',mode=mode);restore()
            value,origin,spans=runner.execute(calls,mode,record_events=True)
            assert proof(value)==(expected_partial if mode.endswith('skip_upper') else expected_full)
            assert frozen==runner.capture_counts()
            state['event_witnesses'].append(dict(mode=mode,exact=True,captures=list(frozen),
                events=[dict(role=r,group=g,begin_ms=origin.elapsed_time(b),end_ms=origin.elapsed_time(e)) for r,g,b,e in spans]))
            write(args.out/'status.json',state)
        rng=random.Random(p['randomization_seed'])
        for repeat in range(p['measured_repeats']):
            order=list(p['modes']);rng.shuffle(order)
            for mode in order:
                progress('measuring',mode=mode,repeat=repeat);restore();torch.cuda.reset_peak_memory_stats()
                root=torch.cuda.current_stream();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record(root);begin=time.perf_counter_ns();value,_,_=runner.execute(calls,mode)
                end.record(root);end.synchronize();wall=(time.perf_counter_ns()-begin)/1e6
                allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
                actual=proof(value);assert actual==(expected_partial if mode.endswith('skip_upper') else expected_full)
                assert frozen==runner.capture_counts(),'Capture inside timing'
                state['runs'].append(dict(mode=mode,repeat=repeat,wall_ms=wall,gpu_event_ms=start.elapsed_time(end),
                    peak_allocated=allocated,peak_reserved=reserved,exact=True,captures=list(frozen)))
                write(args.out/'status.json',state)
        for n,h in p['research_source_sha256'].items():assert digest_file(D/n)==h,n
        runner.clear();runner=None;stream.close();stream=None
        progress('done',status='completed_producer_boundary63',mode=None,repeat=None)
    except BaseException:
        progress('failed',status='failed_producer_boundary63',error=traceback.format_exc());raise
    finally:
        if stream:stream.close()


if __name__=='__main__':main()
