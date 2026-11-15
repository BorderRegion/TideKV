"""Bounded exact continuation and cost qualification for a real child query."""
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
from matrix_consumer_query_59_r1 import ConsumerQueryPair,AST_PROOF

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
def read(p):return json.loads(p.read_text())
def write(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();add_model_arguments(parser)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();resolve_model_arguments(args)
    assert args.dit_runtime=='rtx5080-sage' and tuple(args.steps)==(1000,500)
    args.out.mkdir(exist_ok=False)
    state=dict(status='running',pid=os.getpid(),scene=args.scene,qualifications=[],warmups=[],runs=[])
    def progress(phase,**kw):
        state.update(phase=phase,**kw);write(args.out/'status.json',state);print(phase,flush=True)
    try:
        p=read(D/'Matrix_Consumer_Query_59_r1_protocol.json')
        assert args.scene in p['scenes']
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=R/'src/Matrix-Game-4',text=True).strip()==p['matrix_commit']
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=R/'src/Matrix-Game-4',text=True).strip()
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        for n,h in p['research_source_sha256'].items():assert digest_file(D/n)==h
        for rel,h in p['upstream_sha256'].items():assert digest_file(R/'src/Matrix-Game-4'/rel)==h
        write(args.out/'protocol.json',p)
        ep=next(x for x in read(D/'kv_policy_v3_protocol.json')['episodes'] if x['scene']==args.scene and x['index']==8)
        dataset=R/'datasets/kv_policy_v3'/ep['id'];complete=read(dataset/'COMPLETE.json')
        assert digest_file(dataset/'chunks.jsonl')==complete['chunks_sha256']
        for n,h in complete['array_sha256'].items():assert digest_file(dataset/n)==h
        write(args.out/'launch.json',capture(R,args.scene,args.out.name,dataset))
        parent=R/'runs/matrix_causal_wavefront_02'/args.scene
        captured=read(parent/'capture.json')
        assert digest_file(parent/'dependency_capture.pt')==p['capture_sha256'][args.scene]==captured['sha256']
        saved=torch.load(parent/'dependency_capture.pt',map_location='cpu',weights_only=False)
        pre=saved['pre'];expected_full=captured['expected']
        progress('loading')
        base=ModelComponents(args);base.load();model=SeededModel(base,ep['model_seed'])
        write(args.out/'model_config.json',base.config())
        stream=model.stream(profile=False);rows,data=inputs(ep,True);noises=noise_for(stream,rows)
        for i in range(32):push(stream,data,rows,noises,i)
        torch.cuda.synchronize();gen=base.gen
        calls={r:call_input(v['latent'],v['timestep'],v['control'],v['position'],saved['sink_rope_mode']) for r,v in saved['calls'].items()}
        assert calls['B']['position']>calls['A']['position']
        del data,noises,rows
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
            gen._plan_kv(stream.kv,calls['A']['position'],(1,15,27))
            torch.cuda.synchronize()

        runner=ConsumerQueryPair(gen,stream.kv,stream.xc)
        def proof(value):
            torch.cuda.synchronize()
            return dict(flow=digest(value.permute(0,2,1,3,4)),state=caches_digest(stream.kv,stream.xc,gen))
        restore();partial=runner.partial_serial_reference(calls);expected_partial=proof(partial)
        assert expected_partial!=expected_full
        write(args.out/'references.json',dict(full=expected_full,partial=expected_partial,
            scope='Full reference reused from exact original pair; partial is separately generated serial prefix20/full-child. No human Q or full-video conclusion.'))
        modes=p['modes'];runner.observe(True)
        for mode in modes:
            progress('qualifying',active_mode=mode)
            restore();value,origin,spans=runner.execute(calls,mode,record_events=True)
            actual=proof(value);reference=expected_partial if mode=='query_skip_upper' else expected_full
            write(args.out/(mode+'_raw_qualification_proof.json'),actual)
            assert actual==reference,('Pair output/full state mismatch',mode)
            row=dict(mode=mode,reference='partial' if mode=='query_skip_upper' else 'full',exact=True,
                rows=[dict(role=r,group=g,begin_ms=origin.elapsed_time(b),end_ms=origin.elapsed_time(e)) for r,g,b,e in spans])
            if mode.startswith('query_'):
                assert torch.equal(runner.early,runner.observed_q),'Early query differs from actual original block query'
                assert all(runner.query.entry[j].data_ptr()!=c[k].data_ptr() for j in (3,4) for c in stream.kv for k in ('k','v'))
                tensors=dict(early=runner.early.cpu(),actual=runner.observed_q.cpu())
                path=args.out/(mode+'_queries.pt');torch.save(tensors,path)
                row.update(query_exact=True,query_digest=digest(runner.early),raw_query_path=str(path),raw_query_sha256=digest_file(path))
            write(args.out/(mode+'_qualification.json'),dict(**row,proof=actual))
            state['qualifications'].append(row);write(args.out/'status.json',state)
        # Qualification callback is removed and its affected graph recaptured
        # before timing. Timed queries still pay their own actual prefix work.
        runner.observe(False)
        for mode in modes:
            progress('warming_uninstrumented',active_mode=mode)
            restore();value,_,_=runner.execute(calls,mode)
            assert proof(value)==(expected_partial if mode=='query_skip_upper' else expected_full)
            state['warmups'].append(dict(mode=mode,exact=True));write(args.out/'status.json',state)
        frozen=(runner.captures(),runner.query.captures)
        rng=random.Random(p['randomization_seed'])
        for repeat in range(p['measured_repeats']):
            order=list(modes);rng.shuffle(order)
            for mode in order:
                progress('measuring',active_mode=mode,active_repeat=repeat)
                restore();torch.cuda.reset_peak_memory_stats()
                root=torch.cuda.current_stream();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record(root);begin=time.perf_counter_ns()
                value,_,_=runner.execute(calls,mode)
                end.record(root);end.synchronize();wall=(time.perf_counter_ns()-begin)/1e6
                peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
                actual=proof(value);assert actual==(expected_partial if mode=='query_skip_upper' else expected_full)
                assert frozen==(runner.captures(),runner.query.captures),'New timed graph capture'
                state['runs'].append(dict(repeat=repeat,mode=mode,wall_ms=wall,gpu_event_ms=start.elapsed_time(end),
                    peak_allocated=peak,peak_reserved=reserved,exact=True,reference='partial' if mode=='query_skip_upper' else 'full',
                    proof_sha256=__import__('hashlib').sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest(),captures=list(frozen)))
                write(args.out/'status.json',state)
        write(args.out/'AST_proof.json',dict(AST_PROOF,runtime_hook_names=sorted(runner.runtime_hooks)))
        assert len(state['runs'])==len(modes)*p['measured_repeats']
        for n,h in p['research_source_sha256'].items():assert digest_file(D/n)==h
        runner.clear();stream.close()
        progress('done',status='completed_consumer_query59',active_mode=None,active_repeat=None)
    except BaseException:
        progress('failed',status='failed_consumer_query59',error=traceback.format_exc());raise


if __name__=='__main__':main()
