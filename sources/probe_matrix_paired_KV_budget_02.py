"""Actual native feedback and locally matched KV-maintenance budgets."""
import ast
import copy
import datetime
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import traceback

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
B=R/'runs/matrix_paired_KV_budget_02'
PROTOCOL=D/'Matrix_Paired_KV_Budget_Protocol_02.json'


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
    from launch_facts import digest_file
    return digest_file(path)
def write(path,value):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def prove_observer_AST(push,source):
    original=ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(push))))
    modified=ast.parse(source);removed=0
    class Remove(ast.NodeTransformer):
        def visit_Expr(self,node):
            nonlocal removed
            value=node.value
            if isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='__natural_feedback_callback__':
                removed+=1;return None
            return node
    stripped=Remove().visit(copy.deepcopy(modified))
    assert removed==1 and ast.dump(stripped,include_attributes=False)==ast.dump(original,include_attributes=False)
    return dict(inserted_read_only_callback_count=1,original_AST_exact_after_callback_removal=True)


def CPU_checks():
    import random
    import torch
    from matrix_paired_KV_budget_01 import PairedKVBudget
    tests=0
    for seed in range(64):
        rng=random.Random(seed)
        series=[rng.random() for _ in range(65)]
        for policy in PairedKVBudget.policies:
            c=PairedKVBudget(policy)
            for chunk in range(32,97):
                c.decide(chunk,residual=None if chunk%2 else series[chunk-32],input_motion=float((chunk+seed)%7))
            final=c.finish();actual=final['actual20_chunks']
            assert len(actual)==(0 if policy=='full30' else 16)
            if policy!='full30':
                for first in range(34,95,4):assert (first in actual)!=(first+2 in actual)
            tests+=1
    for bad in [float('nan'),-1.,None]:
        try:PairedKVBudget('verified_residual').decide(32,residual=bad,input_motion=0.)
        except ValueError:tests+=1
        else:raise AssertionError('Invalid residual accepted')
    try:PairedKVBudget('random').decide(34,residual=1.,input_motion=0.)
    except ValueError:tests+=1
    else:raise AssertionError('Future sequence admitted')
    actual_steps=[float(value) for value in (torch.tensor(1000.),torch.tensor(833.3333129882812))]
    assert json.loads(json.dumps(dict(actual_runtime_steps=actual_steps)))['actual_runtime_steps']==actual_steps
    tests+=1
    from matrix_natural_feedback_01 import observed_push
    from matrix_game.inference.rtx5090.stream import FastStream
    unused,source=observed_push(FastStream.push,lambda *args:None)
    proof=prove_observer_AST(FastStream.push,source)
    result=dict(status='passed_paired_budget_and_native_AST_checks',sequence_cases=384,
                total_cases=tests,source_sha256=sha(__file__),controller_sha256=sha(D/'matrix_paired_KV_budget_01.py'),**proof)
    write(D/'Matrix_Paired_KV_Budget_CPU_Checks_02.json',result)
    print(json.dumps(result),flush=True)


def worker():
    import argparse
    from types import MethodType
    import time
    import numpy as np
    import torch
    from matrix_game.scenes import add_model_arguments,resolve_model_arguments
    from matrix_game.inference.loader import ModelComponents
    from kv_stage_v2_suite import SeededModel,noise_for,push
    from kv_policy_v3_suite import inputs
    from encoder_fork import encoder_state,decoder_state
    from long_state_stress import digest
    from archive_research_sources_01 import archive_loaded_sources
    from matrix_cow_canonical_v_01 import semantic_state
    from matrix_verification_kv_reference_01 import SerialKVReference
    from matrix_natural_feedback_01 import observed_push
    from matrix_paired_KV_budget_01 import PairedKVBudget
    from nvml_resource_sampler_01 import Sampler
    parser=argparse.ArgumentParser();add_model_arguments(parser)
    parser.add_argument('--episode',type=int,required=True);parser.add_argument('--policy',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();resolve_model_arguments(args);args.out.mkdir(exist_ok=False)
    state=dict(status='running_paired_KV_budget',pid=os.getpid(),started_utc=now(),scene=args.scene,
               episode=args.episode,policy=args.policy,performance_result=False,goal_complete=False)
    sampler=stream=None
    def progress(phase,**kw):
        state.update(phase=phase,**kw);write(args.out/'status.json',state);print(phase,kw,flush=True)
    try:
        assert args.episode in (8,9) and args.scene in ('racing','ancient-egypt')
        assert args.policy in PairedKVBudget.policies and (args.episode==9 or args.policy=='full30')
        assert args.dit_runtime=='rtx5080-sage' and tuple(args.steps)==tuple(args.first_steps)==(1000,500)
        npth=D/'Matrix_Native_Refinement_Protocol_03.json';native_p=read(npth)
        for name,digest_value in native_p['research_source_sha256'].items():assert sha(D/name)==digest_value
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=R/'src/Matrix-Game-4',text=True).strip()==native_p['matrix_commit']
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=R/'src/Matrix-Game-4',text=True).strip()
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        state['loaded_source_sha256']=archive_loaded_sources(args.out/'loaded_sources')
        write(args.out/'protocol.json',dict(sha256=sha(PROTOCOL),protocol=read(PROTOCOL)))
        ep=next(e for e in read(D/'kv_policy_v3_protocol.json')['episodes'] if e['scene']==args.scene and e['index']==args.episode)
        dataset=R/'datasets/kv_policy_v3'/ep['id'];complete=read(dataset/'COMPLETE.json')
        assert sha(dataset/'chunks.jsonl')==complete['chunks_sha256']
        for name,digest_value in complete['array_sha256'].items():assert sha(dataset/name)==digest_value
        progress('loading_native_warm32')
        model=ModelComponents(args);model.load();stream=SeededModel(model,ep['model_seed']).stream(profile=False)
        targets=tuple(stream.steps);assert list(targets)==native_p['runtime_steps']
        rows,data=inputs(ep,True);noise=noise_for(stream,rows)
        outputs=[]
        def output_row(chunk):return dict(index=chunk.index,latent=digest(chunk.latent),rgb=digest(chunk.rgb))
        for i in range(32):outputs.append(output_row(push(stream,data,rows,noise,i)))
        def full_state():
            torch.cuda.synchronize()
            value=semantic_state(stream.kv,stream.xc,[model.gen._windows[id(c['k'])] for c in stream.kv],model.gen._text,canonical=False)
            value['text_derived']=value.pop('text')
            value.update(digest(dict(encoder=encoder_state(stream.vae),decoder=decoder_state(stream.vae),
                initial_rng=stream.initial_rng.get_state(),racing_rng=stream.racing_rng.get_state(),renoise_rng=stream.renoise_rng.get_state(),
                index=stream.index,frame=stream.frame,sink_offset=stream.sink_offset,max_latents=stream.max_latents,context=stream.context)))
            return value
        states={'before_32':full_state()}
        controller=PairedKVBudget(args.policy)
        observer=dict(chunk=None,steps=0,first=None,selected=None,residual=None,observed_ns=None)
        raw_samples=[];latents=[];rgb=None
        def callback(s,chunk,step,pred):
            assert chunk==observer['chunk'] and step==observer['steps'] and s is stream
            sample=pred[:,:,::4,::4,::4].float().contiguous().clone()
            if step==0:observer['first']=sample
            else:
                assert step==1 and observer['first'] is not None
                observer['residual']=float(((sample-observer['first']).square().mean().sqrt()/(observer['first'].square().mean().sqrt()+1e-6)).item())
            observer['selected']=sample;observer['steps']+=1;observer['observed_ns']=time.monotonic_ns()
        original_push=stream.push
        patched,source=observed_push(type(stream).push,callback)
        write(args.out/'native_AST_proof.json',prove_observer_AST(type(stream).push,source))
        (args.out/'observed_native_push.py').write_text(source+'\n')
        stream.push=MethodType(patched,stream)
        reference=SerialKVReference(stream,model.gen,'paired_budget')
        sampler=Sampler(.1);sampler.start()
        with reference.install():
            inner=stream._forward
            def controlled(latent,timestep,control,position,kv_only=False):
                if not kv_only:return inner(latent,timestep,control,position,kv_only=False)
                i=stream.index
                assert observer['chunk']==i and observer['steps']==(2 if i%2==0 else 1)
                decision=controller.decide(i,residual=observer['residual'],input_motion=observer['input_motion'])
                decision.update(verification_observed_ns=observer['observed_ns'],decision_ns=time.monotonic_ns(),
                                input_motion_observed_ns=observer['motion_observed_ns'],input_watermark=4*i,
                                actual_generation_steps=observer['steps'],own_history=True)
                assert decision['verification_observed_ns']<=decision['decision_ns']
                reference.decision=dict(chunk=i,depth=decision['depth'],policy=args.policy,decision_ns=decision['decision_ns'])
                decision['clean_dispatch_ns']=time.monotonic_ns()
                return inner(latent,timestep,control,position,kv_only=True)
            stream._forward=controlled
            try:
                for i in range(32,97):
                    if i in (33,52):states[f'before_{i}']=full_state()
                    current_input=data[i][-1,:,::16,::16].float().contiguous().clone()
                    previous_input=data[i-1][-1,:,::16,::16].float().contiguous().clone()
                    motion=float((current_input-previous_input).square().mean().sqrt())
                    observer.update(chunk=i,steps=0,first=None,selected=None,residual=None,observed_ns=None,
                                    input_motion=motion,motion_observed_ns=time.monotonic_ns())
                    stream.steps=targets[:(2 if i%2==0 else 1)]
                    chunk=push(stream,data,rows,noise,i);stream.steps=list(targets)
                    assert chunk.index==i and chunk.frame_end==4*i and chunk.denoising_steps==observer['steps']
                    torch.cuda.synchronize()
                    selected=chunk.latent[:,:,::4,::4,::4].float().contiguous().cpu()
                    assert torch.equal(selected,observer['selected'].cpu())
                    raw_samples.append(dict(chunk=i,first=observer['first'].cpu(),selected=selected,
                                            input_current=current_input,input_previous=previous_input))
                    latents.append(chunk.latent.detach().cpu().contiguous());outputs.append(output_row(chunk))
                    if args.episode==9:
                        if rgb is None:rgb=np.lib.format.open_memmap(args.out/'postwarm_RGB.npy',mode='w+',dtype=np.uint8,shape=(260,480,864,3))
                        rgb[4*(i-32):4*(i-31)]=chunk.rgb.numpy()
                    if i in (32,33,52):states[f'after_{i}']=full_state()
                    progress('paired_budget_generation',chunk=i,actual20_so_far=sum(row['depth']==20 for row in controller.records))
            finally:stream._forward=inner
        stream.push=original_push
        states['final']=full_state();final_budget=controller.finish()
        assert [x['depth'] for x in reference.records]==[x['depth'] for x in controller.records]
        assert len(outputs)==97 and len(controller.records)==65
        for offset,value in enumerate(latents):assert digest(value)==outputs[32+offset]['latent']
        if rgb is not None:
            rgb.flush()
            for offset in range(65):assert digest(torch.from_numpy(rgb[4*offset:4*(offset+1)]))==outputs[32+offset]['rgb']
        if args.episode==8:
            ref=R/'runs/matrix_native_refinement_03'/f'{args.scene}_alternate_native'
            assert outputs==read(ref/'outputs.json') and states==read(ref/'states.json')
        elif args.policy!='full30':
            ref=B/f'{args.scene}_e09_full30';rs=read(ref/'status.json');assert rs['status']=='completed_paired_KV_budget'
            first=min(final_budget['actual20_chunks']);assert outputs[:first+1]==read(ref/'outputs.json')[:first+1]
            for key in ('before_32','after_32','before_33','after_33'):assert states[key]==read(ref/'states.json')[key]
        samples=sampler.finish();sampler=None
        for name,value in dict(outputs=outputs,states=states,decisions=controller.records,actual_KV_records=reference.records,samples=samples).items():
            write(args.out/(name+'.json'),value);state[name+'_sha256']=sha(args.out/(name+'.json'))
        torch.save(torch.stack(latents),args.out/'postwarm_latents.pt');torch.save(raw_samples,args.out/'signal_raw_samples.pt')
        state.update(postwarm_latents_sha256=sha(args.out/'postwarm_latents.pt'),signal_raw_samples_sha256=sha(args.out/'signal_raw_samples.pt'),
                     postwarm_RGB_sha256=None if rgb is None else sha(args.out/'postwarm_RGB.npy'),budget=final_budget,
                     actual_runtime_steps=[float(value) for value in targets],peak_sampled_board_bytes=max(x['used_bytes'] for x in samples),
                     null_native_output_and_saved_state_exact=args.episode==8,ordinary_serial_KV=True)
        stream.close();stream=None
        for name,digest_value in native_p['research_source_sha256'].items():assert sha(D/name)==digest_value
        progress('done',status='completed_paired_KV_budget',ended_utc=now(),protocol_sha256=sha(PROTOCOL),source_sha256=sha(__file__))
    except BaseException:
        # Write from the last JSON-safe snapshot even if a later state value
        # caused serialization failure; preserve that last safe snapshot.
        error=traceback.format_exc()
        safe=read(args.out/'status.json') if (args.out/'status.json').exists() else dict(pid=os.getpid())
        write(args.out/'status_before_failure.json',safe)
        safe.update(status='failed_paired_KV_budget',error=error,ended_utc=now())
        write(args.out/'status.json',safe);write(args.out/'failure.json',safe)
        raise
    finally:
        if sampler is not None:write(args.out/'samples_on_failure.json',sampler.finish())
        if stream is not None:stream.close()


def controller():
    from launch_facts import capture
    B.mkdir(exist_ok=False)
    state=dict(status='running_paired_KV_budget_batch',pid=os.getpid(),started_utc=now(),jobs=[],active=None,
               new_GPU_workers=13,reused_terminal_serialization_failure=1,new_download_bytes=0,performance_result=False,monitor_interval_seconds=1800)
    write(B/'controller_status.json',state)
    try:
        p=read(PROTOCOL);checks=read(D/'Matrix_Paired_KV_Budget_CPU_Checks_02.json')
        assert checks['status']=='passed_paired_budget_and_native_AST_checks'
        assert checks['source_sha256']==sha(__file__) and checks['controller_sha256']==sha(D/'matrix_paired_KV_budget_01.py')
        frozen={name:sha(D/name) for name in [Path(__file__).name,PROTOCOL.name,'matrix_paired_KV_budget_01.py',
                    'matrix_natural_feedback_01.py','matrix_verification_kv_reference_01.py','Matrix_Native_Refinement_Protocol_03.json',
                    'Matrix_Paired_KV_Budget_Recovery_01.json']}
        write(B/'source_sha256.json',frozen);(B/'source').mkdir()
        for name in frozen:shutil.copy2(D/name,B/'source'/name)
        jobs=[(scene,8,'full30') for scene in p['scenes']]+[(scene,9,'full30') for scene in p['scenes']]+[(scene,9,policy) for policy in p['policies'] for scene in p['scenes']]
        assert len(jobs)==14
        recovery=read(D/'Matrix_Paired_KV_Budget_Recovery_01.json')
        assert recovery['status']=='CPU_verified_recovery_of_completed_null_outputs'
        reused=recovery['reused_job'];state['jobs'].append(reused)
        jobs=[job for job in jobs if job!=('racing',8,'full30')]
        assert len(jobs)==13
        write(B/'controller_status.json',state)
        for scene,episode,policy in jobs:
            assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            label=f'{scene}_e{episode:02}_{policy}'
            ep=next(e for e in read(D/'kv_policy_v3_protocol.json')['episodes'] if e['scene']==scene and e['index']==episode)
            facts=capture(R,scene,'paired_KV_budget_'+label,R/'datasets/kv_policy_v3'/ep['id'])
            out=B/label;cmd=[sys.executable,str(Path(__file__).resolve()),'--worker','--episode',str(episode),'--policy',policy,
                 '--resources',str(R/'resources'),'--scene',scene,'--preset','rtx5080-sage','--steps','1000,500','--first-steps','1000,500','--out',str(out)]
            facts.update(argv=cmd,protocol_sha256=sha(PROTOCOL),source_sha256=frozen)
            write(B/(label+'_launch.json'),facts)
            with (B/(label+'.log')).open('x') as log:
                child=subprocess.Popen(cmd,cwd=D,stdout=log,stderr=subprocess.STDOUT)
                state.update(active=label,child_pid=child.pid,child_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().split()[21])
                write(B/'controller_status.json',state);rc=child.wait()
            assert rc==0,(label,rc)
            result=read(out/'status.json');assert result['status']=='completed_paired_KV_budget'
            assert result['budget']['actual20_count']==(0 if policy=='full30' else 16)
            assert all(sha(D/name)==digest for name,digest in frozen.items())
            assert sha(facts['checkpoint_path'])==facts['checkpoint_hash']
            state['jobs'].append(dict(scene=scene,episode=episode,policy=policy,root=str(out),status_sha256=sha(out/'status.json')))
            state.update(active=None,child_pid=None,child_start_ticks=None);write(B/'controller_status.json',state)
        state.update(status='completed_paired_KV_budget_batch',ended_utc=now());write(B/'controller_status.json',state);print(json.dumps(state),flush=True)
    except BaseException:
        state.update(status='failed_paired_KV_budget_batch',error=traceback.format_exc(),ended_utc=now());write(B/'controller_status.json',state);raise


if __name__=='__main__':
    if '--worker' in sys.argv:
        sys.argv.remove('--worker')
        import torch
        with torch.no_grad():worker()
    elif '--CPU-checks' in sys.argv:CPU_checks()
    else:controller()
