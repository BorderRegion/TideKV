"""Frozen fixed-parent, recorded-condition counterfactuals; no online policy."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np
import torch

from matrix_game.scenes import add_model_arguments, resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from kv_stage_v2_suite import SeededModel, noise_for, push
from kv_policy_v3_suite import inputs
from long_state_stress import digest
from launch_facts import capture, digest_file
from probe_matrix_causal_wavefront_02 import call_input
from matrix_consumer_query_59_r1 import ConsumerQueryPair
from matrix_consumer_value_61 import FullFork, QueryWitness, serial_partial_clean, state_digest

R=Path('/home/ws/work/kv_video_exp'); D=R/'research'


def read(p): return json.loads(p.read_text())
def write(p,x):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');temp.replace(p)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();add_model_arguments(parser)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();resolve_model_arguments(args)
    assert args.dit_runtime=='rtx5080-sage' and tuple(args.steps)==tuple(args.first_steps)==(1000,500)
    args.out.mkdir(exist_ok=False)
    state=dict(status='running_consumer_value61',pid=os.getpid(),cases=[],anchors=[])
    stream=None;runner=None
    def progress(phase,**kw):
        state.update(phase=phase,**kw);write(args.out/'status.json',state);print(phase,kw,flush=True)
    try:
        p=read(D/'Matrix_Consumer_Value_61_protocol.json')
        assert args.scene in p['scenes']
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
        write(args.out/'launch.json',capture(R,args.scene,args.out.name,dataset))
        progress('loading')
        base=ModelComponents(args);base.load();gen=base.gen
        write(args.out/'model_config.json',base.config())
        rows,data=inputs(ep,True)
        for anchor in p['parent_chunks']:
            progress('native_prefix',anchor=anchor)
            folder=args.out/f'parent_{anchor:03}';folder.mkdir()
            stream=SeededModel(base,ep['model_seed']).stream(profile=False)
            noises=noise_for(stream,rows);original=stream._forward;parent={}
            def defer(latent,timestep,control,position,kv_only=False):
                if kv_only and stream.index==anchor:
                    assert not parent and control is None
                    parent.update(latent=latent.clone(),timestep=timestep.clone(),control=None,position=position)
                    return None
                return original(latent,timestep,control,position,kv_only=kv_only)
            stream._forward=defer
            for i in range(anchor+1):push(stream,data,rows,noises,i)
            torch.cuda.synchronize();stream._forward=original
            assert parent and stream.index==anchor+1 and stream.frame==4*anchor+1
            assert len(stream.steps)==2
            fork=FullFork(stream,gen)
            write(folder/'fork_proof.json',dict(state=fork.expected,host_snapshot_bytes=fork.tree.bytes,
                parent_call=digest(parent),prefix_blocks=anchor+1,scope='Complete synchronized host fork outside every performance claim.'))
            runner=ConsumerQueryPair(gen,stream.kv,stream.xc);runner.observe(True)
            previous=data[anchor][-1,:,::16,::16].float()
            for shift in p['successor_source_shifts']:
                source_start=anchor+1+shift;case=folder/f'source_{source_start:03}';case.mkdir()
                sample=data[source_start][-1,:,::16,::16].float()
                features=dict(input_delta=float((sample-previous).square().mean().sqrt()),
                              input_rms=float(sample.square().mean().sqrt()),
                              parent_only_constant=0.0)
                case_state=dict(anchor=anchor,source_start=source_start,source_shift=shift,
                    features=features,modes=[],complete=False)
                write(case/'case.json',case_state)
                refs={};witnesses={}
                for mode in p['modes']:
                    progress('counterfactual',anchor=anchor,source_start=source_start,mode=mode)
                    out=case/mode;out.mkdir();fork.restore()
                    qmode=mode.startswith('query_')
                    if mode=='native_full':original(parent['latent'],parent['timestep'],None,parent['position'],kv_only=True)
                    if mode=='native_partial':serial_partial_clean(stream,gen,parent)
                    witness=QueryWitness(runner,parent['position']) if qmode else None
                    if witness:witness.install()
                    pending=qmode;forward_rows=[]
                    def forwarded(latent,timestep,control,position,kv_only=False):
                        nonlocal pending
                        forward_rows.append(dict(chunk=stream.index,timestep=float(timestep),kv_only=kv_only))
                        if pending:
                            assert stream.index==anchor+1 and not kv_only
                            calls={'A':call_input(parent['latent'],parent['timestep'],None,parent['position'],stream.sink_rope_mode),
                                   'B':call_input(latent,timestep,control,position,stream.sink_rope_mode)}
                            value,_,_=runner.execute(calls,mode)
                            torch.cuda.synchronize()
                            assert torch.equal(runner.early,runner.observed_q),'Current early query differs from actual query'
                            witness.record['query_exact']=True
                            witness.record['complete_query_digest']=digest(runner.early)
                            pending=False
                            return value.permute(0,2,1,3,4)
                        return original(latent,timestep,control,position,kv_only=kv_only)
                    stream._forward=forwarded
                    output_rows=[];latents=[];rgb=None;after_child=None
                    try:
                        if not qmode:
                            rgb=np.lib.format.open_memmap(out/'RGB.npy',mode='w+',dtype=np.uint8,
                                shape=(4*p['horizon_blocks'],480,864,3))
                        for offset in range(p['horizon_blocks']):
                            index=anchor+1+offset;source=source_start+offset
                            chunk=stream.push(data[source],frame_start=stream.frame,initial_noise=noises[index],on_rgb=lambda _:None)
                            assert chunk.index==index and chunk.denoising_steps==2
                            torch.cuda.synchronize()
                            output_rows.append(dict(chunk=index,source_chunk=source,latent=digest(chunk.latent),rgb=digest(chunk.rgb)))
                            if not qmode:
                                latents.append(chunk.latent.cpu().clone());rgb[4*offset:4*(offset+1)]=chunk.rgb.numpy()
                            if offset==0:after_child=state_digest(stream,gen)
                        assert not pending and len(forward_rows)==3*p['horizon_blocks']
                        expected_steps=[float(x) for x in stream.steps]+[0.0]
                        for offset in range(p['horizon_blocks']):
                            rr=forward_rows[3*offset:3*offset+3]
                            assert [x['timestep'] for x in rr]==expected_steps and [x['kv_only'] for x in rr]==[False,False,True]
                        end_state=state_digest(stream,gen)
                        proof=dict(outputs=output_rows,after_first_child=after_child,final=end_state,forward_rows=forward_rows)
                        write(out/'proof.json',proof)
                        if not qmode:
                            rgb.flush();del rgb;rgb=None
                            torch.save(torch.stack(latents),out/'latents.pt')
                            raw=dict(RGB=dict(path=str(out/'RGB.npy'),sha256=digest_file(out/'RGB.npy')),
                                     latents=dict(path=str(out/'latents.pt'),sha256=digest_file(out/'latents.pt')))
                            write(out/'artifacts.json',raw);refs[mode]=proof
                        else:
                            reference='native_full' if mode=='query_full' else 'native_partial'
                            assert proof==refs[reference],('Full continuation/reference mismatch',mode)
                            torch.save(witness.raw,out/'query_samples.pt')
                            witness.record.update(raw_sha256=digest_file(out/'query_samples.pt'),reference=reference,full_continuation_exact=True)
                            write(out/'query.json',witness.record);witnesses[mode]=witness.raw
                        row=dict(mode=mode,complete=True,proof_sha256=digest_file(out/'proof.json'),
                                 reference_exact=True if qmode else None)
                        case_state['modes'].append(row);write(case/'case.json',case_state)
                    finally:
                        stream._forward=original
                        if witness:witness.close()
                    del latents
                assert torch.equal(witnesses['query_full']['query'],witnesses['query_skip_upper']['query'])
                assert torch.equal(witnesses['query_full']['keys'],witnesses['query_skip_upper']['keys'])
                assert witnesses['query_full']['score']==witnesses['query_skip_upper']['score']
                case_state.update(complete=True,query_inputs_equal_across_interventions=True,
                    query_score=witnesses['query_full']['score'])
                write(case/'case.json',case_state);state['cases'].append(dict(path=str(case),**case_state))
                write(args.out/'status.json',state)
                del refs,witnesses
            state['anchors'].append(dict(parent=anchor,restores=fork.restores,host_snapshot_bytes=fork.tree.bytes))
            write(args.out/'status.json',state)
            runner.clear();runner=None;stream.close();stream=None
            del fork,parent,noises;gc.collect();torch.cuda.empty_cache()
        for n,h in p['research_source_sha256'].items():assert digest_file(D/n)==h,n
        progress('done',status='completed_consumer_value61',mode=None,source_start=None)
    except BaseException:
        progress('failed',status='failed_consumer_value61',error=traceback.format_exc());raise
    finally:
        if stream:stream.close()


if __name__=='__main__':main()
