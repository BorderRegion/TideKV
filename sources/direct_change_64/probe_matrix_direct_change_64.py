"""Recreate compatible61 forks, collect direct-change evidence at first child only."""
import argparse,gc,json,os,subprocess,traceback
from pathlib import Path
import torch
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from kv_stage_v2_suite import SeededModel,noise_for,push
from kv_policy_v3_suite import inputs
from long_state_stress import digest
from launch_facts import capture,digest_file
from probe_matrix_causal_wavefront_02 import call_input
from matrix_consumer_value_61 import FullFork,state_digest,SAMPLE_POSITIONS
from matrix_producer_boundary_63 import ProducerBoundaryPair
from matrix_direct_change_64 import ChangeWitness

R=Path('/home/ws/work/kv_video_exp');D=R/'research';OLD=R/'runs/matrix_consumer_value_61'
def read(p):return json.loads(p.read_text())
def write(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();add_model_arguments(parser)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();resolve_model_arguments(args)
    assert args.dit_runtime=='rtx5080-sage' and tuple(args.steps)==tuple(args.first_steps)==(1000,500)
    args.out.mkdir(exist_ok=False);stream=None;runner=None
    state=dict(status='running_direct_change64',pid=os.getpid(),cases=[],anchors=[])
    def progress(phase,**kw):
        state.update(phase=phase,**kw);write(args.out/'status.json',state);print(phase,kw,flush=True)
    try:
        p=read(D/'Matrix_Direct_Change_64_protocol.json');assert args.scene in p['scenes']
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=R/'src/Matrix-Game-4',text=True).strip()==p['matrix_commit']
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=R/'src/Matrix-Game-4',text=True).strip()
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        for n,h in p['research_source_sha256'].items():assert digest_file(D/n)==h,n
        for n,h in p['upstream_sha256'].items():assert digest_file(R/'src/Matrix-Game-4'/n)==h,n
        for name,h in p['prior_report_sha256'].items():assert digest_file(R/name)==h,name
        write(args.out/'protocol.json',p)
        ep=next(e for e in read(D/'kv_policy_v3_protocol.json')['episodes'] if e['scene']==args.scene and e['index']==8)
        dataset=R/'datasets/kv_policy_v3'/ep['id'];complete=read(dataset/'COMPLETE.json')
        assert digest_file(dataset/'chunks.jsonl')==complete['chunks_sha256']
        for n,h in complete['array_sha256'].items():assert digest_file(dataset/n)==h,n
        write(args.out/'launch.json',capture(R,args.scene,args.out.name,dataset))
        progress('loading');base=ModelComponents(args);base.load();gen=base.gen
        write(args.out/'model_config.json',base.config());rows,data=inputs(ep,True)
        for anchor in p['parent_chunks']:
            progress('native_prefix',anchor=anchor)
            folder=args.out/f'parent_{anchor:03}';folder.mkdir();old_parent=OLD/args.scene/folder.name
            stream=SeededModel(base,ep['model_seed']).stream(profile=False)
            noises=noise_for(stream,rows);original=stream._forward;parent={}
            def defer(latent,timestep,control,position,kv_only=False):
                if kv_only and stream.index==anchor:
                    assert not parent and control is None
                    parent.update(latent=latent.clone(),timestep=timestep.clone(),control=None,position=position);return None
                return original(latent,timestep,control,position,kv_only=kv_only)
            stream._forward=defer
            for i in range(anchor+1):push(stream,data,rows,noises,i)
            torch.cuda.synchronize();stream._forward=original
            assert parent and stream.index==anchor+1 and stream.frame==4*anchor+1 and len(stream.steps)==2
            fork=FullFork(stream,gen);previous=read(old_parent/'fork_proof.json')
            fork_proof=dict(state=fork.expected,parent_call=digest(parent),prefix_blocks=anchor+1)
            write(folder/'fork_proof.json',fork_proof)
            assert fork.expected==previous['state'],'Full pre-parent fork differs from61'
            assert fork_proof['parent_call']==previous['parent_call'],'Deferred parent call differs from61'
            progress('compatible_parent',anchor=anchor)
            original(parent['latent'],parent['timestep'],None,parent['position'],kv_only=True)
            torch.cuda.synchronize()
            native=dict(clean_k=stream.kv[20]['k'][:,-405:].cpu().clone(),clean_v=stream.kv[20]['v'][:,-405:].cpu().clone())
            native_path=folder/'native_parent_KV.pt';torch.save(native,native_path)
            write(folder/'native_parent_KV.json',dict(sha256=digest_file(native_path),digests=digest(native)))
            runner=ProducerBoundaryPair(gen,stream.kv,stream.xc);runner.observe(True)
            for shift in p['successor_source_shifts']:
                source=anchor+1+shift;case=folder/f'source_{source:03}';case.mkdir();old_case=old_parent/case.name
                case_state=dict(anchor=anchor,source=source,source_shift=shift,modes=[],complete=False)
                witnesses={}
                for mode in p['modes']:
                    progress('first_child',anchor=anchor,source=source,mode=mode)
                    out=case/mode;out.mkdir();fork.restore()
                    witness=ChangeWitness(runner,parent['position']);witness.install();pending=True;forward_rows=[]
                    def forwarded(latent,timestep,control,position,kv_only=False):
                        nonlocal pending
                        forward_rows.append(dict(chunk=stream.index,timestep=float(timestep),kv_only=kv_only))
                        if pending:
                            assert stream.index==anchor+1 and not kv_only
                            calls={'A':call_input(parent['latent'],parent['timestep'],None,parent['position'],stream.sink_rope_mode),
                                   'B':call_input(latent,timestep,control,position,stream.sink_rope_mode)}
                            value,_,_=runner.execute(calls,mode);torch.cuda.synchronize()
                            assert torch.equal(runner.early,runner.observed_q)
                            k,v=runner.producer.entry[3:5]
                            assert torch.equal(k.cpu(),native['clean_k']) and torch.equal(v.cpu(),native['clean_v'])
                            pending=False;return value.permute(0,2,1,3,4)
                        return original(latent,timestep,control,position,kv_only=kv_only)
                    stream._forward=forwarded
                    try:
                        chunk=stream.push(data[source],frame_start=stream.frame,initial_noise=noises[anchor+1],on_rgb=lambda _:None)
                        assert not pending and chunk.index==anchor+1 and chunk.denoising_steps==2
                        actual=dict(output=dict(chunk=chunk.index,source_chunk=source,latent=digest(chunk.latent),rgb=digest(chunk.rgb)),after_first_child=state_digest(stream,gen),forward_rows=forward_rows)
                        write(out/'proof.json',actual)
                        ref_mode='native_full' if mode=='producer_query_full' else 'native_partial'
                        expected=read(old_case/ref_mode/'proof.json')
                        assert actual['output']==expected['outputs'][0],'First child output differs from61'
                        assert actual['after_first_child']==expected['after_first_child'],'First child complete state differs from61'
                        assert forward_rows==expected['forward_rows'][:3]
                        qmode='query_full' if ref_mode=='native_full' else 'query_skip_upper'
                        old_meta=read(old_case/qmode/'query.json');old_path=old_case/qmode/'query_samples.pt'
                        assert digest_file(old_path)==old_meta['raw_sha256']
                        old_raw=torch.load(old_path,map_location='cpu',weights_only=True)
                        assert all(torch.equal(witness.raw[n],old_raw[n]) for n in ['query','keys'])
                        assert witness.indices==old_meta['history_key_indices']
                        for n in ['k','v']:assert torch.equal(witness.raw['new_parent_'+n],native['clean_'+n][0,list(SAMPLE_POSITIONS)])
                        raw_path=out/'samples.pt';torch.save(witness.raw,raw_path)
                        write(out/'samples.json',dict(sha256=digest_file(raw_path),digests=digest(witness.raw),indices=witness.indices,native_KV_exact=True,query_samples_exact61=True,complete_first_child_exact61=True,reference_mode=ref_mode))
                        witnesses[mode]=witness.raw
                        case_state['modes'].append(dict(mode=mode,complete=True,proof_sha256=digest_file(out/'proof.json'),samples_sha256=digest_file(raw_path)))
                        write(case/'case.json',case_state)
                    finally:stream._forward=original;witness.close()
                assert all(torch.equal(witnesses[p['modes'][0]][n],witnesses[p['modes'][1]][n]) for n in witnesses[p['modes'][0]])
                case_state.update(complete=True,inputs_equal_before_intervention=True);write(case/'case.json',case_state)
                state['cases'].append(dict(path=str(case),**case_state));write(args.out/'status.json',state)
            assert fork.restores==8
            state['anchors'].append(dict(parent=anchor,restores=fork.restores,complete_fork_matches61=True))
            runner.clear();runner=None;stream.close();stream=None
            del fork,parent,noises,native;gc.collect();torch.cuda.empty_cache()
        for n,h in p['research_source_sha256'].items():assert digest_file(D/n)==h,n
        progress('done',status='completed_direct_change64',mode=None,source=None)
    except BaseException:
        progress('failed',status='failed_direct_change64',error=traceback.format_exc());raise
    finally:
        if stream:stream.close()


if __name__=='__main__':main()
