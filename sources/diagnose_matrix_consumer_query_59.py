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
from matrix_consumer_query_59 import ConsumerQueryPair,AST_PROOF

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
        p=read(D/'Matrix_Consumer_Query_59_protocol.json')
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

        amendment=read(D/'Matrix_Consumer_Query_59_Diagnostic_protocol.json')
        assert digest_file(Path(__file__))==amendment['diagnostic_source_sha256']
        def proof(value):
            torch.cuda.synchronize()
            return dict(flow=digest(value.permute(0,2,1,3,4)),state=caches_digest(stream.kv,stream.xc,gen))
        def diff(a,b,path=''):
            if type(a)!=type(b):return [dict(path=path,actual=str(a)[:120],expected=str(b)[:120])]
            if isinstance(a,dict):
                out=[]
                for k in sorted(set(a)|set(b)):
                    out.extend(diff(a.get(k),b.get(k),path+'/'+str(k)))
                return out
            if isinstance(a,list):
                if len(a)!=len(b):return [dict(path=path,actual_len=len(a),expected_len=len(b))]
                return [d for i,(u,v) in enumerate(zip(a,b)) for d in diff(u,v,path+'/'+str(i))]
            return [] if a==b else [dict(path=path,actual=a,expected=b)]
        def save(label,value):
            actual=proof(value);write(args.out/(label+'_proof.json'),actual)
            differences=diff(actual,expected_full)
            state.setdefault('diagnostics',[]).append(dict(label=label,flow_exact=actual['flow']==expected_full['flow'],full_state_exact=actual['state']==expected_full['state'],differences=differences))
            write(args.out/'status.json',state)
            return actual
        restore()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for role in ('A','B'):
                c=calls[role]
                value=gen(c['x'],c['t'],stream.context,c['y'],stream.kv,stream.xc,c['position'],kv_only=c['kv_only'],sink_position=c['sink_position'])
        save('native_full_before_partial',value)
        runner=ConsumerQueryPair(gen,stream.kv,stream.xc)
        restore();value,_,_=runner.execute(calls,'wavefront_full');save('wavefront_before_partial',value)
        restore();value=runner.partial_serial_reference(calls);save('serial_partial',value)
        restore();value,_,_=runner.execute(calls,'wavefront_full');save('wavefront_after_partial',value)
        runner.observe(True)
        restore();value,_,_=runner.execute(calls,'wavefront_full');save('observed_wavefront_after_partial',value)
        runner.clear();stream.close()
        progress('done',status='completed_consumer_query59_diagnostic',active_mode=None)
    except BaseException:
        progress('failed',status='failed_consumer_query59_diagnostic',error=traceback.format_exc());raise


if __name__=='__main__':main()
