"""Two-scene confirmation with a native-stack preparation control and separate GPU traces."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback
import torch
from matrix_game.scenes import add_model_arguments, resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS, WINDOW
from matrix_game.inference.sink_policy import rotated_sink_position
from kv_stage_v2_suite import SeededModel, noise_for, push
from kv_policy_v3_suite import inputs
from rob_dit_headroom_suite_03 import cpu_copy, caches_digest
from long_state_stress import digest
from launch_facts import capture as launch_capture, digest_file
from matrix_causal_wavefront_01 import CausalWavefront
from matrix_causal_wavefront_02 import WholeStackPreparationControl

R=Path('/home/ws/work/kv_video_exp')
D=R/'research'


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def call_input(latent,timestep,control,position,sink_mode):
    x=latent.cuda().permute(0,2,1,3,4)
    b,_,f,h,w=x.shape
    y=x.new_zeros(b,100,f,h,w)
    if control is not None:y[:,:48].copy_(control.cuda().permute(0,2,1,3,4))
    return dict(x=x,y=y,t=timestep.cuda().reshape(1,1).float(),position=position*FRAME_TOKENS,
                sink_position=rotated_sink_position(sink_mode,position,WINDOW),kv_only=control is None)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();add_model_arguments(parser)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();resolve_model_arguments(a)
    assert a.dit_runtime=='rtx5080-sage' and tuple(a.steps)==(1000,500)
    a.out.mkdir(exist_ok=False)
    state=dict(status='running',pid=os.getpid(),child_pid=None,cases=[],preflights=[],goal_complete=False)
    def progress(phase,**kw):
        state.update(phase=phase,**kw);write(a.out/'status.json',state);print(phase,flush=True)
    try:
        protocol_path=D/'Matrix_Causal_Wavefront_Protocol_02.json'
        protocol=json.loads(protocol_path.read_text())
        assert a.scene in protocol['scenes']
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=R/'src/Matrix-Game-4',text=True).strip()==protocol['matrix_commit']
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=R/'src/Matrix-Game-4',text=True).strip()
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        for name,h in protocol['research_source_sha256'].items():assert digest_file(D/name)==h
        write(a.out/'protocol.json',dict(protocol_sha256=digest_file(protocol_path),protocol=protocol))
        episode=next(x for x in json.loads((D/'kv_policy_v3_protocol.json').read_text())['episodes']
                     if x['scene']==a.scene and x['index']==8)
        dataset=R/'datasets/kv_policy_v3'/episode['id']
        complete=json.loads((dataset/'COMPLETE.json').read_text())
        assert digest_file(dataset/'chunks.jsonl')==complete['chunks_sha256']
        for n,h in complete['array_sha256'].items():assert digest_file(dataset/n)==h
        write(a.out/'launch.json',launch_capture(R,a.scene,a.out.name,dataset))
        progress('loading')
        base=ModelComponents(a);base.load();model=SeededModel(base,episode['model_seed'])
        write(a.out/'model_config.json',base.config())
        rows,data=inputs(episode,True);stream=model.stream(profile=False)
        gen=base.gen;original=stream._forward
        found={};pre=None;expected=None
        A,B=protocol['chunks']
        def forward(latent,timestep,control,position,kv_only=False):
            nonlocal pre,expected
            index=position-stream.sink_offset
            selected=(index==A and kv_only) or (index==B and not kv_only and 'B' not in found)
            role='A' if kv_only else 'B'
            if selected:
                torch.cuda.synchronize()
                found[role]=dict(latent=cpu_copy(latent),timestep=cpu_copy(timestep),
                                 control=cpu_copy(control),position=position)
                if role=='A':pre=dict(kv=cpu_copy(stream.kv),cross=cpu_copy(stream.xc),context=cpu_copy(stream.context))
            flow=original(latent,timestep,control,position,kv_only=kv_only)
            if selected and role=='B':
                torch.cuda.synchronize()
                expected=dict(flow=digest(flow),state=caches_digest(stream.kv,stream.xc,gen))
            return flow
        stream._forward=forward
        progress('capturing_actual_dependency')
        noises=noise_for(stream,rows)
        for i in range(B+1):push(stream,data,rows,noises,i)
        torch.cuda.synchronize();stream._forward=original
        assert set(found)=={'A','B'} and pre is not None and expected is not None
        snapshot=a.out/'dependency_capture.pt'
        torch.save(dict(pre=pre,calls=found,sink_rope_mode=stream.sink_rope_mode),snapshot)
        write(a.out/'capture.json',dict(path=str(snapshot),sha256=digest_file(snapshot),expected=expected,
              scope='Native full-refresh serial trajectory. B control/noise are treated as already arrived at diagnostic pair start; preparation, prior history and restore costs excluded from pair timing.'))
        gen.graphs.clear();gc.collect();torch.cuda.empty_cache()
        calls={r:call_input(v['latent'],v['timestep'],v['control'],v['position'],stream.sink_rope_mode)
               for r,v in found.items()}

        def restore():
            torch.cuda.synchronize();begin=time.perf_counter()
            for dst,src in zip(stream.kv,pre['kv']):
                for k,v in src.items():
                    if isinstance(v,torch.Tensor):dst[k].copy_(v)
                    else:dst[k]=v
            for dst,src in zip(stream.xc,pre['cross']):
                for k,v in src.items():
                    if isinstance(v,torch.Tensor):dst[k].copy_(v)
                    else:dst[k]=v
            # Text is unchanged. Rebuild all self-attention derived history
            # outside timing after the explicit CPU snapshot restore.
            for w in gen._windows.values():w.valid=False
            gen._plan_kv(stream.kv,calls['A']['position'],(1,15,27))
            torch.cuda.synchronize()
            return 1000*(time.perf_counter()-begin)

        def native():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for r in ['A','B']:
                    c=calls[r]
                    value=gen(c['x'],c['t'],stream.context,c['y'],stream.kv,stream.xc,c['position'],
                              kv_only=c['kv_only'],sink_position=c['sink_position'])
            return value

        # Group runner only needs the already-initialized text buffers.
        runner=CausalWavefront(gen,stream.kv,stream.xc,protocol['group_size'])
        prep_control=WholeStackPreparationControl(gen,stream.kv,stream.xc)
        # Native capture and grouped captures are established serially before
        # any two-stream measurement. Capture work is never a timing result.
        warm_order=['native_serial','grouped_serial']
        modes=protocol['modes']
        def execute(mode):
            if mode=='native_serial':return native(),None,[]
            if mode=='whole_stack_parallel_prepare':return prep_control.run(calls)
            return runner.run(calls,mode)
        def verify(value):
            torch.cuda.synchronize()
            result=dict(flow=digest(value.permute(0,2,1,3,4)),state=caches_digest(stream.kv,stream.xc,gen))
            assert result==expected, 'Output or full KV/derived-state mismatch'
            return result
        for mode in warm_order:
            progress('warming_'+mode)
            restore();value,_,_=execute(mode);verify(value)
        frozen_captures=(gen.graphs.captures,runner.captures())
        for mode in modes:
            progress('preflight_'+mode)
            restore();value,_,_=execute(mode);proof=verify(value)
            assert (gen.graphs.captures,runner.captures())==frozen_captures
            state['preflights'].append(dict(mode=mode,exact=True,proof=proof))
            write(a.out/'status.json',state)
        rng=random.Random(protocol['randomization_seed'])
        for repeat in range(protocol['repeats']):
            order=list(modes);rng.shuffle(order)
            for mode in order:
                progress('measuring',active_mode=mode,active_repeat=repeat)
                restore_ms=restore()
                torch.cuda.reset_peak_memory_stats()
                root=torch.cuda.current_stream();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record(root);begin=time.perf_counter_ns()
                value,_,_=execute(mode)
                end.record(root);end.synchronize();wall=(time.perf_counter_ns()-begin)/1e6
                proof=verify(value)
                assert (gen.graphs.captures,runner.captures())==frozen_captures
                state['cases'].append(dict(mode=mode,repeat=repeat,wall_ms=wall,gpu_event_makespan_ms=start.elapsed_time(end),
                    restore_outside_timer_ms=restore_ms,exact=True,proof=proof,peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),captures=list(frozen_captures)))
                write(a.out/'status.json',state)
        # Separate event-instrumented dependency witness. Events are not SM utilization.
        restore();value,origin,spans=runner.run(calls,'wavefront_two_stream',record_events=True);proof=verify(value)
        write(a.out/'dependency_events.json',dict(proof=proof,rows=[dict(role=r,group=g,
            begin_ms=origin.elapsed_time(b),end_ms=origin.elapsed_time(e)) for r,g,b,e in spans],
            scope='Recorded group CUDA-event spans include waiting/contention; not active kernels or SM occupancy.'))
        for mode in ['whole_stack_parallel_prepare','wavefront_two_stream']:
            progress('profiling_'+mode)
            restore()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                        record_shapes=False,profile_memory=False,with_stack=False) as prof:
                with torch.profiler.record_function('causal_wavefront/'+mode):
                    value,_,_=execute(mode)
                    torch.cuda.synchronize()
            verify(value)
            prof.export_chrome_trace(str(a.out/('trace_'+mode+'.json')))
        prep_control.clear();runner.clear();stream.close()
        progress('done',status='completed_causal_wavefront_confirmation',active_mode=None,active_repeat=None)
    except BaseException:
        progress('failed',status='failed_causal_wavefront_confirmation',error=traceback.format_exc())
        raise


if __name__=='__main__':main()
