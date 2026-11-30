"""Frozen77 bridge on existing e11/e12 inputs; same callback/retry contract."""
import argparse,gc,hashlib,json,os,random,subprocess,time,traceback
from pathlib import Path
import torch
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.rtx5090_sage.sage_attention import SageWindow
from kv_stage_v2_suite import SeededModel,noise_for
from probe_matrix_transfer_67 import fresh_inputs
from probe_matrix_replay_76 import canonical_state,write
from long_state_stress import digest
from release_adapter import MatrixLiveImmediate77
R=Path('/home/ws/work/kv_video_exp');D=R/'research'


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();add_model_arguments(ap);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--episode-id',required=True)
    a=ap.parse_args();resolve_model_arguments(a);a.out.mkdir(exist_ok=False)
    p=json.loads((D/'Matrix_Transfer_81_protocol.json').read_text())
    frozen=json.loads((D/'Matrix_Transfer_81_sources.json').read_text())
    for n,h in frozen.items():assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h
    assert tuple(a.steps)==tuple(a.first_steps)==(1000,500)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=R/'src/Matrix-Game-4',text=True).strip()==p['native_source_commit']
    ep=next(e for e in json.loads((D/'Matrix_Transfer_67_protocol.json').read_text())['episodes']
            if e['id']==a.episode_id and e['id'] in p['episodes'] and e['scene']==a.scene)
    dataset=R/'datasets/matrix_transfer_67'/ep['id'];manifest=json.loads((dataset/'COMPLETE.json').read_text())
    for n,h in manifest['array_sha256'].items():assert hashlib.sha256((dataset/n).read_bytes()).hexdigest()==h
    assert hashlib.sha256((dataset/'chunks.jsonl').read_bytes()).hexdigest()==manifest['chunks_sha256']
    status=dict(status='running',pid=os.getpid(),episode=ep['id'],active='load',runs=[])
    write(a.out/'status.json',status);write(a.out/'protocol.json',p);print('load',flush=True)
    stream=adapter=None
    try:
        rows,data=fresh_inputs(dataset,ep)
        base=ModelComponents(a);base.load();model=SeededModel(base,ep['model_seed'])
        write(a.out/'model_config.json',base.config())
        trial=json.loads(Path(__file__).with_name('release_protocol.json').read_text())
        order=trial['orders'][ep['id']]
        reference=final_ref=None
        for repeat,arm,reject in order:
            label=f'r{repeat}_{arm}'+('_reject' if reject else '')
            status['active']=label;write(a.out/'status.json',status);print(label,flush=True)
            base.gen.graphs.clear();base.gen._windows.clear();gc.collect();torch.cuda.empty_cache()
            if base.gen._kv_buffers:base.gen._windows={id(k):SageWindow() for k,v,sink in base.gen._kv_buffers}
            stream=model.stream(profile=False);noise=noise_for(stream,rows)
            adapter=None if arm=='native' else MatrixLiveImmediate77(stream,base.gen,arm,
                reject_once=p['rejection_points'] if reject else ())
            outputs=[];callbacks=[]
            for i in range(97):
                if i==40:
                    torch.cuda.synchronize()
                    caps0=[base.gen.graphs.captures,adapter.manager.captures() if adapter else 0]
                    if adapter:adapter.peak_journal_bytes=adapter.peak_live_slots=0
                    torch.cuda.reset_peak_memory_stats();started=time.monotonic_ns()
                count=len(callbacks)
                def callback(rgb):
                    assert stream.index==i and len(callbacks)==count
                    callbacks.append((i,rgb))
                c=(adapter.push if adapter else stream.push)(data[i],frame_start=rows[i]['frame_start'],
                    initial_noise=noise[i],on_rgb=callback)
                assert len(callbacks)==count+1 and callbacks[-1][1] is c.rgb
                outputs.append(c)
            if adapter:adapter.manager.finish()
            torch.cuda.synchronize();ended=time.monotonic_ns()
            peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
            caps1=[base.gen.graphs.captures,adapter.manager.captures() if adapter else 0]
            if repeat>=0:assert caps0==caps1,'capture inside timing'
            if adapter:adapter.close()
            records=[dict(index=c.index,rgb=digest(c.rgb),latent=digest(c.latent)) for c in outputs]
            final=canonical_state(stream,model)
            if reference is None:reference,final_ref=records,final
            assert records==reference and final==final_ref
            assert [i for i,_ in callbacks]==list(range(97))
            assert [digest(rgb) for _,rgb in callbacks]==[r['rgb'] for r in records]
            attempts=[] if adapter is None else adapter.rows
            rejections=[] if adapter is None else adapter.rejections
            payloads=[] if adapter is None else adapter.snapshot_payloads
            assert [r['index'] for r in rejections]==(p['rejection_points'] if reject else [])
            assert all(r['started_ns']<=r['callback_ns']<=r['external_callback_end_ns']<=r['returned_ns'] for r in attempts)
            measured=[r for r in attempts if r['index']>=40]
            result=dict(label=label,arm=arm,repeat=repeat,timing_eligible=repeat>=0,
                started_ns=started,ended_ns=ended,fps=228e9/(ended-started),output_frames=228,
                peak_allocated=peak,peak_reserved=reserved,
                peak_journal_bytes=0 if adapter is None else adapter.peak_journal_bytes,
                peak_live_slots=0 if adapter is None else adapter.peak_live_slots,
                checkpoint_payload_bytes=sum(r['bytes'] for r in payloads if r['index']>=40),
                checkpoint_KV_payload_bytes=sum(r['KV_bytes'] for r in payloads if r['index']>=40),
                rejected_before_publication=len(rejections),callback_count=97,
                pending_clean_publications=sum(r['clean_ready_at_publication'] is False and not r['rejected'] for r in measured),
                retirement_slot_waits=sum(r['slot_wait_ns']>0 for r in measured),
                captures_before=caps0,captures_after=caps1,exact_outputs=True,exact_complete_state_after_retry=True,
                callbacks_inside_original_push=True)
            folder=a.out/label;folder.mkdir()
            for n,obj in [('outputs',records),('final_state',final),('attempts',attempts),('rejections',rejections),('snapshot_payloads',payloads),('result',result)]:
                write(folder/(n+'.json'),obj)
            status['runs'].append(result);write(a.out/'status.json',status)
            stream.close();stream=adapter=None;del records,final,outputs,callbacks;gc.collect()
        status.update(status='completed',active=None);write(a.out/'status.json',status)
    except BaseException:
        status.update(status='failed',error=traceback.format_exc());write(a.out/'status.json',status);raise
    finally:
        if adapter is not None:adapter.close()
        if stream is not None:stream.close()


if __name__=='__main__':main()
