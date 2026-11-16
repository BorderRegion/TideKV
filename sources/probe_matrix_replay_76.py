"""Same-process exact retry and ownership cost test; original upstream attention."""
import argparse, gc, hashlib, json, os, random, subprocess, time, traceback
from collections import deque
from contextlib import nullcontext
from pathlib import Path
import torch
from matrix_game.scenes import add_model_arguments, resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.rtx5090_sage.sage_attention import SageWindow
from kv_stage_v2_suite import SeededModel, noise_for, push
from probe_matrix_transfer_67 import fresh_inputs, text_state
from encoder_fork import encoder_state, decoder_state
from long_state_stress import digest
from matrix_wavefront_stream_01 import WavefrontStreamDispatcher
from matrix_wavefront_rob_journal_01 import PhasedJournalCapture, writer_fences
from matrix_borrowed_tail_journal_58 import borrowed_tail_journals
from rob_pool_publish_v3 import ROBPool
from matrix_replay_live_journal_76 import ReplayController, replay_live_journals, release_promoted_head

R=Path('/home/ws/work/kv_video_exp'); D=R/'research'


def write(path,obj):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)


def canonical_state(s,model):
    # All original persistent derived state, including BF16 permutation, is
    # compared after replay; only immediate physical rollback is relaxed.
    torch.cuda.synchronize()
    fields=('parts','valid','length','vperm','v_fp8','v_scale','k_int8','k_scale','key_mean')
    return digest(dict(kv=s.kv,cross=s.xc,sage=[{n:getattr(w,n) for n in fields}
        for w in model.gen._windows.values()],text=[vars(w) for w in model.gen._text.values()],
        encoder=encoder_state(s.vae),decoder=decoder_state(s.vae),
        initial_rng=s.initial_rng.get_state(),racing_rng=s.racing_rng.get_state(),
        renoise_rng=s.renoise_rng.get_state(),index=s.index,frame=s.frame,
        sink_offset=s.sink_offset,max_latents=s.max_latents,context=s.context))


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();add_model_arguments(parser)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--episode-id',required=True)
    a=parser.parse_args();resolve_model_arguments(a);a.out.mkdir(exist_ok=False)
    status=dict(status='running',pid=os.getpid(),runs=[],active=None)
    def progress(label):
        status['active']=label;write(a.out/'status.json',status);print(label,flush=True)
    p=json.loads((D/'Matrix_Replay_Live_76_protocol.json').read_text())
    old=json.loads((D/'Matrix_Transfer_67_protocol.json').read_text())
    cpu=json.loads((R/'reports/replay_live_76_cpu.json').read_text())
    assert cpu['all_reads_exact'] and cpu['negative_mismatch_count']==19
    frozen=json.loads((D/'Matrix_Replay_Live_76_sources.json').read_text())
    for name,h in frozen.items():assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h
    assert tuple(a.steps)==tuple(a.first_steps)==(1000,500)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=R/'src/Matrix-Game-4',text=True).strip()==p['matrix_commit']
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=R/'src/Matrix-Game-4',text=True).strip()
    ep=next(e for e in old['episodes'] if e['id']==a.episode_id)
    assert ep['scene']==a.scene and ep['id'] in p['model_if_gate_passes']['episodes']
    dataset=R/'datasets/matrix_transfer_67'/ep['id']
    manifest=json.loads((dataset/'COMPLETE.json').read_text())
    for n,h in manifest['array_sha256'].items():assert hashlib.sha256((dataset/n).read_bytes()).hexdigest()==h
    assert hashlib.sha256((dataset/'chunks.jsonl').read_bytes()).hexdigest()==manifest['chunks_sha256']
    write(a.out/'protocol.json',p)
    stream=manager=None
    try:
        progress('load')
        base=ModelComponents(a);base.load();model=SeededModel(base,ep['model_seed'])
        write(a.out/'model_config.json',base.config())
        rows,data=fresh_inputs(dataset,ep)
        ref_outputs=ref_state=None

        def execute(arm,retain,reject=False):
            nonlocal stream,manager
            stream=model.stream(profile=False);noises=noise_for(stream,rows)
            outputs=[]
            for i in range(32):
                c=push(stream,data,rows,noises,i)
                if retain:outputs.append(c)
            torch.cuda.synchronize()
            live=arm=='replay_live'
            protected=arm.startswith('borrowed') or live
            method='wavefront' if protected or arm=='wavefront_plain' else 'whole_stack_parallel_prepare'
            if arm=='native':method=None
            if manager is None and method:
                manager=WavefrontStreamDispatcher(base.gen,stream,method,10)
            capture=PhasedJournalCapture(stream,base.gen,manager)
            pool=ROBPool([{},{}],next_position=32,history='31') if protected else None
            queue=deque(); rejected=[];recovery=[];attempts=[];seen=set();owned=0
            controller=ReplayController(poison_dead_rows=reject)
            caps0=[base.gen.graphs.captures,manager.captures() if manager else 0]
            torch.cuda.reset_peak_memory_stats();start=time.monotonic_ns()
            with (manager.install(stream) if manager else nullcontext()), \
                 (replay_live_journals(controller) if live else borrowed_tail_journals() if protected else nullcontext()), \
                 (capture.install() if protected else nullcontext()):
                if not protected:
                    for i in range(32,97):
                        c=push(stream,data,rows,noises,i)
                        if retain:outputs.append(c)
                else:
                    while stream.index<97 or queue:
                        while stream.index<97 and len(queue)<2:
                            pool.reap()
                            if not any(e.state=='free' for e in pool.entries):
                                for e in pool.entries:
                                    if e.state=='retiring':
                                        for event in e.events:
                                            if not event.query():event.synchronize()
                                pool.reap()
                            i=stream.index;ticket,payload=pool.admit(i,parent=str(i-1))
                            controller.has_uncommitted_parent=bool(queue)
                            journal=capture.begin();c=push(stream,data,rows,noises,i);capture.end()
                            pub,clean=writer_fences(manager,c)
                            pool.seal(ticket,[pub,clean],publication_events=[pub])
                            lease,_,_=pool.lease(ticket)
                            payload.update(chunk=c,journal=journal)
                            queue.append(dict(ticket=ticket,lease=lease,journal=journal,chunk=c,publication=pub))
                            owned=max(owned,sum(t['journal'].bytes for t in queue))
                            attempts.append(dict(index=i,epoch=pool.epoch,owned_bytes=journal.bytes))
                        head=queue[0]['chunk'].index
                        if reject and head in p['model_if_gate_passes']['rejection_points'] and head not in seen:
                            discarded=list(queue)
                            assert len(discarded)==2
                            for t in reversed(discarded):t['journal'].restore()
                            restored=torch.cuda.Event();restored.record()
                            for t in discarded:
                                pool.cancel(t['ticket']);pool.release(t['ticket'],t['lease'],restored)
                                rejected.append(t['chunk']);pool.entry(t['ticket']).payload.clear()
                            queue.clear();pool.advance_epoch();pool.reap();seen.add(head)
                            assert stream.index==head
                            recovery.append(dict(head=head,discarded=[t['chunk'].index for t in discarded]))
                            del discarded,t
                        else:
                            t=queue.popleft()
                            assert pool.commit(t['ticket'],accept=lambda _:True,new_history=str(t['chunk'].index))
                            if retain:outputs.append(t['chunk'])
                            pool.release(t['ticket'],t['lease'],t['publication'])
                            pool.entry(t['ticket']).payload.clear();pool.reap();del t
                            if live:release_promoted_head(queue)
                        journal=None
            torch.cuda.synchronize();end=time.monotonic_ns()
            peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
            if pool:
                pool.reap();assert all(e.state=='free' for e in pool.entries)
            result=dict(arm=arm,started_ns=start,ended_ns=end,wall_seconds=(end-start)/1e9,
                output_frames=260,fps=260e9/(end-start),peak_allocated=peak,peak_reserved=reserved,
                private_journal_bytes=owned,forced_recoveries=len(recovery),
                captures_before=caps0,captures_after=[base.gen.graphs.captures,manager.captures() if manager else 0])
            records=[dict(index=c.index,latent=digest(c.latent),rgb=digest(c.rgb)) for c in outputs] if retain else None
            final=canonical_state(stream,model) if retain else None
            rejected_records=[dict(index=c.index,latent=digest(c.latent),rgb=digest(c.rgb)) for c in rejected]
            if reject:assert sorted(seen)==p['model_if_gate_passes']['rejection_points']
            stream.close();stream=None
            return result,records,final,rejected_records,recovery,attempts

        # Native original reference, before changing any windows.
        progress('native_reference')
        result,ref_outputs,ref_state,_,_,_=execute('native',True)
        write(a.out/'reference_outputs.json',ref_outputs);write(a.out/'reference_state.json',ref_state)
        arms=p['model_if_gate_passes']['arms'];order=[(-1,'replay_live',True)];rng=random.Random(76001)
        for rep in range(3):
            shuffled=list(arms);rng.shuffle(shuffled);order.extend((rep,x,False) for x in shuffled)
        for rep,arm,reject in order:
            label=f'r{rep}_{arm}'+('_reject' if reject else '')
            progress(label+'_warmup')
            if manager:manager.clear();manager=None
            base.gen.graphs.clear();base.gen._windows.clear();gc.collect();torch.cuda.empty_cache()
            cls=SageWindow
            base.gen._windows={id(k):cls() for k,v,sink in base.gen._kv_buffers}
            execute(arm,False,reject=reject) # every graph, including recovery, outside timing
            progress(label)
            result,records,final,rejected,recoveries,attempts=execute(arm,True,reject=reject)
            folder=a.out/label;folder.mkdir()
            write(folder/'outputs.json',records);write(folder/'final_state.json',final)
            write(folder/'rejected_outputs.json',rejected);write(folder/'recoveries.json',recoveries)
            write(folder/'attempts.json',attempts)
            result.update(label=label,repeat=rep,episode_id=ep['id'],timing_eligible=rep>=0,
                exact_outputs=records==ref_outputs,exact_state=final==ref_state,
                exact_discarded=all(r==ref_outputs[r['index']] for r in rejected))
            write(folder/'result.json',result);status['runs'].append(result);write(a.out/'status.json',status)
            assert result['exact_outputs'] and result['exact_state'] and result['exact_discarded'],label
            assert result['captures_before']==result['captures_after'],('capture in timing',label)
            del records,final,rejected,attempts,recoveries
            gc.collect()
        if manager:manager.clear();manager=None
        status.update(status='completed',active=None);write(a.out/'status.json',status)
    except BaseException:
        status.update(status='failed',error=traceback.format_exc());write(a.out/'status.json',status);raise
    finally:
        if stream:stream.close()


if __name__=='__main__':main()
