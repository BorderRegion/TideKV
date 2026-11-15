"""Episode-seeded v2 observer and marginal intervention suite; no adaptive policy."""
import argparse,gc,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.preprocessing import frames_to_tensor
from kv_spec_signal_suite import state,noise_for,push,paired_label,check_draft
from long_state_stress import digest
from kv_checkpoint_cost_replay import PeriodicRefresh
from rob_signal_pipeline import PublishPipeline
from spec_signal_observer import SelfDraftObserver
from kv_stage_observer import KVStageObserver
R=Path('/home/ws/work/kv_video_exp');D=R/'research'
class SeededModel:
    def __init__(self,model,seed):self.model=model;self.seed=seed
    def stream(self,**kwargs):
        assert 'seed' not in kwargs
        return self.model.stream(seed=self.seed,**kwargs)
    def __getattr__(self,name):return getattr(self.model,name)

def inputs(ep):
    p=R/'datasets/kv_stage_v2'/ep['id']
    assert (p/'COMPLETE.json').exists()
    rows=[json.loads(x) for x in (p/'chunks.jsonl').read_text().splitlines()]
    assert len(rows)==97 and all(x['noise_seed']==ep['noise_seed_base']+i for i,x in enumerate(rows))
    data=[frames_to_tensor([Image.fromarray(x) for x in np.load(p/f'chunk_{i:03}.npy')]) for i in range(97)]
    known=[];previous=None
    for x in data:
        sample=x[:,:,::32,::32].float()
        known.append(dict(input_rms=float(sample.square().mean().sqrt()),input_change=0. if previous is None else float((sample.mean(0)-previous).square().mean().sqrt())))
        previous=sample.mean(0)
    return rows,data,known

def reference(model,data,rows,out):
    out.mkdir();s=model.stream(profile=False);hook=None;records=[]
    try:
        noise=noise_for(s,rows)
        for i in range(97):
            if i==32:hook=PeriodicRefresh(s,4)
            c=push(s,data,rows,noise,i)
            records.append(dict(chunk=i,latent=digest(c.latent),rgb=digest(c.rgb)))
        (out/'outputs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))
        (out/'final_state.json').write_text(json.dumps(state(s,model),sort_keys=True))
        (out/'decisions.json').write_text(json.dumps(hook.records,sort_keys=True))
    finally:
        if hook:hook.close()
        s.close()

def screen(model,data,rows,out,scene,regime,policy,mode,fingerprint,ref,capture=False):
    out.mkdir();s=model.stream(profile=False);hook=pipe=observer=None
    try:
        noise=noise_for(s,rows);outputs=[]
        for i in range(32):
            c=push(s,data,rows,noise,i);outputs.append((i,c.latent,c.rgb))
        if policy=='period4':hook=PeriodicRefresh(s,4)
        if mode!='off':
            observer=(SelfDraftObserver(str(out),fingerprint,'async') if mode=='latent_only' else KVStageObserver(str(out),fingerprint,'late_sync' if mode=='kv_late_sync' else 'async'))
            observer.keep_drafts=capture
        pipe=PublishPipeline(s,2,'overlap',observer=observer)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();i=32
        while i<97 or pipe.queue:
            if pipe.queue and pipe.queue[0]['copied'].query():outputs.append(pipe.take());continue
            if i<97 and pipe.can_admit():
                pipe.enqueue(data[i],rows[i]['frame_start'],noise[i]);i+=1
            else:time.sleep(.0002)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        allocated=torch.cuda.max_memory_allocated();tasks=list(pipe.pending_records);pipe.close()
        result=dict(scene=scene,regime=regime,policy=policy,mode=mode,wall_seconds=elapsed,fps=260/elapsed,
            peak_allocated=allocated,measured_chunks=65,capture_draft_validation=capture,
            scope='2-slot eager exact pipeline;32 warmup+65 measured; no snapshots, acceptance or Q gate. Feature setup and post-run audit excluded; all queued work and GPU drain included.')
        lines=[dict(chunk=j,latent=digest(lat),rgb=digest(rgb)) for j,lat,rgb in outputs]
        assert [x['chunk'] for x in lines]==list(range(97))
        (out/'outputs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in lines))
        (out/'final_state.json').write_text(json.dumps(state(s,model),sort_keys=True))
        (out/'decisions.json').write_text(json.dumps([] if hook is None else hook.records,sort_keys=True))
        ref=Path(ref)
        exact={n:(out/n).read_bytes()==(ref/n).read_bytes() for n in ['outputs.jsonl','final_state.json','decisions.json']}
        result.update(reference=str(ref),exact=exact);assert all(exact.values()),result
        (out/'pipeline_records.json').write_text(json.dumps(pipe.records,indent=2))
        drafts={}
        if observer:
            signals=observer.finish();(out/'signals.json').write_text(json.dumps(signals,indent=2))
            event_by={(x['chunk'],x['phase']):x for x in observer.events}
            availability=[]
            for task,published in tasks:
                availability.append(dict(chunk=task['chunk'],
                    draft_copy_to_clean_begin_ms=event_by[(task['chunk'],'draft')]['ready'].elapsed_time(task['clean_begin']),
                    refinement_copy_to_clean_begin_ms=event_by[(task['chunk'],'refinement')]['ready'].elapsed_time(task['clean_begin'])))
            (out/'signal_lead.json').write_text(json.dumps(dict(rows=availability,
                scope='GPU event distance to enqueue-clean marker, including skipped clean calls. Potential lead only; not evidence a host predictor used this window.'),indent=2))
            result['signal_rows']=len(signals['rows']);assert result['signal_rows']==130
            if capture:drafts={k:v.cpu().clone() for k,v in observer.draft_latents.items()}
        (out/'status.json').write_text(json.dumps(dict(status='completed',**result),indent=2))
        return result,drafts
    finally:
        if hook:hook.close()
        s.close()

def main():
    p=argparse.ArgumentParser();add_model_arguments(p);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=['preflight','traincal','confirmation','cost'],required=True)
    p.add_argument('--checkpoint-sha256',required=True);a=p.parse_args();resolve_model_arguments(a)
    assert tuple(a.steps)==(1000,500);a.out.mkdir(exist_ok=False)
    protocol=json.loads((D/'kv_stage_signal_v2_protocol.json').read_text())
    eps=[e for e in protocol['episodes'] if e['scene']==a.scene]
    eps=[e for e in eps if (e['index']==0 if a.phase in ['preflight','cost'] else e['split']!='confirmation' if a.phase=='traincal' else e['split']=='confirmation')]
    status=dict(status='running',phase=a.phase,scene=a.scene,episodes=[],screens=[])
    def write():(a.out/'status.json').write_text(json.dumps(status,indent=2))
    write()
    try:
        base=ModelComponents(a);base.load();config=base.config()
        (a.out/'model_config.json').write_text(json.dumps(config,indent=2))
        for ep in eps:
            model=SeededModel(base,ep['model_seed']);folder=a.out/ep['id'];folder.mkdir()
            (folder/'episode.json').write_text(json.dumps(ep,indent=2))
            fingerprint=hashlib.sha256(json.dumps(dict(config=config,checkpoint_sha256=a.checkpoint_sha256,model_seed=ep['model_seed']),sort_keys=True).encode()).hexdigest()
            status['active']=ep['id'];write();rows,data,known=inputs(ep)
            (folder/'known_input_features.json').write_text(json.dumps(known,indent=2))
            if a.phase=='cost':
                ref=R/'runs'/f'kv_stage_v2_traincal_{a.scene}_01'/ep['id']/'reference'
                modes=['off','latent_only','kv_async','kv_late_sync']
                for block in range(3):
                    order=modes[block:]+modes[:block]
                    if (block+int(a.scene=='ancient-egypt'))%2:order=order[::-1]
                    for mode in order:
                        gc.collect();name=f'timing_{mode}_b{block}';status['active']=ep['id']+'/'+name;write()
                        result,_=screen(model,data,rows,folder/name,a.scene,ep['id'],'period4',mode,fingerprint,ref)
                        status['screens'].append(dict(name=str(folder/name),block=block,**result));write()
                status['episodes'].append(dict(episode=ep,labels=[]));write();continue
            reference(model,data,rows,folder/'reference')
            result,drafts=screen(model,data,rows,folder/'capture',a.scene,ep['id'],'period4','kv_async',fingerprint,folder/'reference',capture=True)
            status['screens'].append(dict(name=str(folder/'capture'),block=None,**result));write()
            check_draft(model,data,rows,drafts[36],folder/'draft_check.json');del drafts
            labels=[]
            for anchor in ([36] if a.phase=='preflight' else protocol['anchors']):
                status['active']=ep['id']+f'/label_{anchor}';write();gc.collect()
                labels.append(paired_label(model,data,rows,anchor,folder/f'label_{anchor}'))
                (folder/'labels.json').write_text(json.dumps(labels,indent=2))
            status['episodes'].append(dict(episode=ep,labels=labels));write();del data
        status.update(status='completed',active=None);write()
    except BaseException:status.update(status='failed',error=traceback.format_exc());write();raise
if __name__=='__main__':main()
