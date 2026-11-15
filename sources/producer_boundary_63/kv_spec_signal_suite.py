"""Shadow self-draft signal cost and paired marginal clean-KV interventions.

No quality-calibrated acceptance and no speedup claim from speculative decoding.
"""
import argparse,gc,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.preprocessing import frames_to_tensor
from encoder_fork import encoder_state,decoder_state
from long_state_stress import digest
from kv_checkpoint_cost_replay import PeriodicRefresh
from rob_signal_pipeline import PublishPipeline
from spec_signal_observer import SelfDraftObserver
from launch_facts import digest_file

R=Path('/home/ws/work/kv_video_exp')
ANCHORS=list(range(36,92,5))

def state(s,model):
    torch.cuda.synchronize()
    return digest(dict(kv=s.kv,cross=s.xc,sage=[vars(w) for w in model.gen._windows.values()],
        encoder=encoder_state(s.vae),decoder=decoder_state(s.vae),initial_rng=s.initial_rng.get_state(),
        racing_rng=s.racing_rng.get_state(),renoise_rng=s.renoise_rng.get_state(),index=s.index,frame=s.frame,
        sink_offset=s.sink_offset,max_latents=s.max_latents,context=s.context))

def inputs(scene,regime):
    p=R/'datasets'/f'e5_{scene}_{regime}_97'
    rows=[json.loads(x) for x in (p/'chunks.jsonl').read_text().splitlines()]
    prepared=[frames_to_tensor([Image.fromarray(x) for x in np.load(p/f'chunk_{i:03}.npy')]) for i in range(97)]
    # These summaries only inspect already-arrived current/past inputs.
    features=[];previous=None
    for i,x in enumerate(prepared):
        sample=x[:, :, ::32, ::32].float()
        features.append(dict(input_rms=float(sample.square().mean().sqrt()),
            input_change=0. if previous is None else float((sample.mean(0)-previous).square().mean().sqrt())))
        previous=sample.mean(0)
    return rows,prepared,features

def noise_for(s,rows):return [torch.randn(s.shape,generator=torch.Generator().manual_seed(x['noise_seed'])) for x in rows]
def push(s,data,rows,noise,i):return s.push(data[i],frame_start=rows[i]['frame_start'],initial_noise=noise[i],on_rgb=lambda _:None)

def screen(model,data,rows,out,scene,regime,policy,mode,fingerprint,capture=False):
    out.mkdir();s=model.stream(profile=False);hook=pipe=observer=None
    try:
        noise=noise_for(s,rows);outputs=[]
        for i in range(32):
            c=push(s,data,rows,noise,i);outputs.append((i,c.latent,c.rgb))
        if policy=='period4':hook=PeriodicRefresh(s,4)
        if mode!='off':
            observer=SelfDraftObserver(str(out),fingerprint,mode)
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
        ref=R/'runs'/f'rob_two_step_ref_{scene}_{regime}_01'/f'reference_{policy}'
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

def check_draft(model,data,rows,target,out):
    s=model.stream(profile=False);hook=None
    try:
        noise=noise_for(s,rows)
        for i in range(36):
            if i==32:hook=PeriodicRefresh(s,4)
            push(s,data,rows,noise,i)
        s.steps=s.steps[:1]
        c=push(s,data,rows,noise,36);got=c.latent.cpu()
        assert torch.equal(got,target), 'First prediction differs from native one-step on identical history'
        record=dict(chunk=36,equal=True,actual=digest(got),draft=digest(target),
            scope='Native one-step at anchor36 after identical two-step warmup/history; not a full one-step trajectory or quality certification.')
        out.write_text(json.dumps(record,indent=2));return record
    finally:
        if hook:hook.close()
        s.close()

class Intervention(PeriodicRefresh):
    def __init__(self,s,anchor,refresh):
        self.anchor=anchor;self.force=refresh;super().__init__(s,4)
    def forward(self,latent,timestep,control,position,kv_only=False):
        if not kv_only:return self.original(latent,timestep,control,position,kv_only=False)
        chunk=position-self.s.sink_offset
        refresh=self.force if chunk==self.anchor else (chunk-32)%4==0
        self.records.append(dict(chunk=chunk,refresh=refresh,intervention=chunk==self.anchor))
        if refresh:return self.original(latent,timestep,control,position,kv_only=True)

def branch(model,data,rows,anchor,refresh,out):
    out.mkdir();s=model.stream(profile=False);hook=None
    try:
        noise=noise_for(s,rows);prefix=hashlib.sha256();latents=[];rgb=[]
        for i in range(anchor+5):
            if i==32:hook=Intervention(s,anchor,refresh)
            if i==anchor:
                before=state(s,model)
                (out/'before_state.json').write_text(json.dumps(before,sort_keys=True))
            c=push(s,data,rows,noise,i)
            record=dict(chunk=i,latent=digest(c.latent),rgb=digest(c.rgb))
            if i<anchor:prefix.update(json.dumps(record,sort_keys=True).encode())
            else:
                latents.append(c.latent.cpu().clone());rgb.append(c.rgb.clone())
                if i==anchor:current=record
        torch.cuda.synchronize()
        np.savez_compressed(out/'latents.npz',values=torch.stack(latents).float().numpy())
        record=dict(anchor=anchor,refresh=refresh,prefix_sha256=prefix.hexdigest(),current=current,decisions=hook.records,
            scope='Offline paired intervention; identical prefix, one forced clean decision then fixed period4. Future inputs only supply offline labels. Not live-time performance or perceptual Q.')
        (out/'record.json').write_text(json.dumps(record,indent=2))
        return record,latents,rgb
    finally:
        if hook:hook.close()
        s.close()

def paired_label(model,data,rows,anchor,out):
    out.mkdir();a,la,ra=branch(model,data,rows,anchor,True,out/'refresh')
    b,lb,rb=branch(model,data,rows,anchor,False,out/'reuse')
    assert a['prefix_sha256']==b['prefix_sha256'] and a['current']==b['current']
    assert (out/'refresh/before_state.json').read_bytes()==(out/'reuse/before_state.json').read_bytes()
    assert all(x==y for x,y in zip(a['decisions'],b['decisions']) if x['chunk']!=anchor)
    errors=[]
    for offset in range(1,5):
        x=la[offset].float();y=lb[offset].float()
        rms=float((x-y).square().mean().sqrt()/(x.square().mean().sqrt()+1e-8))
        pixels=float((ra[offset].float()-rb[offset].float()).square().mean().sqrt()/255)
        errors.append(dict(offset=offset,latent_relative_rmse=rms,rgb_rmse_0_1=pixels))
    value=dict(anchor=anchor,common_prefix_sha256=a['prefix_sha256'],same_before_state=True,same_current_output=True,
        errors=errors,horizon_max_latent_relative_rmse={str(h):max(x['latent_relative_rmse'] for x in errors[:h]) for h in [1,2,4]},
        scope='Marginal numerical effect of one clean-KV refresh from identical state; not calibrated quality or guaranteed lifetime.')
    (out/'label.json').write_text(json.dumps(value,indent=2));return value

def main():
    p=argparse.ArgumentParser();add_model_arguments(p);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=['preflight','main'],required=True)
    p.add_argument('--signal-checkpoint-sha256');a=p.parse_args();resolve_model_arguments(a)
    assert tuple(a.steps)==(1000,500);a.out.mkdir(exist_ok=False)
    status=dict(status='running',phase=a.phase,scene=a.scene,screens=[],draft_checks=[],labels=[])
    def write():(a.out/'status.json').write_text(json.dumps(status,indent=2))
    write()
    try:
        model=ModelComponents(a);model.load();config=model.config();(a.out/'model_config.json').write_text(json.dumps(config,indent=2))
        checkpoint=a.signal_checkpoint_sha256 or digest_file(R/'resources/models'/a.scene/'model.safetensors')
        assert len(checkpoint)==64 and all(c in '0123456789abcdef' for c in checkpoint)
        fingerprint=hashlib.sha256(json.dumps(dict(config=config,checkpoint_sha256=checkpoint),sort_keys=True).encode()).hexdigest()
        all_data={regime:inputs(a.scene,regime) for regime in ['stable','abrupt']}
        modes=['off','async','late_sync'];blocks=range(1 if a.phase=='preflight' else 3)
        policies=['period4'] if a.phase=='preflight' else ['baseline','period4']
        for block in blocks:
            for policy in policies:
                order=modes[block:]+modes[:block]
                if policy=='period4':order=order[::-1]
                for mode in order:
                    name=f'timing_{policy}_{mode}_b{block}';status['active']=name;write();gc.collect()
                    rows,data,known=all_data['stable']
                    result,_=screen(model,data,rows,a.out/name,a.scene,'stable',policy,mode,fingerprint)
                    status['screens'].append(dict(name=name,block=block,**result));write()
        for regime in ['stable','abrupt']:
            rows,data,known=all_data[regime]
            (a.out/f'{regime}_known_input_features.json').write_text(json.dumps(known,indent=2))
            name=f'capture_{regime}';status['active']=name;write();gc.collect()
            result,drafts=screen(model,data,rows,a.out/name,a.scene,regime,'period4','async',fingerprint,capture=True)
            status['screens'].append(dict(name=name,block=None,**result));write()
            check=check_draft(model,data,rows,drafts[36],a.out/f'draft_check_{regime}.json')
            status['draft_checks'].append(dict(regime=regime,**check));write();del drafts
            for anchor in ([36] if a.phase=='preflight' else ANCHORS):
                name=f'label_{regime}_{anchor}';status['active']=name;write();gc.collect()
                value=paired_label(model,data,rows,anchor,a.out/name)
                status['labels'].append(dict(regime=regime,**value));write()
        status.update(status='completed',active=None);write()
    except BaseException:status.update(status='failed',error=traceback.format_exc());write();raise

if __name__=='__main__':main()
