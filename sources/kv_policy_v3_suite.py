"""Actual adaptive KV refresh, numerical comparisons, ROB capacity and deadlines."""
import argparse,gc,hashlib,json,subprocess,time,traceback
from pathlib import Path
import numpy as np,torch
from PIL import Image
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.preprocessing import frames_to_tensor
from kv_stage_v2_suite import SeededModel,noise_for,push,state
from kv_policy_v3_common import Schedule,schedule,summarize_input
from kv_policy_v3_runtime import AdaptivePolicy,LagHistory,semantics
from kv_lag_observer_v3 import LagObserver
from kv_early_host_pipeline import PublishPipeline
from kv_policy_v3_collect import save_outputs
from rob_multistep_policy_journal import CandidateJournal
from rob_multistep_journal import reject_unpublished_suffix
from long_state_stress import digest
from launch_facts import digest_file
R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/kv_policy_v3_batch_01'

def inputs(ep,new):
 p=R/'datasets'/('kv_policy_v3' if new else 'kv_stage_v2')/ep['id'];assert (p/'COMPLETE.json').exists()
 rows=[json.loads(x) for x in (p/'chunks.jsonl').read_text().splitlines()];assert len(rows)==97
 data=[frames_to_tensor([Image.fromarray(x) for x in np.load(p/f'chunk_{i:03}.npy')]) for i in range(97)]
 return rows,data

def export_video(outputs,p):
 cmd=['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','864x480','-r','40','-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','23','-pix_fmt','yuv420p',str(p)]
 process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 try:
  for _,_,rgb in outputs:process.stdin.write(rgb.numpy().tobytes())
 finally:process.stdin.close()
 assert process.wait()==0

def reference(model,data,rows,choices,out,save_arrays=False,video=False):
 out.mkdir();s=model.stream(profile=False);hook=None;outputs=[]
 try:
  noise=noise_for(s,rows)
  for i in range(97):
   if i==32:hook=Schedule(s,choices)
   c=push(s,data,rows,noise,i);outputs.append((i,c.latent.cpu().clone(),c.rgb.clone()))
  save_outputs(out,outputs,s,model,hook)
  if save_arrays:
   # Full-refresh reference only. CPU arrays and encoding are outside all timers.
   np.savez_compressed(out/'latents.npz',values=torch.stack([x[1] for x in outputs]).float().numpy())
   np.save(out/'rgb.npy',torch.cat([x[2] for x in outputs]).numpy())
  if video:export_video(outputs,out/'video.mp4')
  return outputs if save_arrays else None
 finally:
  if hook:hook.close()
  s.close()

def numeric(outputs,reference_outputs):
 values=[]
 for (j,lat,rgb),(k,target,truth) in zip(outputs,reference_outputs):
  assert j==k
  if j<32:continue
  x=lat.float().cpu();y=target.float();assert torch.isfinite(x).all()
  error=float((x-y).square().mean().sqrt()/(y.square().mean().sqrt()+1e-8))
  pixels=float((rgb.float()-truth.float()).square().mean().sqrt()/255)
  values.append(dict(chunk=j,latent_relative_rmse=error,rgb_rmse=pixels))
 return dict(latent_mean=float(np.mean([x['latent_relative_rmse'] for x in values])),latent_max=max(x['latent_relative_rmse'] for x in values),rgb_mean=float(np.mean([x['rgb_rmse'] for x in values])),rgb_max=max(x['rgb_rmse'] for x in values),rows=values)

def run_case(model,data,rows,ep,method,out,reference_outputs,trained=None,threshold=None,capacity=2,paced=False,video=False,recovery=None):
 out.mkdir();s=model.stream(profile=False);hook=None;observer=None;outputs=[]
 try:
  noise=noise_for(s,rows)
  for i in range(32):c=push(s,data,rows,noise,i);outputs.append((i,c.latent,c.rgb))
  fingerprint=hashlib.sha256(json.dumps(dict(config=model.config(),checkpoint_sha256=model.experiment_checkpoint_sha256,seed=ep['model_seed'],models=digest_file(B/'models.json')),sort_keys=True).encode()).hexdigest()
  if trained is not None:
   if 'previous_refine_rel' in trained['columns']:observer=LagHistory(str(out),fingerprint) if recovery is not None else LagObserver(str(out),fingerprint)
   previous=summarize_input(data[31],None)[1]
   hook=AdaptivePolicy(s,ep['scene'],trained,threshold,previous,observer)
   callback=lambda stream,j:hook.decide(stream,j,data[j])
  else:hook=Schedule(s,schedule(ep,method.removeprefix('native_')));callback=None
  native=method.startswith('native_')
  pipe=None if native else PublishPipeline(s,capacity,'overlap',observer,callback)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();published=[];recoveries=[]
  def take():
   result=pipe.take();outputs.append(result);published.append(dict(chunk=result[0],time=time.perf_counter()))
   if recovery is not None:observer.publish(result[0])
  i=32
  if native:
   while i<97:
    if paced:
     while time.perf_counter()<start+(i-32)*4/60:time.sleep(.0002)
    c=push(s,data,rows,noise,i);outputs.append((i,c.latent,c.rgb));published.append(dict(chunk=i,time=time.perf_counter()));i+=1
  elif recovery is not None:
   assert not paced and observer is not None;accepted=recovery
   while i<97:
    if i in {40,53,72,85}:
     saved=[];aux=[];point=i
     for j in range(i,i+capacity):
      while not pipe.can_admit():time.sleep(.0002)
      assert hook.pending is None
      saved.append(CandidateJournal(s,model.gen,pipe.decode,hook));aux.append(observer.checkpoint());pipe.enqueue(data[j],rows[j]['frame_start'],noise[j])
     for _ in range(accepted):take()
     inflight=sum(not t['copied'].query() or not t['clean'].query() for t in pipe.queue);rejected=[t['chunk'] for t in pipe.queue]
     discarded=reject_unpublished_suffix(pipe,saved[accepted:]);marker=torch.cuda.Event();marker.record();restore_pending=not marker.query();observer.rollback(aux[accepted],rejected)
     assert s.index==point+accepted and observer.epoch==pipe.pool.epoch
     for task in discarded:
      try:ok=pipe.pool.commit(task['ticket'],accept=lambda _:True,new_history='invalid')
      except ValueError:ok=False
      assert not ok
     recoveries.append(dict(point=point,capacity=capacity,accepted=accepted,inflight=inflight,restore_pending=restore_pending,rejected_chunks=rejected));del saved,aux;i+=accepted
    while not pipe.can_admit():time.sleep(.0002)
    pipe.enqueue(data[i],rows[i]['frame_start'],noise[i]);take();i+=1
   assert len(recoveries)==4 and all(x['inflight']>0 and x['restore_pending'] for x in recoveries)
  else:
   while i<97 or pipe.queue:
    if pipe.queue and pipe.queue[0]['copied'].query():take();continue
    arrived=not paced or time.perf_counter()>=start+(i-32)*4/60
    if i<97 and arrived and pipe.can_admit():pipe.enqueue(data[i],rows[i]['frame_start'],noise[i]);i+=1
    else:time.sleep(.0002)
  torch.cuda.synchronize();elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()
  if pipe:pipe.close()
  save_outputs(out,outputs,s,model,hook)
  (out/'decision_semantics.json').write_text(json.dumps(semantics(hook.records),sort_keys=True))
  (out/'pipeline_records.json').write_text(json.dumps(pipe.records if pipe else published,indent=2))
  (out/'auxiliary_final_state.json').write_text(json.dumps(dict(last_clean=hook.last_clean,previous_input=None if trained is None else digest(hook.previous),previous_refine=None if observer is None else digest(observer.current.previous_refine if recovery is not None else observer.previous_refine)),sort_keys=True))
  if observer:(out/'signals.json').write_text(json.dumps(observer.finish(),indent=2))
  metrics=numeric(outputs,reference_outputs);(out/'numeric.json').write_text(json.dumps(metrics,indent=2))
  assert len(hook.records)==65
  result=dict(status='completed',episode_id=ep['id'],scene=ep['scene'],method=method,capacity=capacity,paced60=paced,native_push=native,wall_seconds=elapsed,fps=260/elapsed,peak_allocated=peak,max_occupancy=pipe.max_occupancy if pipe else 1,clean_passes=sum(x['refresh'] for x in hook.records),numeric={k:v for k,v in metrics.items() if k!='rows'},recovery=recoveries,
   scope='32warmup+65measured; input-summary,signal,prediction,refresh and GPU drain included. Preprocessing model inputs common/excluded; CPU metrics/hash/video after timing. Numerical comparison is not compositeQ. Recovery is correctness only.')
  if paced:
   late=[max(0.,x['time']-(start+(x['chunk']-31)*4/60)) for x in published]
   result['deadline']=dict(on_time_blocks=sum(x==0 for x in late),blocks=65,p95_lateness_ms=float(np.quantile(late,.95)*1000),max_lateness_ms=max(late)*1000,scope='Synthetic60FPS input arrivals and CPU RGB ownership; not display or quality-qualified frames.')
  if recovery is not None:result['stale_signal_reads_rejected']=sum(x['rejected_reads'] for x in observer.invalidations)
  (out/'status.json').write_text(json.dumps(result,indent=2))
  if video:export_video(outputs,out/'video.mp4')
  return result
 finally:
  if hook:hook.close()
  s.close()

def exact(out,ref,adaptive=True):
 names=['outputs.jsonl','final_state.json']+(['decision_semantics.json','auxiliary_final_state.json'] if adaptive else [])
 result={n:(out/n).read_bytes()==(ref/n).read_bytes() for n in names};assert all(result.values()),result
 (out/'exact.json').write_text(json.dumps(dict(reference=str(ref),checks=result),indent=2))

def main():
 p=argparse.ArgumentParser();add_model_arguments(p);p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',choices=['calibrate','confirm'],required=True);p.add_argument('--checkpoint-sha256',required=True)
 a=p.parse_args();resolve_model_arguments(a);assert tuple(a.steps)==(1000,500);a.out.mkdir();protocol=json.loads((D/'kv_policy_v3_protocol.json').read_text())
 trained=json.loads((B/'models.json').read_text());frozen=json.loads((B/'frozen_policy.json').read_text()) if a.phase=='confirm' else None
 eps=[e for e in (protocol['episodes'] if frozen else protocol['development_episodes']) if e['scene']==a.scene and (frozen or e['split']=='calibration')]
 status=dict(status='running',scene=a.scene,phase=a.phase,cases=[],references=[],recoveries=[])
 def write():(a.out/'status.json').write_text(json.dumps(status,indent=2))
 write()
 try:
  base=ModelComponents(a);base.load();base.experiment_checkpoint_sha256=a.checkpoint_sha256;(a.out/'model_config.json').write_text(json.dumps(base.config(),indent=2))
  for ep in eps:
   model=SeededModel(base,ep['model_seed']);rows,data=inputs(ep,bool(frozen));folder=a.out/ep['id'];folder.mkdir();(folder/'episode.json').write_text(json.dumps(ep,indent=2));status['active']=ep['id']+'/reference';write()
   targets=reference(model,data,rows,schedule(ep,'p1'),folder/'full_reference',save_arrays=True,video=bool(frozen))
   methods=['p1','p2','p4','p8']+(list(trained['models'])+['native_p1','native_p4'] if frozen else [f'{g}_q{q}' for g in trained['models'] for q in range(4)])
   first={}
   for block in range(3 if frozen else 1):
    order=methods[block:]+methods[:block]
    if (block+int(ep['scene']=='ancient-egypt'))%2:order=order[::-1]
    for method in order:
     status['active']=ep['id']+f'/{method}_b{block}';write();gc.collect()
     group=method if frozen else method.rsplit('_q',1)[0];m=trained['models'].get(group)
     threshold=None if m is None else frozen['thresholds'][group][a.scene] if frozen else trained['thresholds'][a.scene][int(method.rsplit('_q',1)[1])]
     out=folder/f'{method}_b{block}';result=run_case(model,data,rows,ep,method,out,targets,m,threshold,video=bool(frozen and block==0 and method!='p1' and not method.startswith('native_')))
     if block==0:
      first[method]=out;ref=folder/f'replay_{method}'
      choices={x['chunk']:x['refresh'] for x in json.loads((out/'decisions.json').read_text())};reference(model,data,rows,choices,ref)
      exact(out,ref,False);status['references'].append(dict(episode=ep['id'],method=method,path=str(ref),scope='Offline schedule replay through official push, not an online baseline.'))
     else:exact(out,first[method])
     status['cases'].append(dict(folder=str(out),block=block,**result));write()
   if frozen:
    for fixed in ['p1','p4']:exact(first['native_'+fixed],first[fixed])
    group='context_lag';m=trained['models'][group];threshold=frozen['thresholds'][group][a.scene]
    for block in range(3):
     for cap in ([1,4] if block%2==0 else [4,1]):
      out=folder/f'lag_cap{cap}_b{block}';status['active']=str(out);write();gc.collect();result=run_case(model,data,rows,ep,group,out,targets,m,threshold,capacity=cap);exact(out,first[group]);status['cases'].append(dict(folder=str(out),block=block,**result));write()
    if ep['index']==8:
     for method in methods:
      m=trained['models'].get(method);threshold=None if m is None else frozen['thresholds'][method][a.scene]
      out=folder/f'{method}_paced60';status['active']=str(out);write();gc.collect();result=run_case(model,data,rows,ep,method,out,targets,m,threshold,paced=True);exact(out,first[method]);status['cases'].append(dict(folder=str(out),block=None,**result));write()
     for cap,accepted in [(2,0),(4,3)]:
      group='context_lag';out=folder/f'lag_recovery_c{cap}_a{accepted}';status['active']=str(out);write();gc.collect();result=run_case(model,data,rows,ep,group,out,targets,trained['models'][group],frozen['thresholds'][group][a.scene],capacity=cap,recovery=accepted);exact(out,first[group])
      fs=lambda p:{x['identity']['chunk']:x['features'] for x in json.loads((p/'signals.json').read_text())['rows']}
      assert fs(out)==fs(first[group]);status['recoveries'].append(dict(folder=str(out),**result));write()
   del targets,data
  status.update(status='completed',active=None);write()
 except BaseException:status.update(status='failed',error=traceback.format_exc());write();raise
if __name__=='__main__':main()
