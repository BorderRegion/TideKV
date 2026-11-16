"""Native-engine/browser lifecycle-only integration pilot; not efficacy confirmation."""
import datetime,json,os,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
from launch_facts import capture,digest_file
R=Path('/home/ws/work/kv_video_exp');D=R/'research'
B=R/'runs/online_two_step_refresh_pilot_01';B.mkdir(exist_ok=False)
actions=[[10000,'keydown','KeyW'],[30000,'keydown','KeyD'],[35000,'keyup','KeyD'],[45000,'keydown','KeyA'],[50000,'keyup','KeyA'],[70000,'keyup','KeyW']]
(B/'actions.json').write_text(json.dumps(actions,indent=2))
protocol=dict(scenes=['racing','ancient-egypt'],policies=['baseline','period4'],fps=60,duration_s=90,model_seed=42,raw_steps=[1000,500],
 scope='Native engine, independent browser wall-clock key injection, official model push and WebRTC output. Lifecycle-only integration pilot. No action prediction, no ROB, no Q qualification. Native engine seed not controlled; same input schedule does not prove identical trajectories. One run per scene/policy, no paired-efficacy claim.',
 gate='After independent two-step audit:136 main cases and128 in-flight recovery points.',
 acceptance='Browser/session no errors, six input injections, model passes warmup, every requested chunk advances exactly once, expected periodic decisions, valid observation counters. Perceptual correctness unresolved.',
 source_sha256={n:digest_file(D/n) for n in ['serve_online_two_step_refresh.py','run_online_two_step_refresh_pilot.py','kv_checkpoint_cost_replay.py','browser_quality_record.py','analyze_browser.py','analyze_long_baseline.py','analyze_browser_quality.py']})
(B/'protocol.json').write_text(json.dumps(protocol,indent=2))
status=dict(status='waiting_for_two_step_audit',pid=os.getpid(),runs=[])
def write():(B/'status.json').write_text(json.dumps(status,indent=2))
write()
try:
 while True:
  parent=json.loads((R/'runs/rob_two_step_batch_01/status.json').read_text())
  assert parent['status']!='failed',parent.get('error')
  path=R/'runs/rob_two_step_batch_01/analysis.json'
  if path.exists():
   gate=json.loads(path.read_text());assert gate['status']=='audited_complete' and gate['main_cases']==136
   break
  time.sleep(30)
 status['status']='running';write()
 for scene in protocol['scenes']:
  for policy in protocol['policies']:
   name=f'online_two_step_refresh_{scene}_{policy}_pilot_01';out=R/'runs'/name;audit_dir=R/'runs'/f'{name}_adapter'
   env=os.environ.copy();env.update(STUDIO_WEBRTC_PYTHON=str(R/'native/bin/python'),LD_LIBRARY_PATH=str(R/'native/lib'),
    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',STUDIO_WEBRTC_FRAME_PACING='burst',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',
    STUDIO_MEDIA_MAXRATE_KBPS='2500',KV_MODEL_SEED='42',KV_REFRESH_POLICY=policy,KV_REFRESH_AUDIT_DIR=str(audit_dir))
   for k in ['KV_STAGE_TRACE','KV_INPUT_TRACE','KV_VISUAL_TRACE','KV_DISPLAY_QUEUE_FILE','KV_ONLINE_MODE']:env.pop(k,None)
   launch=dict(run_id=name,scene=scene,phase='dev_native_integration',policy=policy,model_seed=42,native_engine_seed=None,
    source_sha256=protocol['source_sha256'],protocol_sha256=digest_file(B/'protocol.json'),actions_sha256=digest_file(B/'actions.json'),
    research_commit_at_launch=subprocess.check_output(['git','rev-parse','HEAD'],cwd=D,text=True).strip(),launch_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
   launch.update(capture(R,scene,name));(R/'runs/launch_records'/f'{name}.json').write_text(json.dumps(launch,indent=2))
   with (R/'logs'/f'{name}_server.log').open('w') as log:
    server=subprocess.Popen([sys.executable,str(D/'serve_online_two_step_refresh.py'),'--resources',str(R/'resources'),'--scene',scene,
     '--preset','rtx5080-sage','--steps','1000,500','--first-steps','1000,500','--fps','60','--runtime',str(R/'runs'/f'{name}_server')],cwd=R/'src/Matrix-Game-4',env=env,stdout=log,stderr=subprocess.STDOUT)
    status.update(active_run=name,server_pid=server.pid);write()
    try:
     with (R/'logs'/f'{name}_browser.log').open('w') as blog:
      browser=subprocess.Popen([str(R/'.browser/bin/python'),str(D/'browser_quality_record.py'),'--duration','90','--actions',str(B/'actions.json'),'--out',str(out)],env=env,stdout=blog,stderr=subprocess.STDOUT)
      status['browser_pid']=browser.pid;write();assert browser.wait()==0,f'Browser failed:{name}'
     deadline=time.monotonic()+30
     while True:
      with urllib.request.urlopen('http://127.0.0.1:8025/api/status',timeout=3) as response:closing=json.load(response)
      if closing['active'] is None:break
      if time.monotonic()>=deadline:raise RuntimeError('Session did not close')
      time.sleep(.25)
    finally:
     server.terminate()
     try:server.wait(timeout=30)
     except subprocess.TimeoutExpired:server.kill();server.wait()
   files=[p for p in audit_dir.glob('*.json') if not p.name.endswith('_decisions.json')];assert len(files)==1
   audit=json.loads(files[0].read_text());assert audit['policy']==policy and not audit['failed'] and audit['initialized'] and audit['raw_steps']==[1000,500]
   assert 32<audit['final_index']<audit['model_max_latents'] and audit['pushes']==audit['final_index']
   decisions=json.loads((audit_dir/f"{audit['session_id']}_decisions.json").read_text())
   if policy=='period4':
    assert [x['chunk'] for x in decisions]==list(range(32,audit['final_index']))
    assert all(x['refresh']==((x['chunk']-32)%4==0) for x in decisions)
   else:assert decisions==[]
   for script,args in [('analyze_browser.py',[str(out)]),('analyze_long_baseline.py',[str(out),'--duration','90','--fps','60','--actions',str(B/'actions.json')]),('analyze_browser_quality.py',[name])]:
    subprocess.run([sys.executable,str(D/script),*args],check=True)
   observation=json.loads((out/'observation_summary.json').read_text());assert not observation['page_errors'] and observation['counts']['input_inject']==6
   session=json.loads((R/'runs'/f'{name}_server'/f"session-{audit['session_id']}.json").read_text());assert session.get('error') is None
   value=dict(run_id=name,scene=scene,policy=policy,adapter_audit=audit,observation_sha256=digest_file(out/'observation_summary.json'),session=session)
   (out/'integration_validation.json').write_text(json.dumps(value,indent=2));status['runs'].append(value);write()
 status.update(status='completed',active_run=None,server_pid=None,browser_pid=None);write()
except BaseException:
 status.update(status='failed',error=traceback.format_exc());write();raise
