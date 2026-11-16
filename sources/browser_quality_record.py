"""E0 instrumentation integration: logs proxies; does not label correct visual actions."""
import json,time,argparse
from pathlib import Path
from playwright.sync_api import sync_playwright
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--duration',type=float,default=45);p.add_argument('--actions',type=Path,required=True);p.add_argument('--cadence-diagnostic',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
INIT=r"""
window.researchLog=[];
const emit=(kind,data)=>window.researchLog.push({kind,browser_ms:performance.now(),...data});
const OldWS=window.WebSocket;
window.WebSocket=class extends OldWS {
 constructor(...args){super(...args);this.addEventListener('message',e=>{try{const msg=JSON.parse(e.data);emit('server_message',{message:msg});}catch{}});}
 send(data){let message;try{message=JSON.parse(data);}catch{message=data;}emit('input_send',{message});return super.send(data);}
};
const researchPeers=new Set();
const NativePeer=window.RTCPeerConnection;
window.RTCPeerConnection=class extends NativePeer {
 constructor(...args){super(...args);researchPeers.add(this);}
};
let researchQualityBusy=false;
window.researchQualitySnapshot=async function(){
 if(researchQualityBusy)return;
 researchQualityBusy=true;
 const requested=performance.now();
 try {
  const v=document.querySelector('#video');
  if(v){
   const q=v.getVideoPlaybackQuality();
   emit('playback_quality',{sample_requested_ms:requested,quality:{creationTime:q.creationTime,totalVideoFrames:q.totalVideoFrames,droppedVideoFrames:q.droppedVideoFrames,corruptedVideoFrames:q.corruptedVideoFrames},readyState:v.readyState,currentTime:v.currentTime});
  }
  for(const pc of researchPeers){
   if(pc.signalingState==='closed'){researchPeers.delete(pc);continue;}
   const stats=await pc.getStats();const inbound=[];
   stats.forEach(x=>{if(x.type==='inbound-rtp'&&(x.kind==='video'||x.mediaType==='video'))inbound.push({...x});});
   emit('rtc_inbound_video_stats',{sample_requested_ms:requested,reports:inbound});
  }
 }catch(error){emit('playback_quality_error',{message:String(error)});}
 finally{researchQualityBusy=false;}
};
setInterval(()=>{void window.researchQualitySnapshot();},1000);
const oldFrame=HTMLVideoElement.prototype.requestVideoFrameCallback;
HTMLVideoElement.prototype.requestVideoFrameCallback=function(callback){return oldFrame.call(this,(now,meta)=>{emit('frame_present',{now,meta:{...meta}});const begin=performance.now();callback(now,meta);if(window.researchCadence)emit('callback_cost',{duration_ms:performance.now()-begin});});};
"""
with sync_playwright() as p:
 b=p.chromium.launch(headless=True,args=['--autoplay-policy=no-user-gesture-required']);page=b.new_page(viewport={'width':1280,'height':800});errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)));page.add_init_script(INIT)
 if a.cadence_diagnostic:page.add_init_script("window.researchCadence=true;function track(t){window.researchLog?.push({kind:'raf',browser_ms:performance.now(),now:t});requestAnimationFrame(track);}requestAnimationFrame(track);")
 for attempt in range(90):
  try:page.goto('http://127.0.0.1:8025/',timeout=3000);break
  except Exception:
   if attempt==89:raise
   time.sleep(2)
 calibration=[]
 def calibrate(phase):
  for _ in range(12):
   t0=time.perf_counter_ns();x=page.evaluate('performance.now()');t1=time.perf_counter_ns()
   calibration.append(dict(phase=phase,host_start_ns=t0,host_end_ns=t1,browser_ms=x,offset_ns=(t0+t1)/2-x*1e6,uncertainty_ns=(t1-t0)/2))
 calibrate('before');page.select_option('#mode','model');page.click('#play')
 try:
  page.wait_for_function('document.querySelector("#video").videoWidth>0',timeout=120000);page.click('#surface')
  page.wait_for_function('document.pointerLockElement!==null',timeout=10000)
  page.evaluate(r"""(actions) => {
   const base=performance.now();
   for(const [delay,type,code] of actions)setTimeout(()=>{researchLog.push({kind:'input_inject',browser_ms:performance.now(),planned_ms:base+delay,type,code});document.dispatchEvent(new KeyboardEvent(type,{code,bubbles:true}));},delay);
  }""",json.loads(a.actions.read_text()))
  deadline=time.monotonic()+a.duration;interval=0
  while time.monotonic()<deadline:
   page.wait_for_timeout(min(30000,max(0,(deadline-time.monotonic())*1000)));interval+=1;calibrate(f"during_{interval}")
  calibrate('after')
  page.evaluate('async()=>{await window.researchQualitySnapshot();}')
  # Transfer one JSON string: Playwright's nested-object wire representation
  # otherwise expands hundreds of thousands of telemetry objects during export.
  result=json.loads(page.evaluate('JSON.stringify({events:researchLog,debug:castleDebug(),video:document.querySelector("#video").getVideoPlaybackQuality().totalVideoFrames,export_browser_ms:performance.now()})'))
  result.update(clock_calibration=calibration,page_errors=errors,scope='Development browser telemetry diagnostic; callback log plus1Hz playback quality and RTC counters. Counter snapshots do not reconstruct missed-frame timestamps or establish physical photons/visual correctness.',browser_version=b.version)
  (a.out/'raw.json').write_text(json.dumps(result));page.screenshot(path=str(a.out/'final.png'))
  print(json.dumps(dict(events=len(result['events']),video_frames=result['video'],errors=errors)),flush=True)
 finally:
  page.evaluate('document.exitPointerLock?.()')
  if page.locator('#stop').is_enabled():page.evaluate('document.querySelector("#stop").click()')
  b.close()
