"""CPU-only final77 bridge supplement. Recompute from immutable report rows."""
import csv,datetime,hashlib,json,math,shutil,statistics,zipfile
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp');D=R/'research';O=R/'deliverables/TideKV_Final77_Supplement_83'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def gm(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
def csvwrite(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 a=read(R/'reports/TideKV_Default_Comparison_78/summary.json')
 b=read(R/'reports/TideKV_Transfer_81/summary.json')
 c=read(R/'reports/TideKV_Browser_82/summary.json')
 assert b['status']=='completed_independent_audit' and c['status']=='audited_complete'
 assert read(R/'runs/matrix_transfer_81/status.json')['status']=='completed'
 assert read(R/'runs/matrix_browser_82/status.json')['status']=='completed'
 assert not O.exists();O.mkdir(parents=True)
 for n in ['evidence','sources','tables','figures']:(O/n).mkdir()
 report_sources={
  'Default78_summary.json':R/'reports/TideKV_Default_Comparison_78/summary.json',
  'Transfer81_summary.json':R/'reports/TideKV_Transfer_81/summary.json',
  'Browser82_summary.json':R/'reports/TideKV_Browser_82/summary.json',
  'Transfer81_status.json':R/'runs/matrix_transfer_81/status.json',
  'Browser82_status.json':R/'runs/matrix_browser_82/status.json',
  'Method80.txt':D/'TideKV_Method_80.txt',
  'Method80.json':D/'TideKV_Method_80.json',
  'Measurement_Audit83.txt':D/'TideKV_Measurement_Audit_83.txt'}
 for n,p in report_sources.items():shutil.copyfile(p,O/'evidence'/n)
 sources=read(D/'Matrix_Browser_82_protocol.json')['source_sha256']
 for name,h in read(D/'Matrix_Default_Comparison_78_sources.json').items():
  assert name not in sources or sources[name]==h,name
  sources[name]=h
 for n in ['Matrix_Transfer_81_sources.json','Matrix_Browser_82_protocol.json','Matrix_Default_Comparison_78_sources.json','analyze_matrix_default_78.py','build_tidekv_supplement_83.py']:
  sources[n]=sha(D/n)
 for n,h in sources.items():
  assert sha(D/n)==h,n
  shutil.copyfile(D/n,O/'sources'/n)
 arms=[];contrasts=[];audit_records=[]
 for batch,x in [(78,a),(81,b)]:
  rows=[r for r in x['rows'] if r['timing_eligible']]
  for row in x['rows']:
   assert row['exact_outputs'] and row['exact_complete_state_after_retry']
   ns=row['ended_ns']-row['started_ns'];assert ns==row['elapsed_ns']
   assert abs(row['fps']-228e9/ns)<1e-12
  for arm in dict.fromkeys(r['arm'] for r in rows):
   group=[r for r in rows if r['arm']==arm]
   arms.append(dict(batch=batch,arm=arm,technical_runs=len(group),episodes=len({r['scene'] for r in group}),fps_geomean=gm(r['fps'] for r in group),fps_min=min(r['fps'] for r in group),fps_max=max(r['fps'] for r in group),journal_MiB_max=max(r['peak_journal_bytes'] for r in group)/2**20,allocated_GiB_min=min(r['peak_allocated'] for r in group)/2**30,allocated_GiB_max=max(r['peak_allocated'] for r in group)/2**30))
  for name,old in x['contrasts'].items():
   ca,ba=name.split('_vs_');pairs=[];per_episode={}
   for y in [r for r in rows if r['arm']==ca]:
    z=next(r for r in rows if (r['scene'],r['repeat'],r['arm'])==(y['scene'],y['repeat'],ba))
    pairs.append(z['elapsed_ns']/y['elapsed_ns']);per_episode.setdefault(y['scene'],[]).append(100*(pairs[-1]-1))
   if not pairs:continue
   pct=100*(gm(pairs)-1)
   assert abs(pct-old['geometric_mean_fps_percent'])<1e-10
   contrasts.append(dict(batch=batch,candidate=ca,baseline=ba,paired_runs=len(pairs),episodes=len(per_episode),geometric_mean_fps_change_percent=pct,min_pair_change_percent=100*(min(pairs)-1),max_pair_change_percent=100*(max(pairs)-1),min_episode_median_change_percent=min(statistics.median(v) for v in per_episode.values()),max_episode_median_change_percent=max(statistics.median(v) for v in per_episode.values())))
  for ent in x['audit']:
   for n,h in ent['sha256'].items():
    path=Path(ent['path'])/n;assert sha(path)==h,str(path)
    audit_records.append(dict(path=str(path),sha256=h,bytes=path.stat().st_size,batch=batch))
 browser=[]
 for r in c['runs']:
  assert r['audit']['rejected']==0 and not r['audit']['failed']
  assert r['clock']['common_offset_intersection_valid'] and r['clock']['width_ms']<=1
  browser.append(dict(visit=r['visit'],arm=r['arm'],host_fps=r['host_chunk_rate_fps'],received_fps=r['rtc_counters'][0]['received_fps'],software_callback_rate=r['callback_rate'],callback_gap_p95_ms=r['callback_gap_p95_ms'],callback_gap_max_ms=r['callback_gap_max_ms'],native_progress_ratio=r['native_simulation_progress_per_wall_second'],journal_MiB=r['audit']['peak_journal_bytes']/2**20,allocated_GiB=r['audit']['peak_allocated']/2**30,KV_checkpoint_payload_bytes=r['audit']['checkpoint_KV_payload_bytes'],RGB_ready_with_clean_pending=r['publication_while_clean_pending'],slot_wait_count=r['slot_wait_count']))
  root=R/'runs/matrix_browser_82'/r['id']
  for n,h in [('browser/raw.json',r['raw_sha256']),('adapter/attempts.json',r['attempts_sha256']),('server/session-'+r['audit']['session_id']+'.json',r['session_sha256'])]:
   path=root/n;assert sha(path)==h,str(path);audit_records.append(dict(path=str(path),sha256=h,bytes=path.stat().st_size,batch=82))
 assert len(browser)==8 and len([r for r in b['rows'] if r['timing_eligible']])==48
 csvwrite(O/'tables/service_arms.csv',arms);csvwrite(O/'tables/service_contrasts.csv',contrasts);csvwrite(O/'tables/browser.csv',browser)
 write(O/'evidence/raw_record_index.json',audit_records)
 input_identity=[]
 for ep in read(D/'Matrix_Transfer_81_protocol.json')['episodes']:
  root=R/'datasets/matrix_transfer_67'/ep
  manifest=read(root/'COMPLETE.json')
  assert sha(root/'chunks.jsonl')==manifest['chunks_sha256']
  input_identity.append(dict(episode=ep,path=str(root),manifest_sha256=sha(root/'COMPLETE.json'),chunks_sha256=manifest['chunks_sha256'],array_count=len(manifest['array_sha256'])))
 write(O/'evidence/input_identity.json',input_identity)
 configs={ep:read(R/'runs/matrix_transfer_81'/ep/'model_config.json') for ep in read(D/'Matrix_Transfer_81_protocol.json')['episodes']}
 write(O/'evidence/model_configs81.json',configs)
 live=[r for r in browser if r['arm']=='live_eager'];old=[r for r in browser if r['arm']=='borrowed_eager']
 measured81=[r for r in b['rows'] if r['timing_eligible']]
 times81={arm:statistics.mean(r['elapsed_ns'] for r in measured81 if r['arm']==arm) for arm in ('ordinary','wavefront','borrowed_eager','live_eager')}
 tw,to,tn=[times81[a] for a in ('wavefront','borrowed_eager','live_eager')]
 assert to>tn>tw
 attribution81=dict(mean_elapsed_ns=times81,old_net_protection_tax_percent=100*(to/tw-1),current_net_protection_tax_percent=100*(tn/tw-1),net_protection_tax_removed_percent=100*(to-tn)/(to-tw),old_tax_ms_per_4frame_block=(to-tw)/57e6,current_tax_ms_per_4frame_block=(tn-tw)/57e6,net_saved_ms_per_4frame_block=(to-tn)/57e6,scope='Post-hoc algebra of already frozen81 full-run integer times; arithmetic mean differences vs pure wavefront. This is net protection cost, not direct DMA timing or total FPS improvement.')
 write(O/'evidence/attribution81.json',attribution81)
 geometry=dict(K_or_V_block_bytes=30*405*24*128*2,codec_bytes=30481920,old_same_release_bytes=254430720,current_bytes=30481920)
 assert geometry['old_same_release_bytes']==3*geometry['K_or_V_block_bytes']+geometry['codec_bytes']
 geometry.update(journal_saved_percent=100*(1-30481920/254430720),normal57_KV_copy_saved_bytes=57*3*geometry['K_or_V_block_bytes'])
 summary=dict(schema='tidekv_final77_supplement83/v1',status='completed_audit',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),method='frozen77',sources_sha256={str(p):sha(p) for p in report_sources.values()},service_arms=arms,service_contrasts=contrasts,browser=browser,browser_descriptive_contrasts=c['descriptive_contrasts'],browser_protected_contrasts=c['protected_and_scheduling_contrasts'],geometry=geometry,attribution81=attribution81,transfer81=dict(retained=b['retained_rollouts'],timed=b['measured_rollouts'],recoveries=b['recoveries'],exact_output_chunks=b['output_chunks_compared'],callbacks=b['original_callbacks_verified'],slots_waited=b['measured_live_retirement_slot_waits']),browser82=dict(trials=8,current_native60_capacity_pass=all(r['host_fps']>=60 and r['native_progress_ratio']>=1 for r in live),current_fps_range=[min(r['host_fps'] for r in live),max(r['host_fps'] for r in live)],current_RGB_ready_with_clean_pending=sum(r['RGB_ready_with_clean_pending'] for r in live),current_slot_waits=sum(r['slot_wait_count'] for r in live)),raw_records_hashed=len(audit_records),new_human_labels=0,media_or_models_included=False,scope='78 and81 reported separately; no cross-batch performance addition or Q label transfer.82 native trajectories unpaired; two visits are descriptive. Software callback is not physical display or correct visual action. Exact executor proof does not itself establish absolute quality.')
 write(O/'summary.json',summary)
 (O/'README.txt').write_text('TideKV final77 supplement83\n\nThis small supplement extends existing Evidence68 and Closure72_r1. It includes frozen sources, protocols, summary tables and CPU audits; no model, video or tensor data. Raw paths/hashes are indexed in evidence/raw_record_index.json on the5080 host.\n\nExecution order (historical, DO NOT relaunch into existing directories): run_matrix_transfer_81.py -> independent analyze_matrix_transfer_81.py -> run_matrix_browser_82.py -> analyze_matrix_browser_82.py -> build_tidekv_supplement_83.py. The browser gate requires successful81. No adaptive retries. All model/engine resources were pre-existing and offline.\n\nMethod contracts and attribution: evidence/Method80.txt. 78 is the matched default comparison on e10;81 reuses existing67 e11/e12 for the final77 implementation with three technical repeats;82 is native60 racing two visits per arm on the same host headless browser. Different cohorts stay separate. No new labels or confidence policy.\n\nTo verify this package without GPU, hash every path in manifest.json. Service CSVs are recomputed from integer elapsed times in report rows. Figures show descriptive technical ranges, not population confidence intervals. The raw source evidence remains immutable.\n')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
 fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
 for ax,batch in zip(axes,[78,81]):
  rs=[x for x in contrasts if x['batch']==batch and x['candidate']=='live_eager']
  labels=[x['baseline'].replace('borrowed_eager','protected\n(shared release)').replace('ordinary','strong ordinary').replace('wavefront','pure wavefront').replace('native','default') for x in rs]
  vals=[x['geometric_mean_fps_change_percent'] for x in rs]
  ax.bar(range(len(rs)),vals,color='#177e89');ax.errorbar(range(len(rs)),vals,yerr=[[v-r['min_pair_change_percent'] for v,r in zip(vals,rs)],[r['max_pair_change_percent']-v for v,r in zip(vals,rs)]],fmt='none',ecolor='black',capsize=3)
  ax.set_xticks(range(len(rs)),labels,rotation=12);ax.axhline(0,color='black',linewidth=.8);ax.set_ylabel('Complete service FPS change (%)');ax.set_title(f'Batch {batch}: final77 vs baseline')
 fig.savefig(O/'figures/service.pdf');fig.savefig(O/'figures/service.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
 for ax,vals,ylabel,title in [(axes[0],[254430720/2**20,30481920/2**20],'Private GPU recovery log (MiB)','Recovery log: 88.02% smaller'),(axes[1],[attribution81['old_tax_ms_per_4frame_block'],attribution81['current_tax_ms_per_4frame_block']],'Net protection cost (ms / 4-frame block)','Net protection tax: 85.71% smaller')]:
  ax.bar(['Protected, shared release','TideKV77'],vals,color=['#888888','#177e89']);ax.set_ylabel(ylabel);ax.set_title(title)
 fig.savefig(O/'figures/journal.pdf');fig.savefig(O/'figures/journal.png',dpi=180);plt.close(fig)
 names=['ordinary','wavefront','borrowed_eager','live_eager'];labels=['Strong\nordinary','Pure\nwavefront','Old\nprotected','TideKV77']
 fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
 for ax,key,title in zip(axes,['host_fps','callback_gap_p95_ms'],['Host service FPS','Software callback gap P95 (ms)']):
  for visit,offset in [(0,-.17),(1,.17)]:
   rs={r['arm']:r for r in browser if r['visit']==visit};ax.bar([i+offset for i in range(4)],[rs[n][key] for n in names],width=.32,label=f'Visit {visit}')
  ax.set_xticks(range(4),labels);ax.set_ylabel(title);ax.legend()
  if key=='host_fps':ax.axhline(60,color='black',linestyle='--',linewidth=1)
 fig.savefig(O/'figures/browser.pdf');fig.savefig(O/'figures/browser.png',dpi=180);plt.close(fig)
 manifest={str(p.relative_to(O)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(O.rglob('*')) if p.is_file()}
 write(O/'manifest.json',manifest)
 for n,x in manifest.items():assert sha(O/n)==x['sha256']
 archive=O.with_suffix('.zip');assert not archive.exists()
 with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for p in sorted(O.rglob('*')):
   if p.is_file():z.write(p,arcname=str(p.relative_to(O.parent)))
 receipt=dict(status='verified',root=str(O),files=len(manifest)+1,payload_bytes=sum(p.stat().st_size for p in O.rglob('*') if p.is_file()),archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),summary_sha256=sha(O/'summary.json'),raw_records_hashed=len(audit_records),media_or_model_bytes=0)
 write(D/'TideKV_Supplement_83_receipt.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
