"""Collect only small derived evidence; raw runs/media stay on the GPU host."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

M = Path(__file__).resolve().parents[1]
launch = json.loads((M / 'evidence/TideKV_External_95_r45_launch.json').read_text())
analyzer = M / 'sources/analyze_deadline_live_95.py'
expected_analyzer = hashlib.sha256(analyzer.read_bytes()).hexdigest()
code = '''
import base64,gzip,hashlib,json,statistics,sys
from pathlib import Path
D=Path('/home/ws/work/kv_video_exp/research')
R=Path('/home/ws/work/kv_video_exp/runs/external_baseline95_r45_deadline_live')
expected=json.load(sys.stdin)
sys.path.insert(0,str(D))
assert hashlib.sha256((D/'analyze_deadline_live_95.py').read_bytes()).hexdigest()==expected['analyzer']
raw=(R/'status.json').read_bytes();x=json.loads(raw)
assert x['status']=='completed_deadline_live',x['status']
assert not Path('/proc/'+str(x['pid'])).exists(),'Wait for process exit before final collection'
assert x['protected_warmup_qualification_passed']
assert x['protocol_sha256']==expected['protocol']
for n,h in x['source_sha256'].items():
 assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h,('Source drift',n)
from analyze_deadline_live_95 import analyze,pct
analysis=analyze(x)
analysis.update(source=str(R/'status.json'),source_sha256=hashlib.sha256(raw).hexdigest(),analyzer_sha256=expected['analyzer'])
def save_new_or_equal(path,value):
 if path.exists():assert json.loads(path.read_text())==value,('Existing artifact differs',str(path))
 else:path.write_text(json.dumps(value,indent=2)+'\\n')
save_new_or_equal(R/'analysis.json',analysis)
rows=[]
for r in x['runs']:
 if not r['timing_eligible']:continue
 live=[c for c in r['chunks'] if c['input'] is not None]
 attempts=r['attempts'];rejects=[a for a in attempts if a['rejected']]
 assert all(a['input']['admitted_ns']<=a['cpu_ready_ns'] for a in attempts)
 row=dict(round=r['round'],arm=r['arm'],accepted_chunks=len(live),attempts=len(attempts),rejected_attempts=len(rejects),
  mean_cycle_ms_per_accepted_chunk=(r['drained_ns']-r['input_origin_ns'])/1e6/len(live),
  model_calls_per_accepted_chunk=r['model_calls_per_accepted_chunk'],
  input_dispatch_p95_ms=pct(r['input_dispatch_lag_ms'],95),
  mean_host_snapshot_enqueue_ms=statistics.mean(a['snapshot_enqueue_host_ms'] for a in attempts),
  mean_host_recovery_after_CPUready_ms=statistics.mean((a['recovery_finished_ns']-a['cpu_ready_ns'])/1e6 for a in rejects) if rejects else None,
  peak_allocated_bytes=r['peak_allocated_bytes'],peak_reserved_bytes=r['peak_reserved_bytes'],
  allocated_at_window_start=r['allocated_at_window_start'],
  publication_lag_mean_ms=statistics.mean((c['released_ns']-c['cpu_ready_ns'])/1e6 for c in live),
  publication_before_clean_enqueue=all(c['released_ns']<=c['clean_enqueue_started_ns'] for c in live),
  quality_video=r.get('quality_video'),quality_video_presentation=r.get('quality_video_presentation'))
 for component in ['input','snapshot','generation','copy_wait','recovery','maintenance']:
  values=[a['stream_interval_ms'][component] for a in attempts if component in a['stream_interval_ms']]
  row[component+'_stream_mean_ms']=statistics.mean(values) if values else None
  row[component+'_stream_total_ms_per_accepted_chunk']=sum(values)/len(live)
 row['accepted_generation_stream_mean_ms']=statistics.mean(a['stream_interval_ms']['generation'] for a in attempts if not a['rejected'])
 row['rejected_generation_stream_mean_ms']=statistics.mean(a['stream_interval_ms']['generation'] for a in rejects) if rejects else None
 rows.append(row)
components=dict(schema='external95_deadline_live_components/v1',source=str(R/'status.json'),source_sha256=hashlib.sha256(raw).hexdigest(),
 scope='Measured CUDA stream intervals include host launch gaps; they are not pure kernel time. Host recovery begins at CPU-ready and includes decision/restore completion. Different actual input sampling across arms limits causal matching; technical rounds only.',
 rows=rows)
save_new_or_equal(R/'components.json',components)
qualification=dict(schema='external95_deadline_live_receipt/v1',status=x['status'],pid=x['pid'],process_exited=True,
 raw_status_path=str(R/'status.json'),raw_status_bytes=len(raw),raw_status_sha256=hashlib.sha256(raw).hexdigest(),
 protocol_sha256=x['protocol_sha256'],source_sha256=x['source_sha256'],
 completed_arm_runs=len(x['runs']),protected_warmup_qualification_passed=True,
 warmup=[dict(arm=r['arm'],exact_to_TF=r.get('warmup_exact_to_TF'),forced_rejections=len(r['warmup_rejections']),
   total_new_torch_graphs=r['total_new_torch_graphs'],total_new_triton_kernels=r['total_new_triton_kernels']) for r in x['runs'] if r['round']==0],
 valid_measured_windows=sum(r['timing_eligible'] for r in x['runs']),
 final_updated_utc=x['updated_utc'],original_commit=x['original_commit'],quality_accepted=False,
 external_author_implementation=False,models_or_media_transfer_bytes=0)
out={}
for name,value in [('r45_live',analysis),('r45_components',components),('r45_receipt',qualification)]:
 b=(json.dumps(value,indent=2)+'\\n').encode()
 out[name]=dict(data=base64.b64encode(gzip.compress(b,mtime=0)).decode(),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
print(json.dumps(out))
'''
r = subprocess.run(['ssh', '-S', '/tmp/kv-model-5080.sock', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'kvlt-5080', 'python3 -c ' + shlex.quote(code)],
    input=json.dumps(dict(analyzer=expected_analyzer, protocol=launch['protocol_sha256'])), text=True, capture_output=True, timeout=45)
if r.returncode:
    raise RuntimeError(r.stderr[-5000:])
result = json.loads(r.stdout)
for name,item in result.items():
    b=gzip.decompress(base64.b64decode(item['data']))
    assert len(b)==item['bytes'] and hashlib.sha256(b).hexdigest()==item['sha256']
    p=M/'evidence'/('TideKV_External_95_'+name+'.json')
    if p.exists():assert p.read_bytes()==b
    else:p.write_bytes(b)
print(json.dumps(dict(artifacts={k:{n:v for n,v in item.items() if n!='data'} for k,item in result.items()}, compressed_response_bytes=len(r.stdout.encode()), models_or_media_bytes=0)))
