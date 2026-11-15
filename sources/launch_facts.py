"""Collect actual pre-launch facts for future runs; never backfill historical claims."""
import datetime,hashlib,importlib.metadata,json,os,platform,subprocess,sys
from pathlib import Path

def digest_file(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  while data:=f.read(8*1024*1024):h.update(data)
 return h.hexdigest()

def capture(root,scene,run_id,dataset=None):
 root=Path(root);weight=root/'resources/models'/scene/'model.safetensors'
 # Read actual weights each launch. Work is outside any measurement interval.
 checkpoint_hash=digest_file(weight)
 packages=sorted((x.metadata.get('Name',''),x.version) for x in importlib.metadata.distributions())
 env=dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=sys.version,executable=sys.executable,platform=platform.platform(),packages=packages,selected_env={k:os.environ.get(k) for k in ['LD_LIBRARY_PATH','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv'],text=True),native_dependency_snapshot_sha256=digest_file(root/'plan/dependencies_after_plotting.txt'),native_dependency_snapshot_scope='Existing snapshot identifier, not a claim of live native dependency enumeration')
 folder=root/'runs/launch_environment';folder.mkdir(exist_ok=True);ep=folder/f'{run_id}.json';blob=json.dumps(env,sort_keys=True,indent=2).encode();ep.write_bytes(blob)
 facts=dict(checkpoint_hash=checkpoint_hash,checkpoint_path=str(weight),checkpoint_hash_semantics='Actual full file SHA256 read during this pre-launch capture',environment_hash_at_run=hashlib.sha256(blob).hexdigest(),environment_snapshot_path=str(ep.relative_to(root)),launch_facts_source_sha256=digest_file(__file__),start_semantics='Pre-launch record begins before weight checksum/environment capture; model process starts afterward. Not measurement interval start.')
 if dataset is not None:
  rows=[json.loads(x) for x in (Path(dataset)/'chunks.jsonl').read_text().splitlines()]
  facts['seed']=dict(noise_seed_by_chunk={str(x['chunk']):x['noise_seed'] for x in rows},scope='Explicit per-chunk inference noise for frozen input replay; native engine is not executed in this run. Historical engine seed not reconstructed.')
 return facts

