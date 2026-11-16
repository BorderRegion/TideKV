"""Causal native lifecycle-only adapter, no action prediction or ROB/Q claim.

Uses unchanged official input/push/output path and the exact periodic policy
already checked in finite replay. Audit files remain specific to this revision.
"""
import hashlib,json,os,time,torch
from pathlib import Path
from matrix_game.inference.loader import ModelComponents
from kv_checkpoint_cost_replay import PeriodicRefresh
ROOT=Path('/home/ws/work/kv_video_exp')
POLICY=os.environ.get('KV_REFRESH_POLICY','baseline')
assert POLICY in ('baseline','period2','period4')
AUDIT=Path(os.environ['KV_REFRESH_AUDIT_DIR']);AUDIT.mkdir(parents=True,exist_ok=False)
assert not any(os.environ.get(k) for k in ['KV_STAGE_TRACE','KV_INPUT_TRACE','KV_VISUAL_TRACE'])
gate=json.loads((ROOT/'runs/rob_two_step_batch_01/analysis.json').read_text())
assert gate['status']=='audited_complete' and gate['main_cases']==136
protocol=json.loads((ROOT/'runs/rob_two_step_batch_01/protocol.json').read_text())
assert hashlib.sha256((ROOT/'research/kv_checkpoint_cost_replay.py').read_bytes()).hexdigest()==protocol['source_sha256']['kv_checkpoint_cost_replay.py']
original=ModelComponents.stream

def stream(self,**kwargs):
    seed=int(os.environ.get('KV_MODEL_SEED','42'))
    assert 0<=seed<2**63-1 and ('seed' not in kwargs or kwargs['seed']==seed)
    kwargs['seed']=seed;s=original(self,**kwargs)
    active=getattr(self,'active',None);assert active is not None
    assert len(s.steps)==2 and s.vae_backend=='taehv'
    original_push=s.push;original_close=s.close
    hook=None;initialized=False;failed=False;closed=False;pushes=0
    audit=dict(session_id=active.id,policy=POLICY,model_seed=seed,model_max_latents=s.max_latents,
        sink_offset=s.sink_offset,checkpoint_enabled=False,quality_gate_enabled=False,
        raw_steps=list(self.args.steps),warped_steps=[float(x) for x in s.steps],
        scope='Actual native stream, known inputs only. Lifecycle-only periodic refresh; no speculation, quality guarantee or native-engine-seed matching.',
        input_history_rule='No input chunk dropped/reordered by adapter; original FastStream.push called exactly once per requested frame group.')
    def push(*args,**kw):
        nonlocal hook,initialized,failed,pushes
        try:
            if s.index==32:
                assert not initialized
                begin=time.perf_counter_ns()
                if POLICY!='baseline':hook=PeriodicRefresh(s,int(POLICY[-1]))
                initialized=True;audit['initialization_ns']=begin;audit['setup_ns']=time.perf_counter_ns()-begin
            before=s.index;frame=s.frame
            result=original_push(*args,**kw)
            assert s.index==before+1 and s.frame==frame+(1 if before==0 else 4)
            pushes+=1
            return result
        except BaseException:
            failed=True;raise
    def close():
        nonlocal closed
        if closed:return
        closed=True
        try:
            if hook:hook.close()
            original_close()
        finally:
            decisions=[] if hook is None else hook.records
            audit.update(failed=failed,initialized=initialized,pushes=pushes,final_index=s.index,final_frame=s.frame,
                approximate_refresh_decisions=len(decisions),policy_logged_clean_passes=sum(x['refresh'] for x in decisions),
                post_warmup_clean_passes=max(0,s.index-32) if POLICY=='baseline' else sum(x['refresh'] for x in decisions),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
            (AUDIT/f'{active.id}_decisions.json').write_text(json.dumps(decisions))
            (AUDIT/f'{active.id}.json').write_text(json.dumps(audit,indent=2))
    s.push=push;s.close=close
    return s
ModelComponents.stream=stream

from matrix_game.server.transport.output import WebRTCModelOutput
original_output=WebRTCModelOutput.__init__
def output_init(self,*args,**kwargs):
    kwargs['queue_size']=4
    return original_output(self,*args,**kwargs)
WebRTCModelOutput.__init__=output_init
from matrix_game.server.app import main
main()
