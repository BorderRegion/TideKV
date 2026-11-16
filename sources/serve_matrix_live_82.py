"""Real native/WebRTC integration of frozen77 immediate publication."""
import json, os, time, torch
from pathlib import Path
from matrix_game.inference.loader import ModelComponents
from matrix_live_immediate_77 import MatrixLiveImmediate77
R=Path('/home/ws/work/kv_video_exp')
ARM=os.environ['TIDEKV_ARM'];assert ARM in ('ordinary','wavefront','borrowed_eager','live_eager')
AUDIT=Path(os.environ['TIDEKV_AUDIT']);AUDIT.mkdir(exist_ok=False)
gate=json.loads((R/'reports/TideKV_Transfer_81/summary.json').read_text())
assert gate['status']=='completed_independent_audit' and gate['retained_rollouts']==56 and gate['all_outputs_and_final_states_exact']
original=ModelComponents.stream

def stream(self,**kwargs):
    seed=int(os.environ['KV_MODEL_SEED'])
    assert 'seed' not in kwargs or kwargs['seed']==seed
    kwargs['seed']=seed;s=original(self,**kwargs)
    assert len(s.steps)==2 and s.vae_backend=='taehv' and self.args.early_publish
    assert self.args.prompt_mode!='dynamic'
    adapter=MatrixLiveImmediate77(s,self.gen,ARM)
    original_close=s.close;active=self.active
    closed=failed=False;pushes=0;capture_changes=[];previous_captures=None
    audit=dict(session_id=active.id,arm=ARM,model_seed=seed,
        raw_steps=list(self.args.steps),warped_steps=[float(x) for x in s.steps],
        quality_gate=False,action_prediction=False,native_input_fps=self.args.fps,
        publication='Same current-push RGB callback; never waits for future inputs.',
        protection='Two retirement slots; publication and clean-writer completion separately tracked.')
    def push(*args,**kwargs):
        nonlocal failed,pushes,previous_captures
        try:
            before=s.index;frame=s.frame
            result=adapter.push(*args,**kwargs)
            assert s.index==before+1 and s.frame==frame+(1 if before==0 else 4)
            pushes+=1
            if adapter.manager is not None:
                captures=[self.gen.graphs.captures,adapter.manager.captures()]
                if captures!=previous_captures:
                    capture_changes.append(dict(index=before,host_ns=time.perf_counter_ns(),captures=captures))
                    previous_captures=captures
            return result
        except BaseException:
            failed=True;raise
    def close():
        nonlocal closed,failed
        if closed:return
        closed=True
        try:
            adapter.close()
            original_close()
        except BaseException:
            failed=True;raise
        finally:
            audit.update(failed=failed,pushes=pushes,final_index=s.index,final_frame=s.frame,
                initialized=adapter.manager is not None,peak_journal_bytes=adapter.peak_journal_bytes,
                peak_live_slots=adapter.peak_live_slots,peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),capture_changes=capture_changes,
                rejected=len(adapter.rejections),rows=len(adapter.rows),
                checkpoint_payload_bytes=sum(x['bytes'] for x in adapter.snapshot_payloads),
                checkpoint_KV_payload_bytes=sum(x['KV_bytes'] for x in adapter.snapshot_payloads))
            (AUDIT/'snapshot_payloads.json').write_text(json.dumps(adapter.snapshot_payloads)+'\n')
            (AUDIT/'attempts.json').write_text(json.dumps(adapter.rows)+'\n')
            (AUDIT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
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

