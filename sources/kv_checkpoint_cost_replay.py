"""Paired checkpoint-cost screen; no quality gate, rejection, or live-input claim."""
import argparse,json,time,traceback
from collections import deque
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from matrix_game.scenes import add_model_arguments,resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from matrix_game.inference.preprocessing import frames_to_tensor
from encoder_fork import encoder_state,decoder_state
from long_state_stress import digest
from kv_adaptive_context_lean import AdaptiveRefresh
from rob_publish_pipeline import PublishPipeline
from rob_policy_journal import CandidateJournal


class PeriodicRefresh:
    def __init__(self,s,period):
        self.s=s;self.period=period;self.original=s._forward;self.records=[]
        s._forward=self.forward
    def forward(self,latent,timestep,control,position,kv_only=False):
        if not kv_only:return self.original(latent,timestep,control,position,kv_only=False)
        chunk=position-self.s.sink_offset;refresh=(chunk-32)%self.period==0
        self.records.append(dict(chunk=chunk,refresh=refresh))
        if refresh:return self.original(latent,timestep,control,position,kv_only=True)
    def close(self):self.s._forward=self.original


def main():
    p=argparse.ArgumentParser();add_model_arguments(p)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--policy',choices=['baseline','period2','period4','adaptive_context','adaptive_kv'],required=True)
    p.add_argument('--mode',choices=['overlap'],required=True)
    p.add_argument('--candidate-checkpoint',choices=['on','off'],required=True)
    a=p.parse_args();resolve_model_arguments(a);a.out.mkdir(exist_ok=False)
    status=dict(status='running',policy=a.policy,mode=a.mode,checkpoint=a.candidate_checkpoint,
        scope='97-chunk development replay, first32 exact warmup; all recorded inputs ready. Finite no-rejection cost screen. No quality/deadline/closed-loop guarantee. Checkpoint on/off includes model, codec, RNG and refresh-policy state. No rejected candidates, recovery cost, quality estimator or quality guarantee.')
    s=hook=pipe=None
    try:
        rows=[json.loads(x) for x in (a.dataset/'chunks.jsonl').read_text().splitlines()]
        assert len(rows)==97 and [x['chunk'] for x in rows]==list(range(97))
        prepared=[frames_to_tensor([Image.fromarray(x) for x in np.load(a.dataset/f'chunk_{i:03}.npy')]) for i in range(97)]
        model=ModelComponents(a);model.load();s=model.stream(profile=False)
        noises=[torch.randn(s.shape,generator=torch.Generator().manual_seed(row['noise_seed'])) for row in rows]
        retained=[];timings=[];journals=deque();checkpoint_count=0;peak_journal_bytes=0
        for i in range(32):
            c=s.push(prepared[i],frame_start=rows[i]['frame_start'],initial_noise=noises[i],on_rgb=lambda _:None)
            retained.append((i,c.latent,c.rgb))
        torch.cuda.synchronize()
        setup=time.perf_counter()
        if a.policy.startswith('adaptive'):hook=AdaptiveRefresh(s,a.policy,a.scene)
        elif a.policy.startswith('period'):hook=PeriodicRefresh(s,int(a.policy[-1]))
        if a.mode!='direct':pipe=PublishPipeline(s,2,a.mode)
        torch.cuda.synchronize();status['policy_pipeline_setup_ms']=1000*(time.perf_counter()-setup)
        started=time.perf_counter()
        if pipe is None:
            for i in range(32,97):
                admitted=time.perf_counter()
                c=s.push(prepared[i],frame_start=rows[i]['frame_start'],initial_noise=noises[i],on_rgb=lambda _:None)
                published=time.perf_counter()
                retained.append((i,c.latent,c.rgb))
                timings.append(dict(chunk=i,admitted=admitted,published=published))
            torch.cuda.synchronize()
        else:
            i=32
            while i<97 or pipe.queue:
                while i<97 and pipe.can_admit():
                    if a.candidate_checkpoint=='on':
                        journals.append(CandidateJournal(s,model.gen,pipe.decode,hook));checkpoint_count+=1
                        peak_journal_bytes=max(peak_journal_bytes,sum(j.bytes for j in journals))
                    pipe.enqueue(prepared[i],rows[i]['frame_start'],noises[i]);i+=1
                if pipe.queue:
                    retained.append(pipe.take())
                    if a.candidate_checkpoint=='on':journals.popleft()
                else:time.sleep(.0002)
            pipe.close();timings=pipe.records
        ended=time.perf_counter()
        assert not journals
        assert checkpoint_count==(65 if a.candidate_checkpoint=='on' else 0)
        status.update(checkpoint_count=checkpoint_count,peak_journal_bytes=peak_journal_bytes)
        status.update(post_warmup_wall_seconds=ended-started,post_warmup_frames=260,
            post_warmup_fps=260/(ended-started),
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
            max_occupancy=0 if pipe is None else pipe.max_occupancy,
            post_warmup_clean_passes=65 if hook is None else sum(x['refresh'] for x in hook.records))
        # Retain outputs during timing; hashes/finiteness/state audit only after drain.
        outputs=[]
        for i,latent,rgb in retained:
            assert torch.isfinite(latent).all()
            outputs.append(dict(chunk=i,latent=digest(latent),rgb=digest(rgb)))
        assert [x['chunk'] for x in outputs]==list(range(97))
        state=digest(dict(kv=s.kv,cross=s.xc,sage=[vars(w) for w in model.gen._windows.values()],
            encoder=encoder_state(s.vae),decoder=decoder_state(s.vae),
            initial_rng=s.initial_rng.get_state(),racing_rng=s.racing_rng.get_state(),renoise_rng=s.renoise_rng.get_state(),
            index=s.index,frame=s.frame,sink_offset=s.sink_offset,max_latents=s.max_latents,context=s.context))
        (a.out/'outputs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in outputs))
        (a.out/'final_state.json').write_text(json.dumps(state,sort_keys=True))
        (a.out/'decisions.json').write_text(json.dumps([] if hook is None else hook.records,indent=2))
        (a.out/'timings.json').write_text(json.dumps(dict(started=started,ended=ended,chunks=timings),indent=2))
        status['status']='completed'
    except BaseException:
        status.update(status='failed',error=traceback.format_exc());raise
    finally:
        (a.out/'status.json').write_text(json.dumps(status,indent=2))
        if hook:hook.close()
        if s:s.close()


if __name__=='__main__':main()
