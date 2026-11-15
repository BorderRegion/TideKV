"""Shadow self-draft signals from actual first/refined two-step predictions.

No draft acceptance, Q gate or KV policy change. No additional model forward.
Both candidate and refinement always run, so this is not a speedup backend yet.
"""
import time,torch
from spec_signal_contract import SignalIdentity,SignalMailbox
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS

BASE_DRAFT_NAMES=('draft_rms','draft_abs_mean','draft_change_rel','draft_prev_cosine',
             'has_previous_draft','previous_refine_rel','has_previous_refinement')
BASE_REFINE_NAMES=('refine_rel','refine_cosine','refine_max_rel','target_rms')

KV_DRAFT_NAMES=tuple(f'probe{j}_{n}' for j in range(3) for n in ['k_rms','v_rms','v_temporal_rel'])
KV_REFINE_NAMES=tuple(f'probe{j}_{n}' for j in range(3) for n in ['k_refine_rel','v_refine_rel'])
DRAFT_NAMES=BASE_DRAFT_NAMES+KV_DRAFT_NAMES
REFINE_NAMES=BASE_REFINE_NAMES+KV_REFINE_NAMES


class KVStageObserver:
    def __init__(self,session_id,model_fingerprint,mode='async',first=32,last=97):
        assert mode in ('async','late_sync')
        self.session=session_id;self.fingerprint=model_fingerprint;self.mode=mode
        self.mailbox=SignalMailbox(session_id);self.previous=None;self.previous_refine=None
        self.current_kv=None;self.previous_kv=None;self.layers=None;self.sample_layout=[]
        self.current=None;self.events=[];self.identities={};self.sync_records=[]
        self.buffers={(i,p):torch.empty(len(names),dtype=torch.float32,pin_memory=True)
            for i in range(first,last) for p,names in [('draft',DRAFT_NAMES),('refinement',REFINE_NAMES)]}
        self.draft_latents={};self.keep_drafts=False

    def kv_features(self,s,step):
        if self.layers is None:
            self.layers=sorted(set([0,len(s.kv)//2,len(s.kv)-1]));assert len(self.layers)==3
        values=[];samples=[]
        for j,layer in enumerate(self.layers):
            cache=s.kv[layer];assert cache['local_end_index']==cache['k'].shape[1]
            # First/refined K share the SAME position: no cross-position RoPE delta.
            # Preserve all head channels for K norms; sample fewer channels for V.
            k=cache['k'][:,-FRAME_TOKENS::32].float().contiguous()
            v=cache['v'][:,-FRAME_TOKENS::32,...,::8].float().contiguous()
            if step==0:
                kr=k.square().mean().sqrt();vr=v.square().mean().sqrt()
                old=None if self.previous_kv is None else self.previous_kv[j]
                change=vr.new_zeros(()) if old is None else (v-old[0]).square().mean().sqrt()/(old[1]+1e-6)
                values.extend((kr,vr,change));samples.append((k,v,kr,vr))
                if len(self.sample_layout)<3:self.sample_layout.append(dict(layer=layer,k_shape=list(k.shape),v_shape=list(v.shape),k_elements=k.numel(),v_elements=v.numel()))
            else:
                oldk,oldv,kr,vr=self.current_kv[j]
                values.extend(((k-oldk).square().mean().sqrt()/(kr+1e-6),(v-oldv).square().mean().sqrt()/(vr+1e-6)))
        if step==0:self.current_kv=samples
        else:
            self.previous_kv=[(v,vr) for k,v,kr,vr in self.current_kv];self.current_kv=None
        return values,KV_DRAFT_NAMES if step==0 else KV_REFINE_NAMES

    @torch.no_grad()
    def on_step(self,s,chunk,step,pred):
        phase='draft' if step==0 else 'refinement';assert step in (0,1)
        identity=SignalIdentity(self.session,str(chunk),chunk,self.mailbox.epoch,str(chunk-1),
            s.frame+3,self.fingerprint,feature_version='kv_stage_signal_v2')
        self.identities[chunk]=identity
        begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        ready=torch.cuda.Event(enable_timing=True);begin.record()
        # Bounded strided latent sample; dimensions follow the actual model tensor.
        sample=pred[:,:,::4,::4,::4].float().contiguous()
        rms=sample.square().mean().sqrt();eps=1e-6
        if step==0:
            old=self.previous
            zero=rms.new_zeros(());present=rms.new_tensor(float(old is not None))
            delta=zero if old is None else (sample-old).square().mean().sqrt()/(old.square().mean().sqrt()+eps)
            cosine=zero if old is None else (sample*old).mean()/(rms*old.square().mean().sqrt()+eps)
            prior=zero if self.previous_refine is None else self.previous_refine
            values=torch.stack((rms,sample.abs().mean(),delta,cosine,present,prior,
                rms.new_tensor(float(self.previous_refine is not None))))
            names=BASE_DRAFT_NAMES;self.current=sample
            if self.keep_drafts:self.draft_latents[chunk]=pred.detach().clone()
        else:
            assert self.current is not None
            drms=self.current.square().mean().sqrt();delta=sample-self.current
            rel=delta.square().mean().sqrt()/(drms+eps)
            values=torch.stack((rel,(sample*self.current).mean()/(rms*drms+eps),delta.abs().max()/(drms+eps),rms))
            names=BASE_REFINE_NAMES;self.previous=self.current;self.current=None;self.previous_refine=rel
        kv_values,kv_names=self.kv_features(s,step)
        values=torch.cat((values,torch.stack(kv_values)));names=names+kv_names
        end.record();host=self.buffers[(chunk,phase)];host.copy_(values,non_blocking=True);ready.record()
        self.mailbox.put(identity,phase,host,ready,names)
        self.events.append(dict(chunk=chunk,phase=phase,begin=begin,end=end,ready=ready))
        if self.mode=='late_sync' and step==1:
            start=time.perf_counter_ns()
            value=self.mailbox.read(identity,phase,input_watermark=identity.input_watermark,wait=True)
            assert value is not None
            self.sync_records.append(dict(chunk=chunk,wait_host_ms=(time.perf_counter_ns()-start)/1e6,
                decision_ready_host_ns=value['observed_ready_host_ns']))

    def finish(self):
        rows=[]
        for record in self.events:
            identity=self.identities[record['chunk']]
            value=self.mailbox.read(identity,record['phase'],input_watermark=identity.input_watermark)
            assert value is not None
            assert all(torch.isfinite(torch.tensor(x)) for x in value['features'].values())
            value.update(feature_gpu_span_ms=record['begin'].elapsed_time(record['end']),
                feature_and_copy_gpu_span_ms=record['begin'].elapsed_time(record['ready']),
                online_decision_used=False,mode=self.mode)
            rows.append(value)
        return dict(rows=rows,sync_records=self.sync_records,kv_layers=self.layers,sample_layout=self.sample_layout,
            scope='Actual two-step first-prediction candidate and refinement residual; shadow only. Numeric signals are not verifier acceptance or calibrated Q. Async host reads occur after timing and do not prove availability before a live decision.')
