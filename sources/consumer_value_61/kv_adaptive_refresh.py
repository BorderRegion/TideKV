"""Development risk-guided refresh from causal current-denoise KV features.

The learned target is future numeric error under fixed training policies, NOT
perceptual Q or future user input. Adaptive use is a distribution shift requiring
prospective evaluation. Existing approximate history is never reset to baseline.
"""
import time
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from matrix_game.inference.rtx5090.stream import FRAME_TOKENS


class AdaptiveRefresh:
    def __init__(self, stream, policy, scene):
        assert policy in ('adaptive_kv','adaptive_context')
        assert stream.index == 32 and len(stream.steps) == 1
        self.s=stream;self.policy=policy;self.original=stream._forward
        self.previous=None;self.records=[];self.last_clean=31
        root=Path('/home/ws/work/kv_video_exp')
        path=root/'runs/kv_risk_probe_02/model.json'
        artifact=json.loads(path.read_text())
        self.model=artifact['models']['kv_features' if policy=='adaptive_kv' else 'age_scene_time']
        self.names=artifact['feature_names'];self.scene=scene
        self.model_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        target=root/'runs/kv_refresh_batch_01'/f'kv_refresh_{scene}_stable_period4_01_comparison.json'
        errors=json.loads(target.read_text())['latent_relative_rmse_by_chunk']
        self.threshold=float(np.median([max(errors[i+1:i+5]) for i in range(32,len(errors)-4)]))
        self.threshold_source_sha256=hashlib.sha256(target.read_bytes()).hexdigest()
        self.layers=sorted(set((0,len(stream.kv)//2,len(stream.kv)-1)))
        stream._forward=self.forward

    @torch.no_grad()
    def forward(self,latent,timestep,control,position,kv_only=False):
        if not kv_only:
            return self.original(latent,timestep,control,position,kv_only=False)
        chunk=position-self.s.sink_offset
        begin=time.perf_counter()
        feature_start=torch.cuda.Event(enable_timing=True);feature_end_event=torch.cuda.Event(enable_timing=True)
        feature_start.record()
        features=[];names=[];current=[]
        # Bounded views of KV already produced by THIS chunk's denoise forward.
        # K magnitude uses all head channels, avoiding a rotated-channel delta.
        for j,layer in enumerate(self.layers):
            cache=self.s.kv[layer]
            assert cache['local_end_index']==cache['k'].shape[1]
            k=cache['k'][:,-FRAME_TOKENS::16].float()
            v=cache['v'][:,-FRAME_TOKENS::16,...,::8].float()
            features.extend((k.square().mean().sqrt(),v.square().mean().sqrt()))
            names.extend((f'layer{layer}_k_rms',f'layer{layer}_v_rms'))
            delta=v.new_zeros(()) if self.previous is None else (v-self.previous[j]).square().mean().sqrt()/(self.previous[j].square().mean().sqrt()+1e-6)
            features.append(delta);names.append(f'layer{layer}_v_relative_change')
            current.append(v.clone())
        vector=torch.stack(features);feature_end_event.record()
        values=vector.cpu().tolist()
        feature_end=time.perf_counter();self.previous=current
        mapping=dict(zip(names,values))
        mapping.update(age=chunk-self.last_clean,period=4,never_clean=0,scene_egypt=int(self.scene=='ancient-egypt'),logical_chunk=chunk)
        width=len(self.model['mean'])
        x=np.asarray([mapping[n] for n in self.names[:width]],dtype=float)
        z=(x-np.asarray(self.model['mean']))/np.asarray(self.model['scale'])
        out_of_distribution=bool(not np.isfinite(z).all() or np.max(np.abs(z))>5)
        prediction=float(np.expm1(np.clip(np.dot(np.r_[1,z],self.model['coefficients']),0,20))) if not out_of_distribution else None
        refresh=not self.records or chunk-self.last_clean>=4 or out_of_distribution or prediction>self.threshold
        decision_end=time.perf_counter()
        self.records.append(dict(chunk=chunk,position=position,policy=self.policy,
            features=dict(zip(names,values)),previous_sample_available=len(self.records)>0,
            chunks_since_last_clean=chunk-self.last_clean,refresh=refresh,
            feature_host_elapsed_ms=1000*(feature_end-begin),
            feature_gpu_span_ms=feature_start.elapsed_time(feature_end_event),
            predictor_cpu_ms=1000*(decision_end-feature_end),
            predicted_future_numeric_error=prediction,numeric_error_threshold=self.threshold,
            out_of_distribution=out_of_distribution,max_refresh_gap=4,
            model_sha256=self.model_sha256,threshold_source_sha256=self.threshold_source_sha256,
            quality_calibrated=False,
            feature_timing_scope='Includes wait for preceding queued denoise; NOT isolated feature compute cost',
            feature_observed_before_decision=True,uses_future_input=False))
        if refresh:
            self.last_clean=chunk
            return self.original(latent,timestep,control,position,kv_only=True)
        return None

    def close(self):self.s._forward=self.original
