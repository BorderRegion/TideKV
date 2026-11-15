"""Context-only control without unused KV sampling or GPU-to-CPU readback.

Preserves the frozen context predictor, threshold and OOD/age overrides.
Numerical-risk proxy only; no calibrated perceptual quality guarantee.
"""
import time
import numpy as np
import torch
from kv_adaptive_refresh import AdaptiveRefresh as InstrumentedRefresh


class AdaptiveRefresh(InstrumentedRefresh):
    @torch.no_grad()
    def forward(self,latent,timestep,control,position,kv_only=False):
        if self.policy!='adaptive_context':
            return super().forward(latent,timestep,control,position,kv_only=kv_only)
        if not kv_only:
            return self.original(latent,timestep,control,position,kv_only=False)
        begin=time.perf_counter();chunk=position-self.s.sink_offset
        mapping=dict(age=chunk-self.last_clean,period=4,never_clean=0,
                     scene_egypt=int(self.scene=='ancient-egypt'),logical_chunk=chunk)
        width=len(self.model['mean'])
        x=np.asarray([mapping[n] for n in self.names[:width]],dtype=float)
        z=(x-np.asarray(self.model['mean']))/np.asarray(self.model['scale'])
        ood=bool(not np.isfinite(z).all() or np.max(np.abs(z))>5)
        prediction=float(np.expm1(np.clip(np.dot(np.r_[1,z],self.model['coefficients']),0,20))) if not ood else None
        refresh=not self.records or chunk-self.last_clean>=4 or ood or prediction>self.threshold
        self.records.append(dict(chunk=chunk,position=position,policy=self.policy,
            chunks_since_last_clean=chunk-self.last_clean,refresh=refresh,
            predicted_future_numeric_error=prediction,numeric_error_threshold=self.threshold,
            out_of_distribution=ood,max_refresh_gap=4,predictor_cpu_ms=1000*(time.perf_counter()-begin),
            unused_kv_features_computed=False,quality_calibrated=False,uses_future_input=False,
            model_sha256=self.model_sha256,threshold_source_sha256=self.threshold_source_sha256))
        if refresh:
            self.last_clean=chunk
            return self.original(latent,timestep,control,position,kv_only=True)
        return None
