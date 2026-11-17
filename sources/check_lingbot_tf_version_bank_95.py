"""CPU ownership check: a verifier may search only committed clean versions."""
import json
import types
from unittest.mock import patch
import torch
from lingbot_speculative_forcing_95 import SpeculativeForcing
from lingbot_tf_version_bank_95 import VersionBankForcing


def check():
    results=[]
    for mode in ('immediate','interleaved'):
        control=types.SimpleNamespace(positions=[])
        transformer=types.SimpleNamespace(_predict_flow=None,
            patchify_and_maybe_split_cp=lambda x:x)
        scheduler=types.SimpleNamespace(sample=None)
        method=VersionBankForcing(transformer,scheduler,controller=control)
        peak=0
        def pretend_sample(self,initial_noise,predict_flow,rng=None):
            assert [int(x.item()) for x in self.history]==control.positions
            self.rows.append({})
            return initial_noise
        with patch.object(SpeculativeForcing,'sample',pretend_sample):
            for i in range(102):
                method.last_cache=types.SimpleNamespace(autoregressive_index=i)
                method.sample(torch.tensor([i]),None)
                assert method.rows[-1]['verifier_committed_history_indices']==control.positions
                if i<18:
                    control.positions.append(i)
                elif mode=='immediate' and (i-18)%4==0:
                    control.positions.pop(6); control.positions.append(i)
                elif mode=='interleaved' and (i-18)%4==3:
                    parent=i-3
                    assert parent in method.clean_by_index
                    control.positions.pop(6); control.positions.append(parent)
                assert all(j in method.clean_by_index for j in control.positions)
                assert len(control.positions)<=18 and len(method.clean_by_index)<=22
                peak=max(peak,len(method.clean_by_index))
        results.append(dict(mode=mode,generations=102,peak_retained_latents=peak,
            committed_only_search=True,pending_parent_retained=True))
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='passed',checks=results,scope='CPU version bookkeeping, not GPU output equivalence')))


if __name__=='__main__':
    check()
