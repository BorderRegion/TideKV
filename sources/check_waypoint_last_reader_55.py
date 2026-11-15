"""Real cache/pool CPU checks for the last-reader release boundary."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import audit_tidekv_dependency_02 as audit
from waypoint_liveness_pool_48 import LivenessProgressivePool
from waypoint_last_reader_pool_55 import LastReaderProgressivePool


def main():
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    source=Path('/home/ws/work/kv_video_exp/research/Waypoint_Official_Source_01/src/model/kv_cache.py')
    spec=importlib.util.spec_from_file_location('lastreader_cache',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    observations=[]
    def wrapper(base,early):
        class Checked(base):
            def begin(self,*args,**kwargs):
                lease=super().begin(*args,**kwargs)
                owner=self
                class Corrections(dict):
                    def __setitem__(self,j,value):
                        t=owner.task;start=(j//6)*6
                        if early:
                            assert all(k not in t.old and t.written[k] is None for k in range(start,start+6))
                        else:
                            assert all(t.written[k] is not None for k in range(start,start+6))
                        observations.append(dict(early=early,parent=t.frame,layer=j))
                        super().__setitem__(j,value)
                self.task.corrections=Corrections()
                return lease
            def advance(self,lease):
                return self.advance_after_publication(lease,self.latest)
        return Checked
    results=[]
    with torch.inference_mode(),patch('torch.cuda.current_stream',return_value=SimpleNamespace(cuda_stream=55)):
        for parent in [160,165,256]:
            pair=[]
            for base,early in [(LivenessProgressivePool,False),(LastReaderProgressivePool,True)]:
                with patch.object(audit,'ProgressiveVersionedPool',wrapper(base,early)):
                    pair.append(audit.execute(module,parent,'existing'))
            assert pair[0]['final_proxy_persistent_signature']==pair[1]['final_proxy_persistent_signature']
            assert pair[0]['read_calls']==pair[1]['read_calls']
            results.append(dict(parent=parent,read_view_equal=True,persistent_proxy_equal=True))
    assert len(observations)==144 and not torch.cuda.is_initialized()
    print(json.dumps(dict(status='passed_last_reader55_CPU_contract',cases=results,
        correction_allocations_checked=len(observations),CUDA_initialized=False,
        source_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['waypoint_last_reader_pool_55.py','check_waypoint_last_reader_55.py','audit_tidekv_dependency_02.py']},
        scope='Neural segment replaced by read observer; exact cache behavior and release timing tested, not model quality or GPU allocator lifetime.'),indent=2))


if __name__=='__main__':main()
