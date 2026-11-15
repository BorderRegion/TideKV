"""CPU algebra checks for the frozen score; no GPU data or outcome fitting."""
import datetime,hashlib,json
from pathlib import Path
import numpy as np
import torch
from matrix_direct_change_64 import direct_change
from analyze_matrix_direct_change_64 import independent_torch_score

def main():
    assert not torch.cuda.is_initialized();torch.set_num_threads(4)
    rng=np.random.default_rng(2026111604)
    q=rng.normal(size=(16,24,128));k=rng.normal(size=(304,24,128));v=rng.normal(size=k.shape)
    zero=direct_change(q,k,v,k[-16:],v[-16:]);assert zero['score']==0
    nk=k[-16:]+rng.normal(size=q.shape);nv=v[-16:]+rng.normal(size=q.shape)
    full=direct_change(q,k,v,nk,nv)
    raw={n:torch.from_numpy(x) for n,x in zip(['query','keys','values','new_parent_k','new_parent_v'],[q,k,v,nk,nv])}
    assert abs(full['score']-independent_torch_score(raw))<1e-12
    scaled=direct_change(q,k,3*v,nk,3*nv);assert abs(scaled['score']-3*full['score'])<1e-12
    only_v=direct_change(q,k,v,k[-16:],nv);assert only_v['key_term_rms']==0
    only_k=direct_change(q,k,v,nk,v[-16:]);assert only_k['value_term_rms']==0
    assert full['score']>0 and not torch.cuda.is_initialized()
    root=Path(__file__).parent
    result=dict(status='passed_CPU_score_algebra_and_independent_implementation',checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),zero_update_zero=True,value_scaling_exact=True,key_value_decomposition_verified=True,numpy_torch_agree=True,GPU_data_inspected=False,source_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['matrix_direct_change_64.py','check_matrix_direct_change_64.py','analyze_matrix_direct_change_64.py']})
    p=root/'Matrix_Direct_Change_64_CPU_checks.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
