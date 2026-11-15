"""CPU-only re-read of numeric diagnosis tensors; no quality inference."""
import json
from pathlib import Path
import torch
from analyze_waypoint_fixed_budget_31 import sha,tensor_sha


def main():
    root=Path('/home/ws/work/kv_video_exp/runs/waypoint_fixed_budget_numeric_31_r1')
    report=root.parents[1]/'reports/Waypoint_Fixed_Budget_Numeric_31'
    assert not report.exists() and not torch.cuda.is_initialized()
    state=json.loads((root/'status.json').read_text())
    assert state['status']=='completed_numeric31'
    original=json.loads((root/'numeric_summary.json').read_text())
    outputs={}
    for record in original['records']:
        raw=record['raw'];p=Path(raw['path'])
        assert p.stat().st_size==raw['bytes'] and sha(p)==raw['sha256']
        values=torch.load(p,map_location='cpu',weights_only=False)
        assert len(values)==12 and [tensor_sha(v) for v in values]==record['tail_hashes']
        assert all(torch.isfinite(v).all().item() for v in values)
        outputs[record['name']]=values
    pairs=[('compiled12','compiled24'),('eager12','eager24'),('compiled24','eager24'),('compiled12','eager12'),('compiled24_repeat','compiled24')]
    comparisons={}
    for a,b in pairs:
        rows=[]
        for j,(av,bv) in enumerate(zip(outputs[a],outputs[b])):
            delta=av.float()-bv.float()
            rows.append(dict(layer=j,exact=torch.equal(av,bv),relative_L2=float(delta.norm()/bv.float().norm().clamp_min(1e-12)),max_abs=float(delta.abs().max())))
        comparisons[a+'_vs_'+b]=rows
    assert comparisons==original['comparisons']
    assert not torch.cuda.is_initialized()
    result=dict(status='completed_numeric31_independent_CPU_audit',files_verified=5,tensors_verified=60,
        raw_bytes=sum(x['raw']['bytes'] for x in original['records']),comparisons=comparisons,
        GPU_CPU_reports_exact=True,CUDA_initialized=False,generated_blocks=4,continuous_branches=0,
        source_summary_sha256=sha(root/'numeric_summary.json'),quality_claim=False)
    report.mkdir()
    (report/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='comparisons'}))


if __name__=='__main__':main()
