"""Read existing immutable provenance before any new group diagnostic."""
import hashlib
import json
from pathlib import Path

R=Path('/home/ws/work/kv_video_exp')
OUT=R/'reports/Waypoint_Group_Provenance_36'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not OUT.exists()
    roots=[R/'runs'/n for n in ['waypoint_complete_p8_32','waypoint_cost_p8_33','waypoint_collection_35_r1']]
    sources=[];launches=[];runtimes=[]
    for root in roots:
        s=json.loads((root/'status.json').read_text())
        assert s['status'].startswith('completed_') and s['sampler_pid'] is None
        assert not Path('/proc',str(s['pid'])).exists()
        manifest=json.loads((root/'source_manifest.json').read_text())
        sources.append({x['path']:x['sha256'] for x in manifest['files'] if x['path'].endswith(('.py','.yaml'))})
        launches.append(json.loads(Path(str(root)+'.launch.json').read_text())['selected_environment'])
        runtimes.append(dict(root=str(root),sha256=sha(root/'runtime.json'),runtime=json.loads((root/'runtime.json').read_text())))
    common=sorted(set.intersection(*(set(x) for x in sources)))
    differing=[p for p in common if len({x[p] for x in sources})!=1]
    assert not differing and len({x['sha256'] for x in runtimes})==1
    assert all(x==launches[0] for x in launches)
    inspected=[]
    for name,needles in [('src/world_engine.py',['COMPILE_OPTIONS','max_autotune','coordinate_descent_tuning','triton.cudagraphs']),
                         ('src/ae.py',['_ENCODE_SIZES','_DECODE_SIZES','self._img_size']),
                         ('src/model/kv_cache.py',['num_buckets','pinned_dilation','full_kv_num_blocks','argsort'])]:
        p=R/'research/Waypoint_Official_Source_01'/name
        inspected.append(dict(path=str(p),sha256=sha(p),excerpts=[dict(line=i+1,text=t) for i,t in enumerate(p.read_text().splitlines()) if any(q in t for q in needles)]))
    result=dict(status='completed_existing_group_provenance36',roots=[str(p) for p in roots],
        common_source_files=len(common),source_disagreements=differing,common_sources=[dict(path=p,sha256=sources[0][p]) for p in common],
        runtime_records=runtimes,selected_launch_environment_equal=True,inspected_source=inspected,
        old_process_loaded_compiled_module_catalog_available=False,
        conclusion='Common frozen source and recorded runtime/initial cached embeddings match. Source enables autotuning and CUDA graphs, but this is not causal attribution. Old runs lack per-process loaded compiled-module catalogs and group-input/output fingerprints. One bounded paired-process diagnostic can fill that gap.',
        new_GPU_generation_blocks=0,new_media_transfer_bytes=0)
    OUT.mkdir();(OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],common_source_files=len(common),source_disagreements=differing,runtime_equal=True,launch_environment_equal=True)))


if __name__=='__main__':main()
