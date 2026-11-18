"""Validate and summarize actual merged-parent recovery qualification."""
import argparse
import hashlib
import json
from pathlib import Path


def analyze(s):
    assert s['status']=='completed_merged_retry' and s['recovery_qualified'] and s['final_drain']
    assert [c['index'] for c in s['cases']]==s['protocol']['candidate_indices']==[6,7,8]
    rows=[]
    for c in s['cases']:
        assert c['parent_clean_independent_of_child_camera'] and c['committed_parent_reference_repeat_equal']
        assert len(c['committed_parent_layer_hashes'])==30
        assert [t['kind'] for t in c['tests']]==['row','tide']
        for t in c['tests']:
            assert len(t['rejected'])==2 and all(t['equality'].values())
            assert t['output_differences']['RGB']['equal'] and t['output_differences']['latent']['equal']
            for rejection in t['rejected']:
                assert rejection['poison_dead_tail'] and rejection['parent_clean_completed_once']
                rows.append(dict(index=c['index'],kind=t['kind'],attempt=rejection['attempt'],
                    private_KV_bytes=rejection['private_KV_copy_bytes'],
                    auxiliary_bytes=rejection['auxiliary_snapshot_bytes'],
                    recovery_KV_copy_payload_bytes=rejection['recovery_KV_copy_payload_bytes']))
    assert all(x['forbidden_bench_calls']==0 for x in s['attention_dispatch'])
    storage={}
    for kind in ['row','tide']:
        group=[r for r in rows if r['kind']==kind]
        kv={r['private_KV_bytes'] for r in group};aux={r['auxiliary_bytes'] for r in group}
        assert len(kv)==len(aux)==1
        k,a=next(iter(kv)),next(iter(aux))
        storage[kind]=dict(KV_bytes=k,auxiliary_bytes=a,total_bytes=k+a,
            private_MiB=(k+a)/2**20,recovery_KV_copy_payload_values=sorted({r['recovery_KV_copy_payload_bytes'] for r in group}))
    return dict(schema='external95_merged_retry_analysis/v1',recovery_qualified=True,
        actual_parent_camera_independence_positions=3,unprotected_repeat_positions=3,
        rejected_candidates=len(rows),protected_accepted_comparisons=6,
        private_storage=storage,
        private_storage_change_percent=100*(storage['tide']['total_bytes']/storage['row']['total_bytes']-1),
        checkpoint_KV_saved_MiB=(storage['row']['KV_bytes']-storage['tide']['KV_bytes'])/2**20,
        rows=rows,application_FPS=False,whole_GPU_memory_saving=False,human_quality_accepted=False,
        scopes=['One mature unpublished child; rejection after completed generation and before publication.',
                'Actual batched parent clean remains committed across retries. Dense first step overwrites dead candidate slots.',
                'Auxiliary/RNG checkpoint at child admission; ordinary row backup after parent clean, before child roll.',
                'Publication releases child undo before its own later clean; no revocation of published frames.',
                'Diagnostic full host snapshots and per-layer copies excluded from application memory and timing.',
                'Recovery copy payload is source-level clone/copy counting, not measured DRAM traffic or saved time.',
                'Both controls share the externalTF and merged execution. Same-read-set minimal backup can also omit dead KV.'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    raw=a.input.read_bytes();s=json.loads(raw);result=analyze(s)
    result['raw_status_sha256']=hashlib.sha256(raw).hexdigest()
    result['protocol_sha256']=s['protocol_sha256']
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['recovery_qualified','rejected_candidates','private_storage_change_percent','checkpoint_KV_saved_MiB']}))
