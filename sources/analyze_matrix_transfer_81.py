"""Independent callback/retry/payload and integer time audit."""
import hashlib,json,math,statistics
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp')
p=json.loads((R/'runs/matrix_transfer_81/protocol.json').read_text())
allrows=[];audit=[]
for scene in p['episodes']:
    root=R/'runs/matrix_transfer_81'/scene
    status=json.loads((root/'status.json').read_text());assert status['status']=='completed'
    assert len(status['runs'])==14
    ref=json.loads((root/'r-2_native/outputs.json').read_text())
    final_ref=json.loads((root/'r-2_native/final_state.json').read_text())
    for row in status['runs']:
        folder=root/row['label'];assert json.loads((folder/'result.json').read_text())==row
        assert json.loads((folder/'outputs.json').read_text())==ref
        assert json.loads((folder/'final_state.json').read_text())==final_ref
        attempts=json.loads((folder/'attempts.json').read_text())
        rejections=json.loads((folder/'rejections.json').read_text())
        payloads=json.loads((folder/'snapshot_payloads.json').read_text())
        assert all(r['started_ns']<=r['callback_ns']<=r['external_callback_end_ns']<=r['returned_ns'] for r in attempts)
        assert [r['index'] for r in attempts if not r['rejected']]==([] if row['arm']=='native' else list(range(32,97)))
        assert all(r['no_external_publication'] for r in rejections)
        assert len(rejections)==row['rejected_before_publication']
        assert [x['index'] for x in rejections]==(p['rejection_points'] if row['repeat']==-1 else [])
        assert row['callback_count']==97
        elapsed=row['ended_ns']-row['started_ns'];assert abs(row['fps']-228e9/elapsed)<1e-12
        measured=[r for r in payloads if r['index']>=40]
        assert sum(r['bytes'] for r in measured)==row['checkpoint_payload_bytes']
        assert sum(r['KV_bytes'] for r in measured)==row['checkpoint_KV_payload_bytes']
        if row['arm']=='live_eager':
            assert all(r['KV_bytes']==0 and r['bytes']==30481920 for r in payloads)
            assert row['peak_journal_bytes']==30481920
        if row['arm']=='borrowed_eager':assert row['peak_journal_bytes']==254430720
        if row['timing_eligible']:assert row['captures_before']==row['captures_after']
        allrows.append(dict(row,scene=scene,elapsed_ns=elapsed))
        audit.append(dict(path=str(folder),sha256={n:hashlib.sha256((folder/n).read_bytes()).hexdigest()
            for n in ['outputs.json','final_state.json','attempts.json','rejections.json','snapshot_payloads.json','result.json']}))
assert len(allrows)==p['retained_rollouts']
assert sum(r['timing_eligible'] for r in allrows)==p['measured_rollouts']
contrasts={}
for ca,ba in [('live_eager','borrowed_eager'),('live_eager','ordinary'),('live_eager','wavefront'),('wavefront','ordinary')]:
    pairs=[]
    for scene in p['episodes']:
        for rep in range(3):
            x=next(r for r in allrows if (r['scene'],r['repeat'],r['arm'])==(scene,rep,ba))
            y=next(r for r in allrows if (r['scene'],r['repeat'],r['arm'])==(scene,rep,ca))
            ratio=x['elapsed_ns']/y['elapsed_ns']
            pairs.append(dict(scene=scene,repeat=rep,baseline_elapsed_ns=x['elapsed_ns'],candidate_elapsed_ns=y['elapsed_ns'],
                baseline_fps=x['fps'],candidate_fps=y['fps'],fps_ratio=ratio,fps_percent=100*(ratio-1),
                allocated_MiB_saved=(x['peak_allocated']-y['peak_allocated'])/2**20,
                baseline_journal_bytes=x['peak_journal_bytes'],candidate_journal_bytes=y['peak_journal_bytes'],
                baseline_copy_payload_bytes=x['checkpoint_payload_bytes'],candidate_copy_payload_bytes=y['checkpoint_payload_bytes']))
    contrasts[f'{ca}_vs_{ba}']=dict(pairs=pairs,geometric_mean_fps_percent=100*(math.exp(statistics.mean(math.log(p['fps_ratio']) for p in pairs))-1),
        pair_fps_percent_range=[min(p['fps_percent'] for p in pairs),max(p['fps_percent'] for p in pairs)],
        per_scene_median_fps_percent={s:statistics.median(p['fps_percent'] for p in pairs if p['scene']==s) for s in p['episodes']},
        allocated_MiB_saved_range=[min(p['allocated_MiB_saved'] for p in pairs),max(p['allocated_MiB_saved'] for p in pairs)])
report=dict(schema='tidekv_transfer81_summary/v1',status='completed_independent_audit',
    retained_rollouts=len(allrows),measured_rollouts=sum(r['timing_eligible'] for r in allrows),
    output_chunks_compared=(len(allrows)-len(p['episodes']))*97,recoveries=sum(r['rejected_before_publication'] for r in allrows),
    original_callbacks_verified=len(allrows)*97,all_outputs_and_final_states_exact=True,
    measured_live_pending_clean_publications=sum(r['pending_clean_publications'] for r in allrows if r['arm']=='live_eager' and r['timing_eligible']),
    measured_live_retirement_slot_waits=sum(r['retirement_slot_waits'] for r in allrows if r['arm']=='live_eager' and r['timing_eligible']),
    new_journal_bytes=30481920,strong_same_release_journal_bytes=254430720,
    journal_reduction_percent=100*(1-30481920/254430720),private_KV_snapshot_bytes=0,
    contrasts=contrasts,rows=allrows,audit=audit,
    protocol_sha256=hashlib.sha256((R/'runs/matrix_transfer_81/protocol.json').read_bytes()).hexdigest(),scope=p['scope']+' Both protected arms share eager release; same-position prepublication retry only.')
out=R/'reports/TideKV_Transfer_81';out.mkdir(exist_ok=True)
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('contrasts','rows','audit')},indent=2))
for k,v in contrasts.items():print(k,{n:x for n,x in v.items() if n!='pairs'})
