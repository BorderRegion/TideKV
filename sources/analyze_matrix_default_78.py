"""Independent callback/retry/payload and integer time audit."""
import hashlib,json,math,statistics
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp')
allrows=[];audit=[]
for scene in ('egypt','racing'):
    root=R/'runs'/f'matrix_default_78_{scene}'
    status=json.loads((root/'status.json').read_text());assert status['status']=='completed'
    assert len(status['runs'])==13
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
contrasts={}
for ca,ba in [('live_eager','native'),('live_eager','ordinary'),('live_eager','wavefront'),('ordinary','native'),('wavefront','native')]:
    pairs=[]
    for scene in ('egypt','racing'):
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
        per_scene_median_fps_percent={s:statistics.median(p['fps_percent'] for p in pairs if p['scene']==s) for s in ('egypt','racing')},
        allocated_MiB_saved_range=[min(p['allocated_MiB_saved'] for p in pairs),max(p['allocated_MiB_saved'] for p in pairs)])
report=dict(schema='tidekv_default_comparison78_summary/v1',status='completed_independent_audit',
    retained_rollouts=len(allrows),measured_rollouts=sum(r['timing_eligible'] for r in allrows),
    output_chunks_compared=24*97,recoveries=sum(r['rejected_before_publication'] for r in allrows),
    original_callbacks_verified=len(allrows)*97,all_outputs_and_final_states_exact=True,
    measured_live_pending_clean_publications=sum(r['pending_clean_publications'] for r in allrows if r['arm']=='live_eager' and r['timing_eligible']),
    measured_live_retirement_slot_waits=sum(r['retirement_slot_waits'] for r in allrows if r['arm']=='live_eager' and r['timing_eligible']),
    new_journal_bytes=30481920,private_KV_snapshot_bytes=0,
    contrasts=contrasts,rows=allrows,audit=audit,
    scope='Pinned rtx5080-sage two-step native baseline included in randomized measured repeats; same two e10 fixtures,3 technical repeats/arm/scene. No changed model/adapter implementation and no new recovery/quality/browser claim. Current full method77; optional capacity75 not composed.')
report['aggregate_arms']={}
for arm in ['native','ordinary','wavefront','live_eager']:
    rows=[r for r in allrows if r['timing_eligible'] and r['arm']==arm]
    assert len(rows)==6
    report['aggregate_arms'][arm]=dict(n=6,fps_geometric_mean=math.exp(statistics.mean(math.log(r['fps']) for r in rows)),
        fps_range=[min(r['fps'] for r in rows),max(r['fps'] for r in rows)],
        allocated_GiB_range=[min(r['peak_allocated'] for r in rows)/2**30,max(r['peak_allocated'] for r in rows)/2**30],
        journal_MiB=rows[0]['peak_journal_bytes']/2**20,
        checkpoint_payload_bytes_per57=rows[0]['checkpoint_payload_bytes'])
out=R/'reports/TideKV_Default_Comparison_78';out.mkdir(exist_ok=True)
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('contrasts','rows','audit')},indent=2))
for k,v in contrasts.items():print(k,{n:x for n,x in v.items() if n!='pairs'})
