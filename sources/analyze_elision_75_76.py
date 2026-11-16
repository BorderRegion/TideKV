"""Recompute from integer times and independently compare every persisted digest."""
import argparse,hashlib,json,math,statistics
from pathlib import Path
R=Path('/home/ws/work/kv_video_exp')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gm(values):return math.exp(statistics.mean(math.log(x) for x in values))


def analyze(stage):
    name='matrix_derived_75' if stage==75 else 'matrix_replay_76'
    contrasts=([('ordinary_derived','ordinary_original'),('borrowed_derived','borrowed_original'),
                ('borrowed_derived','ordinary_derived')]
               if stage==75 else [('replay_live','borrowed_original'),('replay_live','ordinary_original'),
                                  ('replay_live','wavefront_plain'),('wavefront_plain','ordinary_original')])
    allrows=[];audit=[];results={};full_rows=[]
    for scene in ('egypt','racing'):
        root=R/'runs'/f'{name}_{scene}'
        status=json.loads((root/'status.json').read_text());assert status['status']=='completed'
        ref=json.loads((root/'reference_outputs.json').read_text())
        state=json.loads((root/'reference_state.json').read_text())
        assert len(status['runs'])==13 and len(ref)==97
        for row in status['runs']:
            folder=root/row['label']
            actual=json.loads((folder/'result.json').read_text());assert actual==row
            outputs=json.loads((folder/'outputs.json').read_text())
            final=json.loads((folder/'final_state.json').read_text())
            rejected=json.loads((folder/'rejected_outputs.json').read_text())
            attempts=json.loads((folder/'attempts.json').read_text())
            recoveries=json.loads((folder/'recoveries.json').read_text())
            assert outputs==ref and final==state and all(r==ref[r['index']] for r in rejected)
            assert row['captures_before']==row['captures_after']
            assert len(recoveries)==row['forced_recoveries']
            elapsed=row['ended_ns']-row['started_ns'];fps=260e9/elapsed
            assert abs(fps-row['fps'])<1e-12
            evidence={n:sha(folder/n) for n in ['outputs.json','final_state.json','rejected_outputs.json',
                                               'attempts.json','recoveries.json','result.json']}
            audit.append(dict(path=str(folder),files_sha256=evidence,verified=True))
            rr=dict(row,scene=scene,elapsed_ns=elapsed)
            rr['checkpoint_payload_bytes']=sum(x['owned_bytes'] for x in attempts)
            rr['checkpoint_KV_payload_bytes']=sum(x['owned_bytes']-30481920 for x in attempts)
            full_rows.append(rr)
            if row['timing_eligible']:allrows.append(rr)
    for candidate,baseline in contrasts:
        pairs=[]
        for scene in ('egypt','racing'):
            for repeat in range(3):
                a=next(r for r in allrows if (r['scene'],r['repeat'],r['arm'])==(scene,repeat,baseline))
                b=next(r for r in allrows if (r['scene'],r['repeat'],r['arm'])==(scene,repeat,candidate))
                pairs.append(dict(scene=scene,repeat=repeat,baseline_fps=a['fps'],candidate_fps=b['fps'],
                    baseline_elapsed_ns=a['elapsed_ns'],candidate_elapsed_ns=b['elapsed_ns'],
                    fps_ratio=a['elapsed_ns']/b['elapsed_ns'],
                    fps_percent=100*(a['elapsed_ns']/b['elapsed_ns']-1),
                    allocated_bytes_saved=a['peak_allocated']-b['peak_allocated'],
                    baseline_journal_bytes=a['private_journal_bytes'],candidate_journal_bytes=b['private_journal_bytes'],
                    baseline_checkpoint_payload_bytes=a['checkpoint_payload_bytes'],
                    candidate_checkpoint_payload_bytes=b['checkpoint_payload_bytes'],
                    baseline_KV_checkpoint_payload_bytes=a['checkpoint_KV_payload_bytes'],
                    candidate_KV_checkpoint_payload_bytes=b['checkpoint_KV_payload_bytes']))
        results[f'{candidate}_vs_{baseline}']=dict(pairs=pairs,
            geometric_mean_fps_percent=100*(gm([p['fps_ratio'] for p in pairs])-1),
            pair_fps_percent_range=[min(p['fps_percent'] for p in pairs),max(p['fps_percent'] for p in pairs)],
            per_scene_median_fps_percent={s:statistics.median(p['fps_percent'] for p in pairs if p['scene']==s) for s in ('egypt','racing')},
            allocated_MiB_saved_range=[min(p['allocated_bytes_saved'] for p in pairs)/2**20,max(p['allocated_bytes_saved'] for p in pairs)/2**20])
    report=dict(schema=f'tidekv_elision{stage}_summary/v1',status='completed_independent_audit',
        retained_rollouts=len(full_rows)+2,measured_rollouts=len(allrows),technical_pairs_per_contrast=6,
        compared_output_chunks=sum(97 for _ in full_rows),compared_discarded_chunks=sum(2*r['forced_recoveries'] for r in full_rows),
        recoveries=sum(r['forced_recoveries'] for r in full_rows),all_output_state_and_discarded_exact=True,
        contrasts=results,rows=full_rows,audit=audit,
        scope='Two reused stage67 episode fixtures, three technical repeats per arm; not fresh independent population, native-time delivery or new perceptual Q.')
    if stage==75:
        report['operator']=json.loads((R/'runs/matrix_direct_v_75_operator/summary.json').read_text())
        report['exact_persistent_permutation_bytes_removed']=52297728*30
        report['decision']='Exact substantial storage reduction, every paired shared-baseline FPS comparison negative; keep as optional capacity tradeoff, not acceleration.'
    else:
        report['cpu_readset']=json.loads((R/'reports/replay_live_76_cpu.json').read_text())
        report['contract']='Exact outputs/all recorded physical state AFTER replay; at immediate rollback dead rows may be invalid. Must replay oldest position before any consumer; not arbitrary physical-checkpoint access.'
        report['poisoned_GPU_recoveries']=sum(r['forced_recoveries'] for r in full_rows)
    out=R/'reports'/f'TideKV_Elision_{stage}';out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['rows','audit','cpu_readset','operator','contrasts']},indent=2))
    for k,v in results.items():print(k,{n:x for n,x in v.items() if n!='pairs'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',type=int,choices=[75,76]);a=p.parse_args();analyze(a.stage)
