"""Audit all repeated controls, published outputs, suffix replay and final state."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import statistics

R=Path('/home/ws/work/kv_video_exp');B=R/'runs/matrix_borrowed_tail_58'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def stats(values):
    return dict(n=len(values),min=min(values),median=statistics.median(values),max=max(values),values=values)


def audit_run(folder, run, p, outputs, state):
    d=folder/run['label']
    for name,h in run['files_sha256'].items():assert sha(d/name)==h
    assert read(d/'outputs.json')==outputs and read(d/'final_state.json')==state
    rejected=read(d/'rejected_outputs.json');attempts=read(d/'attempts.json')
    recovery=read(d/'recoveries.json')
    assert all(x==outputs[x['index']] for x in rejected)
    assert run['exact_outputs'] and run['exact_complete_state'] and run['exact_discarded_outputs']
    assert run['published_chunks']==65 and run['output_frames']==260
    assert abs(run['fps']-260/run['wall_seconds'])<1e-9
    if run['timing_eligible']:assert run['captures_before']==run['captures_after']
    forced=run['arm'] in ('forced_reject','borrowed_reject')
    assert len(recovery)==run['forced_recoveries']==(3 if forced else 0)
    assert len(rejected)==(6 if forced else 0)
    assert run['attempted_chunks']==65+len(rejected)
    if run['arm']=='plain':
        assert attempts==[] and run['peak_slots']==0 and run['max_live_journal_bytes']==0
    else:
        assert run['peak_slots']==2 and len(attempts)==run['attempted_chunks']
        expected=[];epoch=0;first=True
        for i in range(32,97):
            expected.append((i,epoch,first));first=False
            if forced and i in p['rejection_points']:
                expected.extend([(i+1,epoch,False),(i,epoch+1,True)]);epoch+=1
        assert len(expected)==len(attempts)
        generations={0:0,1:0}
        for attempt,(index,expected_epoch,first) in zip(attempts,expected):
            assert attempt['index']==index and attempt['epoch']==expected_epoch
            slot=attempt['slot'];assert slot in generations
            generations[slot]+=1;assert attempt['generation']==generations[slot]
            assert attempt['journal_bytes']>0
            if run['method']=='native' or first:
                groups=[dict(lo=0,hi=30,owner='root_before_push')]
            else:
                group=10 if run['method']=='wavefront' else 30
                groups=[dict(lo=i,hi=i+group,owner='B_after_parent_group_event') for i in range(0,30,group)]
            assert attempt['groups']==groups
        for event,head in zip(recovery,p['rejection_points']):
            assert event['head']==event['next_position']==head
            assert event['discarded']==[head,head+1]
            assert event['history']==str(head-1) and event['restored_before_reuse']


def main():
    batch=read(B/'status.json');p=read(B/'protocol.json')
    assert batch['status']=='completed_borrowed_tail58_batch'
    for name,h in p['research_source_sha256'].items():assert sha(B/'sources'/name)==h
    scenes=[];rollouts=0;total_recoveries=0;attempted=0
    for scene in p['scenes']:
        folder=B/scene;status=read(folder/'status.json')
        job=next(x for x in batch['jobs'] if x['scene']==scene)
        assert sha(folder/'status.json')==job['result_sha256'] and job['returncode']==0
        assert status['status']=='completed_borrowed_tail58'
        assert read(folder/'protocol.json')==p
        assert len(status['runs'])==p['per_scene_total_runs']
        reference=R/'runs/matrix_wavefront_timed_01'/scene/'r-1_f0_native'
        outputs=read(reference/'outputs.json');state=read(reference/'final_state.json')
        seen=set();runs=[]
        for pos,run in enumerate(status['runs']):
            key=(run['repeat'],run['method'],run['arm']);assert key not in seen;seen.add(key)
            assert (run['repeat']==-1)==(pos<len(p['cells']))
            assert run['timing_eligible']==(run['repeat']>=0)
            audit_run(folder,run,p,outputs,state)
            if run['arm'].startswith('borrowed_'):
                assert run['max_live_journal_bytes']==508861440
                assert run['max_borrowed_alias_bytes']==298598400
                for a in read(folder/run['label']/'attempts.json'):
                    assert a['journal_bytes']==254430720
            elif run['arm']!='plain':
                assert run['max_live_journal_bytes']==807459840
                assert run['max_borrowed_alias_bytes']==0
                for a in read(folder/run['label']/'attempts.json'):
                    assert a['journal_bytes']==403729920
            else:
                assert run['max_borrowed_alias_bytes']==0
            total_recoveries+=run['forced_recoveries'];rollouts+=1;attempted+=run['attempted_chunks']
            runs.append({k:run[k] for k in ['label','repeat','method','arm','timing_eligible','fps',
                'wall_seconds','attempted_chunks','forced_recoveries','max_live_journal_bytes',
                'max_borrowed_alias_bytes','peak_allocated','peak_reserved']})
        expected={(r,m,a) for r in [-1]+list(range(p['measured_repeats'])) for m,a in p['cells']}
        assert seen==expected
        measured={(x['repeat'],x['method'],x['arm']):x for x in runs if x['timing_eligible']}
        cells=[]
        for method,arm in p['cells']:
            rows=[measured[r,method,arm] for r in range(p['measured_repeats'])]
            cells.append(dict(method=method,arm=arm,fps=stats([x['fps'] for x in rows]),
                owned_journal_peak_bytes=max(x['max_live_journal_bytes'] for x in rows),
                borrowed_alias_peak_bytes=max(x['max_borrowed_alias_bytes'] for x in rows),
                allocated_peak_bytes=max(x['peak_allocated'] for x in rows),
                reserved_peak_bytes=max(x['peak_reserved'] for x in rows)))
        paired=[]
        for name,left,right in [
            ('borrowed_vs_private_accept',('wavefront','borrowed_accept'),('wavefront','journal_accept')),
            ('borrowed_vs_private_reject',('wavefront','borrowed_reject'),('wavefront','forced_reject')),
            ('borrowed_net_vs_ordinary_plain',('wavefront','borrowed_accept'),('whole_stack_parallel_prepare','plain')),
            ('private_net_vs_ordinary_plain',('wavefront','journal_accept'),('whole_stack_parallel_prepare','plain')),
            ('wavefront_plain_vs_ordinary_plain',('wavefront','plain'),('whole_stack_parallel_prepare','plain')),
            ('borrowed_checkpoint_vs_wavefront_plain',('wavefront','borrowed_accept'),('wavefront','plain'))]:
            vals=[100*(measured[r,*left]['fps']/measured[r,*right]['fps']-1) for r in range(p['measured_repeats'])]
            paired.append(dict(comparison=name,fps_change_percent=stats(vals)))
        scenes.append(dict(scene=scene,cells=cells,paired=paired,runs=runs))
    assert rollouts==48 and total_recoveries==48
    result=dict(schema='matrix_borrowed_tail_GPU/v1',status='passed_exactness_and_cost_audit',
        utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(B/'protocol.json'),
        source_auditor_sha256=sha(Path(__file__)),rollouts=rollouts,forced_recoveries=total_recoveries,
        generated_blocks_including_prefix_and_replay=32*rollouts+attempted,
        new_model_download_bytes=0,new_media_transfer_bytes=0,
        output_and_complete_state_exact=True,scenes=scenes,
        owned_journal_peak=dict(baseline_bytes=807459840,candidate_bytes=508861440,
            saved_bytes=298598400,saved_percent=100*298598400/807459840),
        limits=['Two fixed input episodes and three randomized technical repeats per cell, not population confidence.',
            'Existing input is ready; this test measures all charged generation/recovery work but not live arrival or presentation deadlines.',
            'Canonical history borrowing eliminates private duplicates; borrowed alias bytes are not new allocations or reduced history capacity.',
            'Whole allocator peaks include all resident captured methods; report separately from exact journal ownership.',
            'Forced rejection is a recovery control, not speculative accuracy or a quality policy. No new human scores.',
            'Only full21-block rings and two pending entries are qualified; restore tail before overwriting its borrowed source.'])
    assert not (B/'analysis_01.json').exists()
    (B/'analysis_01.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    compact={k:v for k,v in result.items() if k!='scenes'}
    compact['scenes']=[{k:v for k,v in s.items() if k!='runs'} for s in scenes]
    out=R/'reports/TideKV_Matrix_Borrowed_Tail_58/summary.json'
    assert not out.exists();out.write_text(json.dumps(compact,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in compact.items() if k not in ['scenes','limits']}))


if __name__=='__main__':main()
