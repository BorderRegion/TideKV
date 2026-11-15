"""Recover quality provenance and evaluate existing native-time application gates.

CPU/metadata only. Frozen reports and output digests are read without rewriting
them. This adds a quality-to-exact-execution bridge, not new human labels.
"""
import csv,datetime,hashlib,json,statistics,subprocess
from pathlib import Path

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
OUT=R/'reports/TideKV_Application_Closure_65'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def main():
    assert not OUT.exists()
    protocol=read(D/'TideKV_Application_Closure_65_protocol.json')
    for n,h in protocol['source_sha256'].items():assert sha(R/n)==h,n
    bridge=read(D/'Matrix_Existing_Review_Bridge_01.json')
    review_root=R/'review_packages/RTX5080_Composite_Q_Confirm_V3_Received_01'
    labels={x['id']:x for x in csv.DictReader((review_root/'composite_q_policy_v3_confirmation_labels.csv').open(encoding='utf-8-sig'))}
    mapping={x['id']:x for x in read(review_root/'private_mapping.json')}
    for n,h in bridge['source_sha256'].items():
        p=D/n if n=='Matrix_Existing_Review_Output_Bridge_Raw_01.json' else R/'review_packages'/n
        assert sha(p)==h,n
    reviews=[]
    for item in bridge['reviews']:
        row=labels[item['task_id']];m=mapping[item['task_id']]
        assert row['acceptable']==item['acceptable'] and row['rubric_version']==item['rubric_version']
        assert {k:int(row[k]) for k in ['A','T','S','V']}==item['components']
        assert m['policy']=='full_reference' and m['scene']==item['scene'] and m['fps']==40
        assert m['start']==item['start_seconds'] and m['end']==item['end_seconds']
        reviews.append(item)
    timed=read(R/'runs/matrix_wavefront_timed_01/analysis_01.json')
    borrowed=read(R/'runs/matrix_borrowed_tail_58/analysis_01.json')
    batch=read(R/'runs/matrix_borrowed_tail_58/status.json')
    scenes=[];linked_runs=0
    for scene in ['ancient-egypt','racing']:
        old=next(x for x in bridge['raw_output_bridge'] if x['scene']==scene)
        assert sha(Path(old['old_source']))==old['old_outputs_sha256']
        assert sha(Path(old['new_reference']))==old['new_outputs_sha256']
        previous=[json.loads(x) for x in Path(old['old_source']).read_text().splitlines()]
        reference=read(Path(old['new_reference']))
        normalize=lambda rows:[(x.get('index',x.get('chunk')),x['latent'],x['rgb']) for x in rows]
        assert len(reference)==len(previous)==97 and normalize(previous)==normalize(reference)
        folder=R/'runs/matrix_borrowed_tail_58'/scene;state=read(folder/'status.json')
        job=next(x for x in batch['jobs'] if x['scene']==scene)
        assert sha(folder/'status.json')==job['result_sha256'] and job['returncode']==0
        for run in state['runs']:
            p=folder/run['label']/'outputs.json';assert sha(p)==run['files_sha256']['outputs.json']
            assert read(p)==reference;linked_runs+=1
        st=next(x for x in timed['scenes'] if x['scene']==scene);pairs=[]
        raw40=[]
        for row in st['rows']:
            if row['fps']!=40:continue
            label=f'r{row["repeat"]}_f40_{row["method"]}'
            root=R/'runs/matrix_wavefront_timed_01'/scene/label
            run=next(x for x in read(root.parent/'status.json')['runs'] if x['label']==label)
            hostpath=root/'host_records.json';assert sha(hostpath)==run['files_sha256']['host_records.json']
            host=read(hostpath);receipts=host['receipts'];callbacks=host['callbacks']
            delay=[(c['host_callback_ns']-r['event']['arrived_ns'])/1e6 for r,c in zip(receipts,callbacks)]
            assert delay==row['delay_ms']['values'] and statistics.median(delay)==row['delay_ms']['median']
            assert all(r['event']['arrived_ns']<=r['admitted_ns']<=c['host_callback_ns'] for r,c in zip(receipts,callbacks))
            assert all(c['host_callback_ns']<=r['event']['deadlines_ns']['100'] for r,c in zip(receipts,callbacks))
            raw40.append(dict(method=row['method'],repeat=row['repeat'],delay_median_ms=statistics.median(delay),delay_max_ms=max(delay),deadline100_misses=0))
        for repeat in range(3):
            by={x['method']:x for x in raw40 if x['repeat']==repeat}
            pairs.append(dict(repeat=repeat,delay_median_change_ms=by['wavefront']['delay_median_ms']-by['whole_stack_parallel_prepare']['delay_median_ms']))
        costs=next(x for x in borrowed['scenes'] if x['scene']==scene)
        ordinary=next(x for x in costs['cells'] if x['method']=='whole_stack_parallel_prepare' and x['arm']=='plain')
        candidate=next(x for x in costs['cells'] if x['arm']=='borrowed_accept')
        work=[4000/x for x in candidate['fps']['values']]
        scenes.append(dict(scene=scene,old_quality=[x for x in reviews if x['scene']==scene],
            raw_output_hash_bridge97=True,borrowed58_identical_output_runs=len(state['runs']),
            bridge_scope='Only the original reviewed clip frames at40FPS inherit those existing labels. This does not rate live presentation or all97blocks.',
            native40_delay_pairs=pairs,native40_rows=raw40,
            borrowed58_cycle_ms=dict(min=min(work),median=statistics.median(work),max=max(work)),
            native40_block_budget_ms=100,native60_block_budget_ms=4000/60,
            same_work_60_shortfall_percent=100*(statistics.median(work)/(4000/60)-1),
            native60_transfer_scope='58is40FPSfixture service cost. Arithmetic only; not a measurement on new60FPSengine inputs.',
            full60_given_same_work_feasible=all(x<4000/60 for x in work)))
    assert linked_runs==48
    pilot=read(R/'runs/online_two_step_refresh_pilot_01/status.json')
    pilot_protocol=read(R/'runs/online_two_step_refresh_pilot_01/protocol.json')
    audit=read(R/'runs/online_two_step_refresh_pilot_01/audit.json')
    assert pilot['status']=='completed' and pilot_protocol['fps']==60 and pilot_protocol['raw_steps']==[1000,500]
    assert audit['status']=='audited_complete' and audit['runs']==4
    live=[]
    for run in pilot['runs']:
        z=run['session'];row=next(x for x in audit['rows'] if x['run_id']==run['run_id'])
        assert row['scene']==run['scene'] and row['policy']==run['policy']
        live.append(dict(run_id=run['run_id'],scene=run['scene'],policy=run['policy'],online_fps=z['online_fps'],
            model_fps=z['model_fps'],actual_raw_steps=z['steps'],
            simulation_progress_per_browser_second=[b['simulation_progress_per_browser_second'] for b in row['simulation_progress_bins']],
            scope=pilot_protocol['scope']))
    result=dict(schema='tidekv_application_closure65/v1',status='completed_CPU_provenance_and_application_gate_audit',
        checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(D/'TideKV_Application_Closure_65_protocol.json'),auditor_sha256=sha(Path(__file__)),
        scenes=scenes,linked_borrowed58_runs=linked_runs,existing_human_labels_rechecked=4,raw40_host_runs_recomputed=18,
        existing_native60_two_step_pilot=live,
        decisions=['Restore limited40FPSracing acceptability provenance to exact58outputs; retain Egypt borderline/no.',
            'Do not launch another40FPSdeadline run: prior paired differences are small and mixed, all100msdeadlines already met.',
            'Do not launch full-maintenance two-step native60qualification merely because engine supports60: actual older native60pilot already shows insufficient average capacity; new58same-work service remainsabout50FPS.',
            'Rendering at another supported cadence creates new inputs and quality scope, not a free relabeling of40FPSaccepted clips.',
            'Close evaluated137/61/64signals as negative results, not as a demand for a guaranteed positive predictor before research can finish.',
            'Next complete the requirement-to-evidence deliverable audit and reproducible mechanism report; identify genuine missing execution separately from negative scientific outcomes.'],
        new_GPU_runs=0,new_human_labels=0,model_download_bytes=0,media_or_tensor_transfer_bytes=0,
        limitations=['No new application-performance or quality measurement.','Exact rawRGB hashes connect old clip judgments to same frames only; no unconditional acceptance certification.','No gate is a theorem about allmodels or workloads.','Native live60pilot is one run per scene/policy with unpaired engine trajectories, not causal method efficacy.'])
    OUT.mkdir();write(OUT/'summary.json',result)
    print(json.dumps(dict(status=result['status'],scenes=[dict(scene=x['scene'],old_acceptance=[r['acceptable'] for r in x['old_quality']],delay_changes_ms=[p['delay_median_change_ms'] for p in x['native40_delay_pairs']],same_work_60_shortfall_percent=x['same_work_60_shortfall_percent']) for x in scenes],linked_runs=linked_runs)))

if __name__=='__main__':main()
