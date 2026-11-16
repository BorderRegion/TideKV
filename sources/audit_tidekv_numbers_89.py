import argparse, json, math, statistics, hashlib
from pathlib import Path
parser=argparse.ArgumentParser(description='Recompute archived Matrix81 contrasts without GPU execution.')
parser.add_argument('--repository', type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument('--output', type=Path)
args=parser.parse_args()
M=args.repository
source=M/'evidence/TideKV_Transfer_81_summary.json'
x=json.loads(source.read_text())
rows=[r for r in x['rows'] if r['timing_eligible']]
assert len(rows)==48
by={(r['scene'],r['repeat'],r['arm']):r for r in rows}
assert len(by)==48
for r in rows:
    assert r['elapsed_ns']==r['ended_ns']-r['started_ns']
    assert math.isclose(r['fps'],r['output_frames']*1e9/r['elapsed_ns'],rel_tol=1e-14)
    assert r['captures_before']==r['captures_after']
    assert r['exact_outputs'] and r['exact_complete_state_after_retry'] and r['callbacks_inside_original_push']
contrasts={}
for name,reported in x['contrasts'].items():
    cand,baseline=name.split('_vs_')
    ratios=[]
    for scene,rep,arm in by:
        if arm!=cand:continue
        a=by[scene,rep,arm];b=by[scene,rep,baseline]
        assert a['output_frames']==b['output_frames']==228
        ratios.append(b['elapsed_ns']/a['elapsed_ns'])
    gm=(math.exp(statistics.mean(math.log(r) for r in ratios))-1)*100
    assert math.isclose(gm,reported['geometric_mean_fps_percent'],abs_tol=1e-12)
    contrasts[name]={'paired_geometric_mean_percent':gm,'pairs':len(ratios),'positive_pairs':sum(r>1 for r in ratios),'range_percent':[(min(ratios)-1)*100,(max(ratios)-1)*100]}
B=30*405*24*128*2; C=30481920
assert x['strong_same_release_journal_bytes']==3*B+C
assert x['new_journal_bytes']==C and x['private_KV_snapshot_bytes']==0
for r in rows:
    if r['arm']=='live_eager':assert r['checkpoint_KV_payload_bytes']==0 and r['checkpoint_payload_bytes']==57*C
    if r['arm']=='borrowed_eager':assert r['checkpoint_KV_payload_bytes']==57*3*B and r['checkpoint_payload_bytes']==57*(3*B+C)
means={a:statistics.mean(r['elapsed_ns']/57/1e6 for r in rows if r['arm']==a) for a in {r['arm'] for r in rows}}
tax_old=means['borrowed_eager']-means['wavefront'];tax_new=means['live_eager']-means['wavefront']
result={'schema':'tidekv_review89_numeric_recalculation/v1','status':'passed','source':str(source.relative_to(M)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'timed_rows':48,'contrasts':contrasts,'geometric_fps_by_arm':{a:math.exp(statistics.mean(math.log(r['fps']) for r in rows if r['arm']==a)) for a in means},'mean_block_ms':means,'protection_tax_ms':{'old':tax_old,'new':tax_new,'reduction_percent':(1-tax_new/tax_old)*100},'logical_checkpoint_KV_bytes_eliminated_per_57_blocks':57*3*B,'journal_bytes':{'before':3*B+C,'after':C,'reduction_percent':(1-C/(3*B+C))*100},'retained':len(x['rows']),'callbacks':sum(r['callback_count'] for r in x['rows']),'recoveries':sum(r['rejected_before_publication'] for r in x['rows']),'scope':'Independent recomputation from archived integer rows, not a new GPU run or independent sample population; no physical bandwidth assertion.'}
assert result['recoveries']==4 and result['callbacks']==5432
if args.output: args.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
