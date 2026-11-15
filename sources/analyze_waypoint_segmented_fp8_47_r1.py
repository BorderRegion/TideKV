"""CPU-only raw audit and frozen-rule feasibility analysis for segmented FP8."""
import hashlib
import json
from pathlib import Path
import statistics
from fractions import Fraction

R=Path('/home/ws/work/kv_video_exp')
B=R/'runs/waypoint_segmented_fp8_47_r1'
O=R/'reports/Waypoint_Segmented_FP8_47_r1'
PROTOCOL_SHA='0fa1c334584744ce96a3ffae28bb8f11819ad98c0b3b11087e696e9615f5964d'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def describe(xs):
    return dict(count=len(xs),min=min(xs),mean=statistics.mean(xs),median=statistics.median(xs),max=max(xs))


def calendar(maintenance, count=384):
    # Index j0 is model frame137, whose residue is1. Same clocks/G/bookkeeping as46.
    cost=[round((63+.1+maintenance[(137+j)%8])*1e6) for j in range(count+16)]
    if sum(cost[:8])>=round(Fraction(32*10**9,60)):
        return dict(feasible=False,cycle_ms=sum(cost[:8])/1e6,latest=None)
    due=lambda j:round(Fraction(4*(j+1)*10**9,60))
    starts=[]
    for j in range(count):
        charged=0;candidates=[]
        for k in range(8):
            candidates.append(due(j+k)-63_000_000-charged)
            charged+=cost[j+k]
        starts.append(min(candidates))
    assert all(starts[j]+cost[j]<=starts[j+1] for j in range(count-1))
    assert all(t+63_000_000<=due(j) for j,t in enumerate(starts))
    return dict(feasible=True,cycle_ms=sum(cost[:8])/1e6,latest=starts)


def main():
    import torch
    from probe_waypoint_consumer_deferral_19 import tree_signature,tensor_sha,digest
    assert not torch.cuda.is_initialized()
    status=json.loads((B/'status.json').read_text())
    assert status['status']=='completed_segmented47' and status['qualification_passed']
    assert status['sampler_pid'] is None and status['cost_trials']==12
    proc=Path('/proc',str(status['pid']),'stat')
    assert not proc.exists() or proc.read_text().split(') ',1)[1].split()[19]!=status['proc_start_ticks']
    assert status['canonical_isolation_passed'] and status['scoped_publication_passed']
    assert status['cached_conditioning_unchanged'] and status['fourstep_schedule_restored']
    assert status['total_generated_blocks']==212
    assert sha(B/'sources/Waypoint_Segmented_FP8_47_r1_protocol.json')==PROTOCOL_SHA
    sources=json.loads((B/'source_manifest.json').read_text())
    for a in sources['files']:
        p=Path(a['path']);assert p.stat().st_size==a['bytes'] and sha(p)==a['sha256'],str(p)
    files=[B/'status.json',B/'source_manifest.json',B/'parent_derivation.json',B/'qualification_summary.json',B/'costs.json',B/'component_spans.json',Path(__file__)]
    derivation=json.loads((B/'parent_derivation.json').read_text())
    q=json.loads((B/'qualification_summary.json').read_text())
    assert all(q['same_visibility'].values()) and len(q['guards'])==3
    assert q['all_private_isolation_checks']==q['all_scoped_publication_checks']==8
    for a in status['raw_artifacts']:
        p=Path(a['path']);assert p.stat().st_size==a['bytes'] and sha(p)==a['sha256']
    saved=torch.load(derivation['artifact']['path'],map_location='cpu',mmap=True,weights_only=True)
    assert tree_signature(saved['snapshot'])==derivation['parent_signature']
    assert tree_signature(saved['before_generation'])==derivation['before_signature']
    assert tensor_sha(saved['clean'])==derivation['clean_sha256']
    assert int(saved['before_generation']['frame_ts'])==256 and int(saved['snapshot']['frame_ts'])==257
    assert saved['before_generation']['pool']['latest']==saved['snapshot']['pool']['latest']==255
    assert [r['index'] for r in saved['bridge']]==list(range(137,257))
    assert saved['source_prefix']==derivation['source_prefix']
    prefix=Path(saved['source_prefix']['path']);assert sha(prefix)==saved['source_prefix']['sha256']
    del saved
    raw=torch.load(q['raw']['path'],map_location='cpu',mmap=True,weights_only=True)
    records={};checked_RGB=0;checked_KV=0;differences={}
    for arm,values in raw.items():
        path=B/f'qualification_{arm}.json';files.append(path);rec=json.loads(path.read_text());records[arm]=rec
        assert rec['new_graphs']==0 and rec['tasks_drained']
        assert digest(rec['final'])==rec['final_sha256']
        assert set(values['corrections'])==set(range(24))
        for j,v in values['corrections'].items():
            assert torch.isfinite(v).all() and tensor_sha(v)==rec['correction_hashes'][str(j)];checked_KV+=1
        for out,row in zip(values['outputs'],rec['rows'],strict=True):
            assert out['index']==row['index'] and tensor_sha(out['rgb'])==row['rgb_sha256']
            assert tensor_sha(out['latent'])==row['latent_sha256'] and torch.isfinite(out['latent']).all()
            assert out['rgb'].shape==(4,512,1024,3) and out['rgb'].dtype==torch.uint8;checked_RGB+=4
        if arm!='native_P8':
            dif=[]
            for j in range(24):
                a,b=raw['native_P8']['corrections'][j],values['corrections'][j];d=a.float()-b.float()
                diff=dict(elements=a.numel(),different=int(torch.count_nonzero(a!=b)),max_abs=float(d.abs().max()),relative_L2=float(d.norm()/a.float().norm().clamp_min(1e-30)))
                assert diff==q['native_correction_differences'][arm][j]
                dif.append(diff)
            differences[arm]=dict(differing_elements=sum(x['different'] for x in dif),total_elements=sum(x['elements'] for x in dif),max_abs=max(x['max_abs'] for x in dif),max_layer_relative_L2=max(x['relative_L2'] for x in dif))
    assert checked_RGB==36 and checked_KV==96
    for k in ['rows','correction_hashes','final','events']:
        assert records['private_progressive_P8'][k]==records['progressive_P8'][k]
    for arm in ['private_progressive_P8','progressive_P8']:
        rec=records[arm];assert len(rec['isolation'])==len(rec['retirements'])==4
        assert [(x['part'],x['at']) for x in rec['retirements']]==[(j,256+j) for j in range(4)]
    costs=json.loads((B/'costs.json').read_text());assert len(costs)==12
    groups={}
    expected_orders=[['native_P8','private_progressive_P8','progressive_P8','raw_split'],['progressive_P8','native_P8','private_progressive_P8','raw_split'],['private_progressive_P8','progressive_P8','native_P8','raw_split']]
    for rep in range(3):assert [c['arm'] for c in costs if c['repeat']==rep]==expected_orders[rep]
    for c in costs:
        assert c['new_graphs']==0 and sum(r['parts'] for r in c['rows'])==4
        expected=[256] if c['arm']=='raw_split' else list(range(256,260))
        assert [r['frame'] for r in c['rows']]==expected
        assert c['total_ms']==sum(r['wall_ms'] for r in c['rows'])
        groups.setdefault(c['arm'],[]).append(c)
    summaries={}
    for arm,runs in groups.items():
        summaries[arm]=dict(total_maintenance_ms=describe([r['total_ms'] for r in runs]),
            boundary_ms={str(i):describe([row['wall_ms'] for r in runs for row in r['rows'] if row['frame']==i]) for i in ([256] if arm=='raw_split' else range(256,260))},
            max_owned_bytes=max(r['max_owned_bytes'] for r in runs),max_scratch_bytes=max(r['max_scratch_bytes'] for r in runs),max_correction_bytes=max(r['max_correction_bytes'] for r in runs),max_old_slots=max(r['max_old_slots'] for r in runs))
    native_max=summaries['native_P8']['boundary_ms']['256']['max']
    inactive_max=max(summaries['native_P8']['boundary_ms'][str(i)]['max'] for i in range(257,260))
    native_fit=native_max<=19 and inactive_max<=.3
    feasibility=dict(native_guards_hold_in_cost_trials=native_fit,native_full_max_ms=native_max,native_provisional_max_ms=inactive_max,G_ms=63,bookkeeping_ms=.1,ordinary_full_guard_ms=19,inactive_guard_ms=.3,eligible_for_freezing_live_comparison=False)
    if native_fit:
        margin=(19-native_max)/4
        part_guards=[summaries['progressive_P8']['boundary_ms'][str(i)]['max']+margin for i in range(256,260)]
        ordinary=calendar([19]+[.3]*7);progressive=calendar(part_guards+[.3]*4)
        feasibility.update(full_guard_margin_per_part_ms=margin,progressive_part_guards_ms=part_guards,ordinary_cycle_ms=ordinary['cycle_ms'],progressive_cycle_ms=progressive['cycle_ms'],progressive_calendar_feasible=progressive['feasible'])
        if progressive['feasible']:
            deltas=[(b-a)/1e6 for a,b in zip(ordinary['latest'],progressive['latest'],strict=True)]
            feasibility.update(later_admission_ms=describe(deltas),eligible_for_freezing_live_comparison=statistics.mean(deltas)>0)
    spans=json.loads((B/'component_spans.json').read_text())
    for c in spans:
        labels=[x['label'] for x in c['spans']]
        assert labels.count('prepare')==1 and all(labels.count(f'segment_{i}')==1 for i in range(4))
        assert labels.count('maintenance')==(4 if c['arm']=='progressive_P8' else 0)
    result=dict(status='completed_segmented47_CPU_audit',protocol_sha256=PROTOCOL_SHA,qualification_passed=True,
        generated_blocks=212,complete_parent_states=1,parent_before_after_snapshots_audited=2,
        RGB_frames_hashchecked=checked_RGB,correction_tensors_hashchecked=checked_KV,
        same_visibility= q['same_visibility'],private_isolation_checks=8,scoped_publication_checks=8,GPU_negative_guards=3,
        native_correction_differences=differences,costs=summaries,component_diagnostics=spans,
        feasibility=feasibility,new_continuous_runs=0,new_human_Q=0,raw_artifacts=status['raw_artifacts'],raw_bytes=sum(a['bytes'] for a in status['raw_artifacts']),
        CUDA_initialized=False,scope=['Single full-history parent, qualification/calibration not liveFPS/latency or quality.',
        'All maintenance costs include publication/bookkeeping and final synchronization; separate componentGPUspans contain GPUidle/launchgap too, notpurekernelcompute.',
        'Raw splitting skips version protection/publication and is computational attribution only.',
        'Progressive vs samevisibilityprivate equality is oneprocessmechanismcontrol; native differences are reported and not assignedhumanQ.',
        'Frozen feasibility rule uses in-sample worst costs; a future paired actualdeadline/freshness trial is still required.',
        'Native43bothphasepromotiongate remains failed; this is the new46strongbaseline freshness question.'])
    assert not torch.cuda.is_initialized();O.mkdir(exist_ok=False)
    (O/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    manifest=dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files],raw_artifacts=status['raw_artifacts'])
    (O/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],costs=summaries,feasibility=feasibility,native_differences=differences,raw_bytes=result['raw_bytes'])))


if __name__=='__main__':main()
