"""Recompute all plotted metrics from the portable CSVs (Python standard library)."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'


def read(name):
    with (D/name).open() as f:
        return list(csv.DictReader(f))


def gm(xs):
    return math.exp(statistics.mean(math.log(x) for x in xs))


def main():
    provenance=json.loads((D/'provenance.json').read_text())
    for n,h in provenance['files'].items():
        assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h,n
    runs=read('service_runs.csv')
    for r in runs:
        for k in ['repeat','frames','elapsed_ns','peak_journal_bytes','peak_allocated_bytes','checkpoint_KV_payload_bytes']:
            r[k]=int(r[k])
        r['fps']=r['frames']*1e9/r['elapsed_ns']
    aggregates=[]
    pairs=[]
    for study in ['M78','M81']:
        rows=[r for r in runs if r['study']==study]
        for arm in sorted({r['arm'] for r in rows}):
            group=[r for r in rows if r['arm']==arm]
            aggregates.append(dict(study=study,arm=arm,runs=len(group),fps=gm(r['fps'] for r in group),
                time_ms_per_block=statistics.mean(r['elapsed_ns']/57e6 for r in group),
                log_MiB=max(r['peak_journal_bytes'] for r in group)/2**20,
                allocated_GiB_range=[min(r['peak_allocated_bytes'] for r in group)/2**30,
                                     max(r['peak_allocated_bytes'] for r in group)/2**30]))
        for r in [r for r in rows if r['arm']=='live_eager']:
            for b in [b for b in rows if b['arm']!='live_eager' and (b['trajectory'],b['repeat'])==(r['trajectory'],r['repeat'])]:
                pairs.append(dict(study=study,trajectory=r['trajectory'],repeat=r['repeat'],baseline=b['arm'],
                    fps_percent=100*(b['elapsed_ns']/r['elapsed_ns']-1)))
    m81={r['arm']:r for r in aggregates if r['study']=='M81'}
    old=m81['borrowed_eager']['time_ms_per_block']-m81['wavefront']['time_ms_per_block']
    new=m81['live_eager']['time_ms_per_block']-m81['wavefront']['time_ms_per_block']
    tax=dict(old_ms=old,new_ms=new,removed_percent=100*(1-new/old))
    wp=read('waypoint_timing.csv')
    for r in wp:
        for k in ['window_ms','p95_gap_ms','max_gap_ms']:r[k]=float(r[k])
        r['repeat']=int(r['repeat']);r['fps']=float(r['frames'])*1000/r['window_ms']
    wm=read('waypoint_memory.csv')
    for r in wm:
        for k in ['owned_bytes','scratch_bytes','correction_bytes']:r[k]=int(r[k])
    br=read('browser_runs.csv')
    for r in br:
        r['visit']=int(r['visit'])
        for k in ['host_fps','received_fps','callback_rate','callback_p95_ms','native_progress','clock_intersection_ms']:r[k]=float(r[k])
    aux=json.loads((D/'mechanism_auxiliary.json').read_text())
    b=aux['borrowed_tail_measured'];c=aux['cancellation29']
    assert b['baseline_bytes']-b['candidate_bytes']==b['saved_bytes']==298598400
    assert 100*(1-c['all_stop_total_clean_groups']/c['all_finish_total_clean_groups'])==c['maintenance_group_reduction_percent']
    assert c['accepted_clips']==8 and c['clean_groups_saved_over_best_simple']==0
    assert aux['borrowed_tail']['cases']==aux['borrowed_tail']['wrong_restore_order_failures']==57
    contrasts=[]
    for study in ['M78','M81']:
        for baseline in sorted({p['baseline'] for p in pairs if p['study']==study}):
            group=[p for p in pairs if (p['study'],p['baseline'])==(study,baseline)]
            contrasts.append(dict(study=study,baseline=baseline,gm_percent=100*(gm(1+p['fps_percent']/100 for p in group)-1),
                                  min_percent=min(p['fps_percent'] for p in group),max_percent=max(p['fps_percent'] for p in group)))
    output=dict(service_runs=runs,service_aggregates=aggregates,service_pairs=pairs,contrasts=contrasts,
        protection_tax=tax,waypoint_timing=wp,waypoint_memory=wm,browser=br,
        schema='tidekv_figure_data/v1', error_bars='No inferential confidence intervals; raw technical repeats are displayed.')
    (D/'derived.json').write_text(json.dumps(output,indent=2)+'\n')
    macros={'StrongGain':next(x['gm_percent'] for x in contrasts if (x['study'],x['baseline'])==('M81','ordinary')),
            'ProtectedGain':next(x['gm_percent'] for x in contrasts if (x['study'],x['baseline'])==('M81','borrowed_eager')),
            'DefaultGain':next(x['gm_percent'] for x in contrasts if (x['study'],x['baseline'])==('M78','native')),
            'ResidualCost':-next(x['gm_percent'] for x in contrasts if (x['study'],x['baseline'])==('M81','wavefront')),
            'TaxRemoved':tax['removed_percent'],
            'JournalSaved':100*(1-m81['live_eager']['log_MiB']/m81['borrowed_eager']['log_MiB'])}
    (D/'metrics.tex').write_text('% Generated from portable CSVs; do not hand-edit.\n'+''.join(
        '\\newcommand{\\'+k+'}{'+f'{v:.2f}'+'}\n' for k,v in macros.items()))
    labels={'native':'Native default','ordinary':'Strong ordinary','wavefront':'Pure wavefront',
            'borrowed_eager':'Protected','live_eager':'\\method{}'}
    lines=['% Generated from service_runs.csv.',r'\begin{tabular}{@{}llrr@{}}',
           r'\toprule Study & Arm & FPS & Log (MiB) \\',r'\midrule']
    for study,order in [('M78',['native','ordinary','wavefront','live_eager']),
                        ('M81',['ordinary','wavefront','borrowed_eager','live_eager'])]:
        if study=='M81':lines.append('\\midrule')
        for i,arm in enumerate(order):
            r=next(r for r in aggregates if (r['study'],r['arm'])==(study,arm))
            lines.append(f"{study if i==0 else ''} & {labels[arm]} & {r['fps']:.3f} & {r['log_MiB']:.3f} \\\\")
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (D/'service_table.tex').write_text('\n'.join(lines)+'\n')
    assert len(runs)==72 and len(wp)==16 and len(br)==8
    print(json.dumps(dict(status='verified',service_runs=len(runs),paired_contrasts=len(pairs),tax_removed_percent=tax['removed_percent'])))


if __name__=='__main__':
    main()
