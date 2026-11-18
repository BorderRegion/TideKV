"""Recompute headline comparisons from raw small tables and inspect the built PDF."""
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[1]
D = json.loads((R/'data/report_data.json').read_text())
rows=list(csv.DictReader((R/'data/service_runs.csv').open()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fps(r):return int(r['frames'])*1e9/int(r['elapsed_ns'])
def ratios(study,arm):
    selected=[r for r in rows if r['study']==study]
    ref={(r['trajectory'],r['repeat']):r for r in selected if r['arm']==arm}
    return [fps(r)/fps(ref[r['trajectory'],r['repeat']]) for r in selected if r['arm']=='live_eager']
computed=[]
for c in D['derived']['contrasts']:
    v=ratios(c['study'],c['baseline']);g=(math.exp(statistics.mean(map(math.log,v)))-1)*100
    assert abs(g-c['gm_percent'])<1e-10
    computed.append(dict(study=c['study'],baseline=c['baseline'],percent=g,pairs=len(v)))
old={int(r['peak_journal_bytes']) for r in rows if r['study']=='M81' and r['arm']=='borrowed_eager'}
new={int(r['peak_journal_bytes']) for r in rows if r['study']=='M81' and r['arm']=='live_eager'}
assert old=={254430720} and new=={30481920}
reduction=(1-next(iter(new))/next(iter(old)))*100
assert round(reduction,2)==88.02
assert len(rows)==72
assert len(list(csv.DictReader((R/'data/waypoint_timing.csv').open())))==16
assert len(list(csv.DictReader((R/'data/browser_runs.csv').open())))==8
for x in D['contribution']['host_deadlines08']:
    assert abs(100*x['baseline_misses']/x['eligible_inputs']-x['baseline_miss_percent'])<1e-10
    assert abs(100*x['candidate_misses']/x['eligible_inputs']-x['candidate_miss_percent'])<1e-10
# Reaggregate all actual-arrival runs, retaining the control arm and both schedules.
lg=D['lingbot_cancel'];assert len(lg['runs'])==96
cancel_checks=[]
for g in lg['groups']:
    runs=[r for r in lg['runs'] if r['policy']==g['policy'] and r['mode']==g['mode']]
    responses=[e for r in runs for e in r['responses']]
    assert len(runs)==16 and len(responses)==80
    misses=sum(e['miss_200ms'] for e in responses)
    assert misses==g['misses_200ms']
    assert sorted(set(r['frames_in_3s'] for r in runs))==g['frames_in_3s_values']
    assert max(r['max_host_chunk_gap_ms'] for r in runs)==g['max_host_chunk_gap_ms']
    cancel_checks.append(dict(policy=g['policy'],mode=g['mode'],runs=len(runs),events=len(responses),misses=misses))
ls={g['arm']:g for g in D['lingbot_shared']['groups']}
def extra(prefix,key):
    i=ls[prefix+'_interleaved'];o=ls[prefix+'_immediate']
    return i[key]-o[key]
extra_before=extra('old','peak_allocated_GiB');extra_after=extra('shared','peak_allocated_GiB')
assert round((1-extra_after/extra_before)*100,2)==91.19
net_before=ls['old_interleaved']['cycle_means']['total_ms']-ls['old_immediate']['cycle_means']['total_ms']
net_after=ls['shared_interleaved']['cycle_means']['total_ms']-ls['shared_immediate']['cycle_means']['total_ms']
assert round(net_before,3)==21.572 and round(net_after,3)==1.971
assert round((1-net_after/net_before)*100,2)==90.86
pdf=R/'TideKV_Research_Report_zh.pdf'
info=subprocess.check_output(['pdfinfo',str(pdf)],text=True)
pages=int(re.search(r'^Pages:\s+(\d+)',info,re.M)[1]);assert 1 <= pages <= 10
text=subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],text=True)
external=json.loads((R/'data/external_provenance.json').read_text())
assert external['valid_full']==external['valid_steady']==18 and len(external['arms'])==6
pages_text = [page for page in text.split('\f') if page.strip()]
external_pages = [page for page in pages_text if '全段 FPS' in page and '私有保护' in page]
assert len(external_pages) == 1
page = external_pages[0]
compact=lambda s: re.sub(r'\s+', '', s).replace('＋','+').replace('（','(').replace('）',')')
for arm in external['arms'].values():
    row=[line for line in page.splitlines() if compact(arm['label']) in compact(line)]
    table_values=[f"{arm[key]:.2f}" for key in ['full_fps','steady_fps','steady_GiB']]
    table_values.append(f"{arm['private_MiB']:.1f}")
    assert any(compact(line).endswith(''.join(table_values)) for line in row),(arm,row)
for term in ['Speculative Forcing','独立','49,920','45.05','0.354','0.002']:
    assert compact(term) in compact(page),term
for value in ['88.02','85.71','1.531','0.468','17.92','1,160.86','2,584','5,044','0.078','14.39','91.19','21.572','1.971','34/80','16/80']:
    assert value in text,value
for sheet in pages_text:
    assert '研究进展汇报·2026年11月17日' in compact(sheet)
for removed in ['TideKV/朝汐','2026年11月18日','真实运行链路是否保留收益','WebRTC','无头浏览器',
                '48.389','47.887','最值得推进','不能从相对百分比','原生60FPS达标证明',
                '结论限于相应工作点','不是复制内核计时','为什么这些省略是正确的，边界在哪里']:
    assert removed not in compact(text),removed
for pattern in [r'阶段\s*\d',r'\bS[1-9]\d*\b',r'\bM(?:78|81)\b',r'\bW(?:21|22)\b',r'review\d+',r'阶段性汇报']:
    assert not re.search(pattern,text,re.I),pattern
fonts=subprocess.check_output(['pdffonts',str(pdf)],text=True)
for line in fonts.splitlines()[2:]:assert re.search(r'yes\s+yes\s+yes\s+\d+\s+\d+\s*$',line),line
log=(R/'TideKV_Research_Report_zh.log').read_text()
for bad in ['Overfull','Missing character','Undefined control sequence','undefined references']:
    assert bad not in log,bad
result=dict(status='passed',pages=pages,pdf_bytes=pdf.stat().st_size,pdf_sha256=sha(pdf),
    service_rows=72,timing_windows=16,browser_visits=8,contrasts_recomputed=computed,
    journal_reduction_percent=reduction,
    lingbot_extra_memory_reduction_percent=(1-extra_after/extra_before)*100,
    lingbot_net_cycle_cost_reduction_percent=(1-net_after/net_before)*100,
    cancellation_groups_recomputed=cancel_checks,all_fonts_embedded_with_unicode=True,
    no_overfull_or_missing_glyphs=True,no_internal_experiment_ids_in_rendered_text=True,
    per_page_extracted_characters=[len(x) for x in text.split('\f') if x.strip()],
    vector_figures=(R/"main.tex").read_text().count(chr(92)+"fig{"),external_formal_runs=external['valid_full'],external_warmups=6,
    external_cost_raw_sha256=external['sha256'],new_human_labels=0,
    warning_lines=[x for x in log.splitlines() if 'Underfull' in x],
    visual_inspection='Recorded separately after viewing rendered pages; this script cannot judge layout aesthetics.')
(R/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
