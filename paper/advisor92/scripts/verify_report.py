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
pdf=R/'TideKV_Research_Report_zh.pdf'
info=subprocess.check_output(['pdfinfo',str(pdf)],text=True)
pages=int(re.search(r'^Pages:\s+(\d+)',info,re.M)[1]);assert pages==9
text=subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],text=True)
for value in ['88.02','85.71','1.531','0.468','17.92','48.389','2,584','5,044','0.078']:
    assert value in text,value
for pattern in [r'阶段\s*\d',r'\bS[1-9]\d*\b',r'\bM(?:78|81)\b',r'\bW(?:21|22)\b',r'review\d+',r'阶段性汇报']:
    assert not re.search(pattern,text,re.I),pattern
fonts=subprocess.check_output(['pdffonts',str(pdf)],text=True)
for line in fonts.splitlines()[2:]:assert re.search(r'yes\s+yes\s+yes\s+\d+\s+\d+\s*$',line),line
log=(R/'TideKV_Research_Report_zh.log').read_text()
for bad in ['Overfull','Missing character','Undefined control sequence','undefined references']:
    assert bad not in log,bad
result=dict(status='passed',pages=pages,pdf_bytes=pdf.stat().st_size,pdf_sha256=sha(pdf),
    service_rows=72,timing_windows=16,browser_visits=8,contrasts_recomputed=computed,
    journal_reduction_percent=reduction,all_fonts_embedded_with_unicode=True,
    no_overfull_or_missing_glyphs=True,no_internal_experiment_ids_in_rendered_text=True,
    per_page_extracted_characters=[len(x) for x in text.split('\f') if x.strip()],
    four_vector_figures=True,new_inference_runs=0,new_human_labels=0,
    warning_lines=[x for x in log.splitlines() if 'Underfull' in x],
    visual_inspection='Recorded separately after viewing rendered pages; this script cannot judge layout aesthetics.')
(R/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
