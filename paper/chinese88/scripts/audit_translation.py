"""Check structural/numerical correspondence and Chinese PDF integrity."""
import collections
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EN=ROOT.parent/'submission'
en=(EN/'main.tex').read_text()
zh=(ROOT/'main_zh.tex').read_text()
def matches(pattern,s):return collections.Counter(re.findall(pattern,s))
assert matches(r'\\label\{([^}]+)\}',en)==matches(r'\\label\{([^}]+)\}',zh)
assert matches(r'\\cite\{([^}]+)\}',en)==matches(r'\\cite\{([^}]+)\}',zh)
assert len(re.findall(r'\\section\{',en))==len(re.findall(r'\\section\{',zh))==9
assert len(re.findall(r'\\subsection\{',en))==len(re.findall(r'\\subsection\{',zh))
assert matches(r'\d+(?:\.\d+)?(?:--\d+(?:\.\d+)?)?\\%',en)==matches(r'\d+(?:\.\d+)?(?:--\d+(?:\.\d+)?)?\\%',zh)
for environment in ['equation','align']:
    pattern=r'\\begin\{'+environment+r'\}(.*?)\\end\{'+environment+r'\}'
    assert [re.sub(r'\s+','',s) for s in re.findall(pattern,en,re.S)]==[re.sub(r'\s+','',s) for s in re.findall(pattern,zh,re.S)]
for macro in ['StrongGain','ProtectedGain','DefaultGain','ResidualCost','TaxRemoved','JournalSaved']:
    assert en.count('\\'+macro)==zh.count('\\'+macro),macro
et=(EN/'data/service_table.tex').read_text();zt=(ROOT/'data/service_table_zh.tex').read_text()
assert re.findall(r'\d+(?:\.\d+)?',et)==re.findall(r'\d+(?:\.\d+)?',zt)
log=(ROOT/'TideKV_Chinese_88.log').read_text(errors='replace')
assert 'Missing character:' not in log
assert 'undefined references' not in log
assert not re.search(r'(?:Citation|Reference) .+ undefined',log)
overfull=[float(s) for s in re.findall(r'Overfull \\[hv]box \(([\d.]+)pt too',log)]
assert not any(v>.5 for v in overfull),overfull
from xml.etree import ElementTree as ET
for figure in (ROOT/'figures').glob('fig*.svg'):
    labels=[''.join(t.itertext()) for t in ET.parse(figure).iter('{http://www.w3.org/2000/svg}text')]
    assert not any(re.search(r'Default|Strong ordinary|Protected|Pure wavefront|Same-visibility|progressive|Atomic',t) for t in labels),figure
import fitz
pdf=ROOT/'TideKV_Chinese_88.pdf';doc=fitz.open(pdf)
full='\n'.join(p.get_text() for p in doc)
assert '??' not in full and '版本化' in full
assert not any(x in full for x in ['BorderRegion','chaoxi.online','/home/'])
fonts=subprocess.run(['pdffonts',str(pdf)],capture_output=True,text=True,check=True)
assert not fonts.stderr.strip(),fonts.stderr
font_report=fonts.stdout
assert 'Type 3' not in font_report
for line in font_report.splitlines()[2:]:
    if line.strip():assert re.search(r'\byes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$',line),line
report=dict(status='passed',edition='Full Chinese translation of English working draft87',
    english_source_sha256=hashlib.sha256((EN/'main.tex').read_bytes()).hexdigest(),
    english_pdf_sha256=hashlib.sha256((EN/'TideKV.pdf').read_bytes()).hexdigest(),
    chinese_pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),pdf_bytes=pdf.stat().st_size,
    pages=len(doc),sections=9,figures=5,tables=3,reference_keys=13,
    checks=['Matching labels and citation occurrences','Identical equations and headline macro counts',
            'Matching literal percentage expressions','Identical computed table numbers',
            'No untranslated baseline labels in saved SVG figures',
            'No missing glyphs, unresolved citations or overfull boxes above0.5pt','Embedded fonts'],
    page_characters=[len(p.get_text()) for p in doc],font_report=font_report)
(ROOT/'TRANSLATION_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='font_report'},ensure_ascii=False))
