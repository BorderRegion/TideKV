"""Check the produced PDF, fonts, references and packaged data without a GPU."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    pdf=ROOT/'TideKV.pdf'
    assert pdf.is_file() and pdf.stat().st_size>10000
    log=(ROOT/'TideKV.log').read_text(errors='replace')
    assert not re.search(r'(?:Citation|Reference) .+ undefined',log)
    assert 'There were undefined references' not in log
    assert 'Missing character:' not in log
    overfull=[float(x) for x in re.findall(r'Overfull \\[hv]box \(([\d.]+)pt too',log)]
    assert not any(x>.5 for x in overfull),overfull
    source=(ROOT/'main.tex').read_text()
    bib=(ROOT/'references.bib').read_text()
    cited=set(k.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}',source) for k in group.split(','))
    defined=set(re.findall(r'@\w+\{([^,]+),',bib))
    assert cited<=defined,cited-defined
    provenance=json.loads((ROOT/'data/provenance.json').read_text())
    for name,expected in provenance['files'].items():
        assert hashlib.sha256((ROOT/'data'/name).read_bytes()).hexdigest()==expected,name
    import fitz
    doc=fitz.open(pdf)
    assert all(abs(p.rect.width-612)<.1 and abs(p.rect.height-792)<.1 for p in doc)
    texts=[page.get_text() for page in doc]
    full='\n'.join(texts)
    assert '??' not in full
    assert not any(s.lower() in full.lower() for s in ['BorderRegion','chaoxi.online','/home/ws','/home/jiu','/home/ubuntu'])
    references=[i+1 for i,t in enumerate(texts) if re.search(r'^References\s*$',t,re.M)]
    assert len(references)==1,references
    assert references[0]<=12,'Non-reference material exceeds OSDI body limit'
    assert 'Anonymous working draft' in texts[0]
    for item in json.loads((ROOT/'template/provenance.json').read_text()):
        assert hashlib.sha256((ROOT/item['file']).read_bytes()).hexdigest()==item['sha256']
    font_report=''
    if shutil.which('pdffonts'):
        font_report=subprocess.check_output(['pdffonts',str(pdf)],text=True)
        assert 'Type 3' not in font_report
        for line in font_report.splitlines()[2:]:
            if line.strip():
                assert re.search(r'\byes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$',line),line
    report=dict(status='passed',pages=len(doc),reference_start_page=references[0],
        page_word_counts=[len(t.split()) for t in texts],cited_works=len(cited),
        pdf_bytes=pdf.stat().st_size,pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        overfull_boxes_above_half_point=0,undefined_references=0,missing_glyph_warnings=0,
        font_report=font_report,template='official USENIX usenix2019_v3, unchanged',
        format_checks='US Letter, numbered anonymous draft, body <=12 pages, embedded fonts, resolved references',
        venue='OSDI 2027 Research Track',
        submission_status='Working draft. Substantive author revision required under OSDI AI-text policy; not submitted.',
        data_hashes_checked=len(provenance['files']))
    (ROOT/'BUILD_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='font_report'}))


if __name__=='__main__':main()
