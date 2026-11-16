"""Verify this extracted kit using Python3 standard library; no network or GPU."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'MANIFEST.json').read_text())
expected=set(manifest['files'])
for name,item in manifest['files'].items():
    p=(root/name).resolve()
    assert root in p.parents, name
    assert p.is_file(), name
    b=p.read_bytes()
    assert len(b)==item['bytes'] and hashlib.sha256(b).hexdigest()==item['sha256'], name
actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name!='MANIFEST.json'}
assert actual==expected, ('Missing or extra files', sorted(expected-actual),sorted(actual-expected))
print(json.dumps({'status':'verified','files':len(expected),'bytes':sum(x['bytes'] for x in manifest['files'].values())}))
