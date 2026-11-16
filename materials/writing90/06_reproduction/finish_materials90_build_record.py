"""Finish and verify the writer's kit without GPU, plots, or manuscript output."""
import ast, csv, hashlib, io, json, re, shutil, subprocess, zipfile
from pathlib import Path
M=Path('/home/jiu/vedio_kv_exp/research_memory')
O=Path('/tmp/TideKV_Writing_Materials_90')
R=O/'06_reproduction'; R.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

# Reuse the audited arithmetic, remove all manuscript/figure writes, and
# compare the recomputed result to the byte-preserved original derived table.
s=(M/'paper/submission/scripts/derive_data.py').read_text()
s=s.replace('Recompute all plotted metrics from the portable CSVs (Python standard library).','Verify and recompute source metrics without changing any package files.')
s=s.replace("D=ROOT/'data'","D=ROOT/'02_results/core_tables'")
start=s.index("    (D/'derived.json').write_text")
end=s.index("\n\nif __name__=='__main__':")
s=s[:start]+'''    assert output==json.loads((D/'derived.json').read_text()), 'Frozen derived table mismatch'
    assert len(runs)==72 and len(wp)==16 and len(br)==8
    waypoint_contrasts=[]
    for r in [r for r in wp if r['arm']=='progressive_P4']:
        b=next(b for b in wp if b['arm']=='native_P4' and (b['trajectory'],b['repeat'])==(r['trajectory'],r['repeat']))
        waypoint_contrasts.append(dict(trajectory=r['trajectory'],repeat=r['repeat'],
            fps_percent=100*(r['fps']/b['fps']-1),p95_gap_reduction_percent=100*(1-r['p95_gap_ms']/b['p95_gap_ms'])))
    memory=[]
    for r in [r for r in wm if r['arm']=='progressive_P4']:
        for arm in ['private_progressive_P4','atomic_P4']:
            b=next(b for b in wm if b['trajectory']==r['trajectory'] and b['arm']==arm)
            memory.append(dict(trajectory=r['trajectory'],baseline=arm,
                owned_reduction_percent=100*(1-r['owned_bytes']/b['owned_bytes'])))
    browser=[]
    for r in [r for r in br if r['arm']=='live_eager']:
        b=next(b for b in br if b['visit']==r['visit'] and b['arm']=='ordinary')
        browser.append(dict(visit=r['visit'],host_fps_percent=100*(r['host_fps']/b['host_fps']-1),
            callback_p95_candidate_ms=r['callback_p95_ms'],callback_p95_ordinary_ms=b['callback_p95_ms'],
            note='Descriptive visits, not frame-paired trials.'))
    print(json.dumps(dict(status='verified',service_runs=len(runs),service_aggregates=aggregates,
        service_contrasts=contrasts,protection_tax=tax,
        journal_reduction_percent=100*(1-m81['live_eager']['log_MiB']/m81['borrowed_eager']['log_MiB']),
        waypoint_timing=waypoint_contrasts,waypoint_owned_memory=memory,browser=browser),indent=2))
'''+s[end:]
ast.parse(s);(R/'recompute_core_tables.py').write_text(s)
(R/'verify_package.py').write_text('''"""Verify this extracted kit using Python3 standard library; no network or GPU."""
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
''')
shutil.copyfile(M/'sources/prepare_tidekv_materials_90.py',R/'prepare_tidekv_materials_90.py')
shutil.copyfile(__file__,R/'finish_materials90_build_record.py')
(R/'README.txt').write_text('''核验与重算
在解压根目录运行python3 06_reproduction/verify_package.py，再运行python3 06_reproduction/recompute_core_tables.py。
均仅用标准库，不访问网络，不运行GPU，不改数据，不生成图或LaTeX。
第二条逐字节检查原数据provenance，重算72条服务计时、16个Waypoint窗口和8次浏览器运行，并与冻结derived.json完整比较。
完整构建记录：prepare_tidekv_materials_90.py需要私人仓库的固定提交、07_provenance/remote_metadata中的小文件、原始v1计划及inventory；传--repository/--snapshot/--output/--extras/--original-plan/--inventory。finish_materials90_build_record.py保留此次组装的本机路径，仅用于审计，不是便携验证入口。
08_archive中的实验启动脚本只作实现证据。复现实验应先读对应冻结协议、环境/模型/输入索引，另建输出目录，不能直接批量运行这些历史脚本。
Git冻结点见07_provenance/source_snapshot.json；包内归档是该提交的小型证据，不包含.git。大文件位置和哈希见remote_metadata及remote_artifact_locator。
''')

# Validate exported cells against their exact JSON pointers, not just CSV counts.
def flatten(x,prefix=''):
    out={}
    for k,v in x.items():
        key=prefix+str(k)
        if isinstance(v,dict) and v:out.update(flatten(v,key+'.'))
        else:out[key]=v
    return out
exports=list(csv.DictReader((O/'02_results/study_table_index.csv').open(encoding='utf-8-sig')))
checked=0;loaded={}
for ex in exports:
    rows=list(csv.DictReader((O/'02_results/study_rows'/ (ex['table']+'.csv')).open(encoding='utf-8-sig')))
    assert len(rows)==int(ex['rows'])
    for row in rows:
        path=O/row['provenance.source_file']
        if path not in loaded:loaded[path]=(sha(path),json.loads(path.read_text()))
        h,x=loaded[path];assert h==row['provenance.source_sha256']
        for part in row['provenance.source_pointer'].strip('/').split('/'):
            x=x[int(part)] if isinstance(x,list) else x[part]
        for k,v in flatten(x).items():
            target=json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else '' if v is None else str(v)
            assert row[k]==target,(ex['table'],k)
        checked+=1
quality=json.loads((O/'03_quality/quality_rows.json').read_text())
for q in quality:
    if q['Q'] is not None:
        scores=q['scores'];assert scores and set(scores)=={'visual','temporal','response'}
        assert abs(sum((float(v)-1)/4 for v in scores.values())/3-q['Q'])<1e-12
    assert (O/q['source']).is_file()
snapshot=json.loads((O/'07_provenance/source_snapshot.json').read_text())
for f in snapshot['files']:
    if f['included']:assert sha(O/f['package_path'])==f['sha256']
recomputed=subprocess.run(['python3',str(R/'recompute_core_tables.py')],check=True,capture_output=True,text=True)
js(O/'07_provenance/recomputed_core_metrics90.json',json.loads(recomputed.stdout))
validation=dict(status='passed',archived_files_checked=sum(f['included'] for f in snapshot['files']),
    exact_exported_rows_checked=checked,study_csvs=len(exports),quality_rows=len(quality),
    quality_Q_values_recomputed=sum(q['Q'] is not None for q in quality),frozen_derived_table_matches=True,
    whole_repository_static_review='repository_review90_inventory.json',
    previous_source_semantics_and_remote_raw_audit='TideKV_Review_89_validation.json',
    new_GPU_experiments=0,new_human_labels=0,new_media_or_model_download_bytes=0)
js(O/'07_provenance/materials_validation90.json',validation)
(O/'07_provenance/review90_findings.txt').write_text('''整体复核及材料整理90
先冻结418ba67提交并逐文件检查1375个受跟踪文件：474份Python语法、696份JSON重复键、1371项来源清单、claim86证据哈希、中英文论文清单均通过。
结合89已完成的16份关键源码语义/336远端原记录审查，本轮重新检查77发布/重试、76读集合、20渐进池、65旧质量桥和87数值导出边界。
发现CURRENT_RESULTS的speculative_increment一行仍称后继消费者未实现；59/63取得资格，61/64已完成筛查但无增量。材料当前表已纠正，冻结归档保留旧句；无数值变化。81遗留重试数量及回调事件边界勘误继续附带。
将19组摘要导出成逐行可追溯CSV，补入Qwen长KV压力负结果；从5080仅取得已有648+516原记录索引、环境/模型信息及旧人评CSV/映射，未搬运原始张量、视频或权重。
17项相关工作比较沿89原文版本，整理21条BibTeX并补作者/标题官方来源；Windowed-MTP、DiCache的更新版本另行标注，未假称已完整复核新版。
范围：完整性审查不是对所有历史程序的形式证明；小型证据在包内，大体积原始媒体/张量在原主机，路径索引不代表每一历史文件今天都重新核验可用。
复核不改变科学结论，不新增实验、图、论文正文或标签；明示成功、失败、基线范围和未建立的主张。
''')
patterns=[rb'gh[pousr]_[A-Za-z0-9]{20,}',rb'github_pat_[A-Za-z0-9_]{20,}',rb'-----BEGIN [A-Z ]*PRIVATE KEY-----',rb'https?://[^\s/]+:[^\s/]+@',rb'(?i)["\x27](?:password|api_key|access_token)["\x27]\s*:\s*["\x27][^"\x27]{6,}["\x27]']
files={}
for p in sorted(O.rglob('*')):
    if not p.is_file() or p.name=='MANIFEST.json':continue
    b=p.read_bytes(); n=str(p.relative_to(O))
    assert not any(re.search(t,b) for t in patterns),('secret-like content',n)
    assert ('0756'+'4231').encode() not in b,('credential marker',n)
    assert p.suffix not in {'.pdf','.png','.svg','.mp4','.pt','.safetensors','.zip','.tex'}
    files[n]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
js(O/'MANIFEST.json',dict(schema='tidekv_writing_materials_manifest90/v1',snapshot_commit=snapshot['commit'],files=files,
    exclusion='MANIFEST.json does not hash itself; whole ZIP hash is provided by the external delivery receipt.'))
check=subprocess.run(['python3',str(R/'verify_package.py')],check=True,capture_output=True,text=True)
target=M.parent/'deliverables/TideKV_Writing_Materials_90.zip';target.parent.mkdir(exist_ok=True)
assert not target.exists()
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for p in sorted(O.rglob('*')):
        if not p.is_file():continue
        zi=zipfile.ZipInfo(str(Path(O.name)/p.relative_to(O)),date_time=(1980,1,1,0,0,0))
        zi.compress_type=zipfile.ZIP_DEFLATED;zi.external_attr=0o100644<<16
        z.writestr(zi,p.read_bytes(),compresslevel=9)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(files)+1
    for n,r in files.items():assert hashlib.sha256(z.read(O.name+'/'+n)).hexdigest()==r['sha256']
receipt=dict(schema='tidekv_writing_materials90_build/v1',path=str(target),bytes=target.stat().st_size,sha256=sha(target),
    source_commit=snapshot['commit'],package_files=len(files)+1,uncompressed_bytes=sum(r['bytes'] for r in files.values()),validation=validation)
js(Path('/tmp/tidekv_materials90_build.json'),receipt)
print(json.dumps(receipt))
