"""Assemble an author's evidence kit from a frozen Git snapshot; no GPU or plotting.

External extras are small existing metadata files, collected separately with
hash receipts. No network access or experiment launch occurs in this script.
"""
import argparse, ast, csv, hashlib, io, json, math, re, shutil, statistics, subprocess
from pathlib import Path

def digest(b): return hashlib.sha256(b).hexdigest()
def write_json(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
def write_text(p, s):
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(s.strip() + '\n')
def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
def flatten(x, prefix=''):
    out={}
    for k,v in x.items():
        key=prefix+str(k)
        if isinstance(v,dict) and v:out.update(flatten(v,key+'.'))
        else:out[key]=v
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repository',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--snapshot',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--extras',type=Path,required=True)
    ap.add_argument('--original-plan',type=Path,required=True)
    ap.add_argument('--inventory',type=Path,required=True)
    args=ap.parse_args(); M=args.repository.resolve(); O=args.output.resolve()
    O.mkdir(parents=True,exist_ok=False)
    head=subprocess.check_output(['git','rev-parse',args.snapshot],cwd=M,text=True).strip()
    names=subprocess.check_output(['git','ls-tree','-r','--name-only','-z',head],cwd=M).decode().strip('\0').split('\0')
    cache={}
    def blob(n):
        if n not in cache:cache[n]=subprocess.check_output(['git','show',head+':'+n],cwd=M)
        return cache[n]
    def obj(n):return json.loads(blob(n))
    def evidence(n):return obj('evidence/'+n)
    def copy_repo(n,dest):
        p=O/dest;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob(n))
    registry=[]
    for n in names:
        b=blob(n); suffix=Path(n).suffix
        include=not n.startswith('paper/') or (n.startswith('paper/submission/data/') and suffix in {'.csv','.json','.txt'}) or n in {'paper/TideKV_Paper_Tables_86.json','paper/submission/references.bib','paper/submission/scripts/derive_data.py','paper/submission/scripts/export_data.py'}
        if suffix in {'.pdf','.png','.svg','.tex','.sty','.sh'}:include=False
        row=dict(repository_path=n,bytes=len(b),sha256=digest(b),included=include,
                 package_path='08_archive/repository/'+n if include else '',
                 omission_reason='' if include else 'Existing manuscript, rendered figure, template or build artifact; unchanged and retrievable from the pinned private Git commit.')
        if suffix=='.json':
            x=json.loads(b)
            if isinstance(x,dict):row.update(schema=x.get('schema',''),historical_status=x.get('status',''))
        registry.append(row)
        if include:copy_repo(n,'08_archive/repository/'+n)
    write_csv(O/'07_provenance/repository_file_catalog.csv',registry)
    write_json(O/'07_provenance/source_snapshot.json',dict(repository='BorderRegion/TideKV',commit=head,files=registry,
        scope='Frozen small repository evidence/source snapshot; no .git credentials, models, videos or raw tensors. Historical status strings are not current execution instructions.'))
    log=subprocess.check_output(['git','log',head,'--format=%H%x09%cI%x09%s'],cwd=M,text=True)
    write_csv(O/'07_provenance/git_history.csv',[dict(zip(['commit','date','subject'],s.split('\t',2))) for s in log.splitlines()])
    # Fresh whole-tree review was completed before assembling the kit.
    write_json(O/'07_provenance/repository_review90_inventory.json',json.loads(args.inventory.read_text()))
    for n in ['TideKV_Repository_Review_89.txt','TideKV_Repository_Review_89.json','TideKV_Review_89_validation.json']:
        copy_repo('evidence/'+n,'07_provenance/'+n)
    extras=[]
    for p in sorted(args.extras.iterdir()):
        if not p.is_file():continue
        dest=O/'07_provenance/remote_metadata'/p.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
        extras.append(dict(file=str(dest.relative_to(O)),sha256=digest(p.read_bytes()),bytes=p.stat().st_size))
    # Verify extra files against both recorded collection hashes and original manifests.
    for rn in ['collection_receipt.json','collection_receipt_part2.json']:
        for r in json.loads((args.extras/rn).read_text())['files']:
            assert digest((args.extras/r['name']).read_bytes())==r['sha256']
    em=json.loads((args.extras/'evidence68_manifest.json').read_text())
    sm=json.loads((args.extras/'supplement83_manifest.json').read_text())
    for local,remote,manifest in [
        ('evidence68_raw_record_index.json','RAW_RECORD_INDEX.json',em),
        ('evidence68_environment_index.json','ENVIRONMENT_INDEX.json',em),
        ('evidence68_source_index.json','SOURCE_INDEX.json',em),
        ('evidence68_historical_response_index.json','HISTORICAL_RESPONSE_INDEX.json',em),
        ('evidence68_semantics.txt','SEMANTICS_CURRENT.txt',em),
        ('evidence68_reproduce.txt','REPRODUCE.txt',em),
        ('supplement83_raw_record_index.json','evidence/raw_record_index.json',sm),
        ('supplement83_input_identity.json','evidence/input_identity.json',sm),
        ('supplement83_model_configs81.json','evidence/model_configs81.json',sm)]:
        expected=manifest[remote];expected=expected['sha256'] if isinstance(expected,dict) else expected
        assert digest((args.extras/local).read_bytes())==expected,local
    assert digest((args.extras/'evidence68_manifest.json').read_bytes())==evidence('TideKV_Evidence_68_receipt.json')['manifest_sha256']
    write_json(O/'07_provenance/collected_metadata_index.json',extras)
    plan=args.original_plan.read_bytes()
    (O/'01_ideas').mkdir(exist_ok=True)
    (O/'01_ideas/original_plan_v1_SUPERSEDED.txt').write_bytes(plan)
    copy_repo('REQUIREMENTS.md','01_ideas/current_user_requirements.txt')
    copy_repo('BEST_EVIDENCE_LEDGER.txt','01_ideas/complete_evidence_ledger.txt')
    copy_repo('evidence/TideKV_Method_80.txt','01_ideas/existing_method_contracts80.txt')
    copy_repo('evidence/TideKV_Method_80.json','01_ideas/existing_method_contracts80.json')
    copy_repo('evidence/TideKV_First_Principles_01.txt','01_ideas/first_principles_history.txt')

    write_text(O/'01_ideas/idea_and_evolution_notes.txt','''
TideKV研究想法与演化：作者材料卡，非论文正文

原始目标：在本地单卡连续生成中，利用生成/验证过程中可获得的信息管理KV寿命，以有界ROB支持依赖就绪执行、有序提交、合法取消与恢复；关注实时期限、响应、流畅性和可调复合Q。
用户后续明确：不预测未来用户动作。可接受一定质量取舍，但接受性必须独立报告；视频/世界模型为主，允许本地长上下文语言模型作补充。

已实现的机制：
R1 必需版本保留。延迟维护的父任务还会读历史，而后续生成可能覆盖同一物理槽；只保留仍在合法读取集合中的旧版本。Waypoint的mask/分组消费提供具体读集合。
R2 借用已有副本。Matrix环搬移已留下可用尾部副本，在限定寿命和恢复顺序下借用它，避免再复制一份。先恢复借用尾部、后覆盖其来源；错误顺序已有反例。
R3 重试语义下省略死备份。若在下一次合法读取前，同位置重试一定重写某旧行，则该行不需私有恢复副本。76双候选仍有父重试活跃行；77单未发布候选可去掉全部私有KV备份，codec/RNG等状态仍保留。
R4 发布与退休分开。按位置/代际/父子关系发布且至多一次；禁止撤回已发布帧。保护载荷可在接受后释放，槽位仍等后台读写事件完成才复用。
执行部分：按照真实层组依赖交错clean与denoise，不消除真实数据依赖。两退休槽不等于两条未提交投机分支。

思想演化：
早期动作预测并非用户最终方向。共享历史和轻量状态隔离先解决保护成本；Waypoint逐组维护用于分散尾部工作，渐进回收降低私有占用。后续实际消费者query和父KV变化取得了资格，但137/61/64三个选择信号未胜强简单规则，已停止。最后77围绕精确版本寿命与限定恢复契约得到低成本实现，81/82补上最终版本的轨迹与实际交付验证。

第一性解释：净时间变化取决于关键路径上消掉的工作、有效重叠以及新增保护/同步/重试成本。复制字节下降不必等比例变成FPS；计算、正常KV维护和编码解码仍占主导。完整原理与已测条件界见existing_method_contracts80及档案51/58/83。

当前得到的结论：具体版本规则降低恢复状态与复制；调度交错提供主要吞吐/尾间隔收益；两者按基线分别报告。全自动KV预测、成功的在线Q选择器、任意深ROB和所有场景硬实时保证不属于已完成结果。
已有机制反例、最小备份、质量接受批次和取消实验均保留。阶段75容量去重慢约1%，未并入77。原始v1计划是历史设想，模型/步骤/授权及动作预测以后续要求和实际冻结协议为准。
''')
    rules=[
        dict(rule='R1',name='Retain required historical views',implementation=['sources/waypoint_versioned_pool_03.py','sources/waypoint_masked_pool_04.py','sources/waypoint_progressive_pool_20.py'],evidence=['TideKV_Dependency_02_summary.json','Waypoint_Last_Reader_55_summary.json','Waypoint_Continuation_21_summary.json'],boundary='Fixed model read views and schedule; ordinary minimal backup can attain the same set.'),
        dict(rule='R2',name='Borrow an already valid ring copy',implementation=['sources/matrix_borrowed_tail_journal_58.py'],evidence=['Matrix_Borrowed_Tail_58_CPU_audit.json','Matrix_Borrowed_Tail_58_summary.json','Matrix_Transfer_67_analysis.json'],boundary='Borrowed-copy lifetime and restore ordering must hold; not arbitrary old checkpoints.'),
        dict(rule='R3',name='Omit versions overwritten before retry reads',implementation=['sources/matrix_replay_live_journal_76.py','sources/matrix_live_immediate_77.py'],evidence=['TideKV_Replay_76_CPU.json','TideKV_Immediate_Live_77_summary.json','TideKV_Transfer_81_summary.json'],boundary='Same-position prepublication retry; one unpublished candidate in77, two in76 require different live sets.'),
        dict(rule='R4',name='Release protection at commit, reclaim slots after events',implementation=['sources/rob_pool_publish_v3.py','sources/matrix_immediate_commit_70.py','sources/matrix_live_immediate_77.py'],evidence=['Matrix_Immediate_70_summary.json','TideKV_Transfer_81_summary.json','TideKV_Browser_82_summary.json'],boundary='Accept-all normal path; no postpublication rollback, automatic quality gate, or general multi-parent out-of-order execution.'),
        dict(rule='S1',name='Dependency-respecting layer-group wavefront',implementation=['sources/matrix_causal_wavefront_01.py'],evidence=['TideKV_Matrix_History_57_metrics.json','Matrix_Transfer_67_analysis.json','TideKV_Transfer_81_summary.json'],boundary='Known scheduling principle; preserve actual A-to-B dependencies and compare pure wavefront separately.')]
    for r in rules:
        for p in r['implementation']:assert p in names
        for p in r['evidence']:assert 'evidence/'+p in names
    write_json(O/'01_ideas/mechanism_to_code_and_evidence.json',rules)

    # Current result catalog with an explicit editorial erratum, not changed measurements.
    current=obj('CURRENT_RESULTS.json'); corrected=json.loads(json.dumps(current))
    old=next(r for r in corrected['rows'] if r['id']=='speculative_increment')['scope']
    new='实际残差137未胜最佳固定规则；后继query59和producer63已完成信息取得/成本资格，61/64已完成选择筛查且无增量；Waypoint29/31简单规则匹配有限选择空间。'
    next(r for r in corrected['rows'] if r['id']=='speculative_increment')['scope']=new
    corrected['materials90_erratum']='Only the stale unimplemented-consumer phrase is corrected; all experimental numbers and historical source files are unchanged.'
    write_json(O/'02_results/current_results_curated.json',corrected)
    write_csv(O/'02_results/all_result_comparisons.csv',corrected['rows'])
    for r in corrected['rows']:
        for n in r['sources']:assert 'evidence/'+n in names,n
    copy_repo('paper/TideKV_Paper_Tables_86.json','02_results/existing_table_values86.json')
    for n in ['service_runs.csv','waypoint_timing.csv','waypoint_memory.csv','browser_runs.csv','quality21.csv','correctness.json','mechanism_auxiliary.json','provenance.json','derived.json','README.txt']:
        copy_repo('paper/submission/data/'+n,'02_results/core_tables/'+n)

    # Export exact existing numerical rows without combining different experiments.
    specs=[
        ('qwen_active_kv_profile','Active_KV_Scheduling_Headroom_01_analysis.json','rows','nine profiled query ranges, one input context; restricted diagnostic, not arbitrary ROB upper bound'),
        ('matrix58_runs','Matrix_Borrowed_Tail_58_analysis.json','scenes.*.runs','offline service, fixed inputs'),
        ('matrix67_runs','Matrix_Transfer_67_analysis.json','all_runs','offline service, six trajectories'),
        ('matrix75_runs','TideKV_Elision_75_summary.json','rows','capacity tradeoff, not final77'),
        ('matrix76_runs','TideKV_Elision_76_summary.json','rows','two uncommitted candidates'),
        ('matrix77_runs','TideKV_Immediate_Live_77_summary.json','rows','single unpublished candidate, qualification and timing'),
        ('matrix78_runs','TideKV_Default_Comparison_78_summary.json','rows','matched default comparison'),
        ('matrix81_runs','TideKV_Transfer_81_summary.json','rows','final77 four-trajectory service confirmation'),
        ('matrix82_runs','TideKV_Browser_82_summary.json','runs','real engine/WebRTC/software callback, descriptive visits'),
        ('matrix82_resource_and_delivery','TideKV_Supplement_83_summary.json','browser','endpoint/resource metadata, same B82 records'),
        ('waypoint21_memory','Waypoint_Continuation_21_summary.json','memory','owned/scratch/allocator distinguished'),
        ('waypoint22_windows','Waypoint_Cost_22_summary.json','metrics','host production gaps and complete service windows'),
        ('waypoint22_comparisons','Waypoint_Cost_22_summary.json','comparisons','paired timing contrasts'),
        ('waypoint33_windows','Waypoint_Cost_P8_33_summary.json','windows','P8 timing, separate quality32 cohort'),
        ('waypoint33_pairs','Waypoint_Cost_P8_33_summary.json','paired','P8 paired timing contrasts'),
        ('lingbot_shared_groups','Lingbot_Shared_Prefix_01_summary.json','groups','legacy implementation and strong-control results'),
        ('lingbot_shared_freshness','Lingbot_Shared_Prefix_01_summary.json','freshness_pairs','timestamp playback, phases not independent'),
        ('lingbot_irregular_cancel_runs','Lingbot_Cancel_Irregular_Analysis_01.json','runs','real irregular arrivals, single-candidate cancellation'),
        ('lingbot_irregular_cancel_groups','Lingbot_Cancel_Irregular_Analysis_01.json','groups','response/continuity tradeoff')]
    exports=[]
    def select(x, parts, pointer=''):
        if not parts:
            assert isinstance(x,list)
            return [(pointer+'/'+str(i),r) for i,r in enumerate(x)]
        p,*rest=parts
        if p=='*':return [z for i,v in enumerate(x) for z in select(v,rest,pointer+'/'+str(i))]
        return select(x[p],rest,pointer+'/'+p)
    for key,src,selector,endpoint in specs:
        rows=select(evidence(src),selector.split('.'))
        exported=[]
        for pointer,row in rows:
            assert isinstance(row,dict),(src,pointer)
            exported.append(dict(**{'provenance.source_file':'08_archive/repository/evidence/'+src,
              'provenance.source_pointer':pointer,'provenance.source_sha256':digest(blob('evidence/'+src))},**flatten(row)))
        write_csv(O/'02_results/study_rows'/f'{key}.csv',exported)
        exports.append(dict(table=key,rows=len(rows),source=src,json_selector=selector,endpoint=endpoint,source_sha256=digest(blob('evidence/'+src))))
    write_csv(O/'02_results/study_table_index.csv',exports)
    copy_repo('evidence/TideKV_Overall_Comparison_78.txt','02_results/default_and_strong_baselines78.txt')
    copy_repo('evidence/TideKV_Final_Reflection_83.txt','02_results/final_result_interpretation83.txt')
    write_text(O/'02_results/measurement_and_statistics.txt','''
数值口径与使用说明

core_tables：已核验的72条M78/M81计时记录、16个W22窗口、8个B82访问及W21内存/评分；原表逐字节复制，不新增样本。
study_rows：更广历史范围的原始摘要行，CSV中的provenance字段定位到档案JSON的确切行；嵌套字典展开为点分列，列表保留为JSON字符串。
all_result_comparisons：当前33项结果的导航与解释，包含正、负和无增量结果。不要把所有行当作33个独立实验或相加收益。

FPS=输出帧数/完整计时窗；M78/M81每个计时运行228帧、57个四帧块，起止整数纳秒含末尾排空，预热/捕获另列。资格运行timing_eligible=false不进入计时统计。
同输出帧数的配对FPS比=基线耗时/候选耗时。总比较使用配对比值几何平均。下降百分比=100*(baseline-candidate)/baseline；对FPS通常上升好，对延迟/字节通常下降好。现有表的字段名明确采用哪一种方向。
不同批次分别报告：78有默认对照，81是既有e11/e12四轨迹；不能把78默认比值与81强普通比值合成一个同批结果。
重复单位：每轨迹技术重复不等于独立轨迹，四条轨迹也不是四个独立模型。67曾按六episode做冻结区间，范围见其原分析；不能给81自行套该区间。82每臂两visit且实际轨迹未逐帧配对，只作描述，不据此写总体显著性。

内存单位：MiB=2^20B，GiB=2^30B。owned/log/journal是显式私有状态；scratch是临时工作区；allocated/reserved是框架分配器；显卡使用量为另一端点。不同对象的各自峰值不应直接相加。
逻辑复制载荷是按张量保存操作统计的字节，不能冒充DRAM/PCIe实测流量。77零私有KV备份不等于没有模型KV、codec日志或正常环搬移。
保护成本以同一完整运行均值减去纯波前均值：0.435782→0.062289ms/四帧块，下降85.706%，不是某个DMA核的独立时间，也不是FPS提高85%。

实时端点：主机就绪、WebRTC接收、软件回调、实际可见动作不同。B82软件回调率不是视频接收FPS；模型时间/墙钟约0.807不是原生60达标。主机延迟与离线时间戳回放不可替代屏幕动作响应。
事件边界：clean是否完成是在RGB ready入口、commit/on_rgb之前查询；不能写成外部发布完成瞬间。
精确性：完整已记录输出/终态比较有明确范围；77允许恢复瞬间死槽不同，要求重试后、下次合法读取前语义正确。跨进程编译差异使21的评分不能复制到22计时帧。

运行环境与模型参数以07_provenance/remote_metadata的environment/source/model-config索引及冻结协议为准。原始v1设想的一步、分辨率、时间基准不替代实际两步实验配置。单次窗口、随机顺序、暖机、计时和截止期均可沿source_pointer及源代码核查。
''')
    baselines=[
        dict(model='Matrix',arm='native',meaning='同rtx5080-sage两步默认路径',role='默认端到端参照',has_recovery=False,shared_optimization='官方原有优化',source='sources/Matrix_Default_Comparison_78_protocol.json'),
        dict(model='Matrix',arm='ordinary',meaning='强普通整栈准备并行',role='共享通用优化后的净收益参照',has_recovery=False,shared_optimization='共同底座及输入准备优化',source='sources/Matrix_Transfer_81_protocol.json'),
        dict(model='Matrix',arm='wavefront',meaning='依赖就绪的精确波前',role='隔离调度收益与保护代价',has_recovery=False,shared_optimization='相同调度、无恢复日志',source='sources/matrix_causal_wavefront_01.py'),
        dict(model='Matrix',arm='borrowed_eager',meaning='同早释放旧保护',role='77保留集合消除的同功能对照',has_recovery=True,shared_optimization='相同波前、原回调、提交后及时释放',source='sources/matrix_live_immediate_77.py'),
        dict(model='Matrix',arm='live_eager',meaning='当前TideKV77',role='单未发布候选下省略死KV备份',has_recovery=True,shared_optimization='与borrowed_eager同调度和释放时机',source='sources/matrix_live_immediate_77.py'),
        dict(model='Waypoint',arm='native_P4',meaning='强普通完整P4维护',role='固定工作量的普通时序参照',has_recovery=None,shared_optimization='共同模型/精度/输入/维护预算',source='evidence/Waypoint_Cost_22_summary.json'),
        dict(model='Waypoint',arm='atomic_P4',meaning='原子修正提交ROB',role='交错已有，隔离渐进回收的增量',has_recovery=None,shared_optimization='可见性与progressive不同',source='evidence/Waypoint_Continuation_21_summary.json'),
        dict(model='Waypoint',arm='private_progressive_P4',meaning='提前私算、相同可见性参考',role='同输出/事件的存储与时序对照',has_recovery=None,shared_optimization='保持渐进可见性',source='evidence/TideKV_P4_Same_Visibility_86_audit.json'),
        dict(model='Waypoint',arm='progressive_P4',meaning='渐进执行及分组回收',role='已接受P4生命周期实现',has_recovery=None,shared_optimization='原维护量不变',source='sources/waypoint_progressive_pool_20.py')]
    for r in baselines:assert r['source'] in names,r['source']
    write_csv(O/'02_results/baseline_dictionary.csv',baselines)

    # Preserve cohort-specific scales and unspecified values; never pool ratings.
    quality=[]
    def qrow(cohort,source,**kw):quality.append(dict(cohort=cohort,source='08_archive/repository/evidence/'+source,**kw))
    n='Waypoint_Review_04_Verbal_01_receipt.json'
    for c in evidence(n)['case_observations']:
        for side,r in c['sides'].items():qrow('review04',n,case=c['pair_id'],side=side,arm=r['arm'],scores=r['scores'],accept=r['explicit_acceptability'],Q=None,notes=r.get('note',''),unit='side appearance; 6 appearances, 4 unique clips overall')
    n='Waypoint_Review_21_Verbal_01_summary.json';s=evidence(n)
    for r in evidence('Waypoint_Review_21_Verbal_01_identity.json')['media_checks']:
        a=s['per_arm'][r['arm']];qrow('review21',n,case=r['case'],side=r['side'],episode=r['episode'],arm=r['arm'],scores={k:a[k] for k in ['visual','temporal','response']},accept='yes',Q=1,video_sha256=r['video_sha256'],unit='clip',notes='Global verbal all-full-score acceptance; mapping independently checked.')
    n='Waypoint_Review_29_Verbal_01_summary.json'
    for r in evidence(n)['policycases']:
        for arm,v in r['acceptable'].items():qrow('review29',n,case=r['id'],side=None,arm={'F':'always_finish','S':'always_stop'}[arm],scores=None,accept='yes' if v else 'no',Q=None,unit='clip',notes='Policy codes F/S, not inferred blinded A/B mapping; no numeric scores supplied.')
    n='Waypoint_Review_31_Resolved_01_summary.json'
    for r in evidence(n)['rows']:qrow('review31',n,case=r['case'],side=r['side'],episode=r['episode'],arm=r['arm'],scores=r['submitted_scores'],accept=r['resolved_accept'],Q=r['submitted_Q'],video_sha256=r['video_sha256'],unit='clip',notes='Case01 B/C rejected; clarification resolves contradictory original prose.')
    n='Waypoint_Review_32_Verbal_01_summary.json'
    for r in evidence(n)['rows']:qrow('review32',n,case=r['case'],side=r['side'],episode=r['episode'],arm=r['arm'],scores=None,accept=r['acceptability'],Q=None,video_sha256=r['video_sha256'],unit='clip',notes=r['notes'])
    n='Waypoint_Review_50_Resolved_01_summary.json'
    for r in evidence(n)['rows']:qrow('review50',n,case=r['case'],side=r['side'],episode=r['episode'],arm=r['policy'],scores=r['scores'],accept=r['accept'],Q=r['Q_recomputed'],unit='clip',notes='All unacceptable despite aggregate Q0.75.')
    n='Waypoint_Review_54_Verbal_01_summary.json'
    for r in evidence(n)['rows']:qrow('review54',n,case=r['case'],side=r['side'],episode=r['episode'],arm=r['mode'],scores=None,accept=r['accept'],Q=None,unit='clip',notes=r['visual_comment']+'; '+r['other_aspects_comment'])
    n='TideKV_Application_Closure_65_summary.json'
    for scene in evidence(n)['scenes']:
        for r in scene['old_quality']:qrow('matrix_legacy_v2_bridge65',n,case=r['task_id'],side=None,episode=r['episode_id'],arm='full_reference',scores=r['components'],accept=r['acceptable'],Q=None,unit='original40FPS clip',notes='Legacy four-component rubric; only these four original clips have the audited bridge. Not mapped to three-component rubric.',start_seconds=r['start_seconds'],end_seconds=r['end_seconds'])
    assert len(quality)==44
    write_json(O/'03_quality/quality_rows.json',quality);write_csv(O/'03_quality/quality_rows.csv',quality)
    cohorts=[]
    for cohort in dict.fromkeys(r['cohort'] for r in quality):
        rows=[r for r in quality if r['cohort']==cohort]
        cohorts.append(dict(cohort=cohort,rows=len(rows),yes=sum(r['accept']=='yes' for r in rows),borderline=sum(r['accept']=='borderline' for r in rows),no=sum(r['accept']=='no' for r in rows),unspecified=sum(r['accept'] is None for r in rows),numeric_Q_supplied=sum(r['Q'] is not None for r in rows),source=rows[0]['source']))
    write_csv(O/'03_quality/cohort_index.csv',cohorts)
    write_text(O/'03_quality/rubric_and_provenance.txt','''
质量记录按批次独立保存。quality_rows是44个记录/侧出现的便捷转录，不是44个独立样本；review04的6侧只涉及4个不同片段。评审来自同一用户，不能声称多评审者研究。
三分项评分越高越好：视觉、时间一致性、响应。指定有效权重下Q=sum(w*(score-1)/4)/sum(w)。缺失或无法判断保留null/CSV空白，不补5分。accept=yes/borderline/no独立于Q；review31/50存在Q0.75但拒绝，不得用均分覆盖拒绝。
review21：六段均满分/接受，原话和视频映射均在archive。review29：八侧接受但无数值评分。review31：case01备注的B/D已由用户更正为B/C，保留原JSON和澄清记录。review32：四侧仅勉强接受。review50：四侧明确拒绝。review54：两步数配置均拒绝，其他方面的口头认可不转写数值5。
旧Matrix四分项A/T/S/V使用自己的composite_q_v2量表，不强行映射到三分项。完整原始CSV及映射在07_provenance/remote_metadata；65仅核验其中四段到精确输出的桥接，不能给其余片段继承该桥。
同一片段的用户口头回答和后续导出不是两个评审样本。各时间批次标准可能漂移，做批内比较。输出精确桥只适用于同帧，不外推到新轨迹、计时帧、全片或实时呈现。新模型画质与系统引入的差异分别说明。
原始用户文字、纠正、receipt、private mapping路径及视频哈希都在archive/evidence和远端索引。这里只传小型标签/映射，不复制视频。
''')

    related=evidence('TideKV_Related_Work_89.json')
    write_json(O/'04_related_work/related_work_review89.json',related)
    write_csv(O/'04_related_work/comparison.csv',related['papers'])
    bib=blob('paper/submission/references.bib').decode()
    bibmeta=[
      ('replayssm','ReplaySSM: Cache SSM Inputs, Not State','Ze-Wei Liou and Harris Nover and Amey Naik and Andrii Skliar and Igor Shovkun and Ido Shahaf and Tri Dao','2610.13778','2026'),
      ('kvtether','Capture the lifecycle: KV Cache management in ReAct Agents with KVTether','Kaihua Fu and Yukun Zhou and Chaokun Chang and Yinghao Yu and Luping Wang and Guodong Yang and Jiuchen Shi and Quan Chen and Wei Wang','2609.39819','2026'),
      ('deltalog','DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding','Junqing Lin and Jingwei Sun and Guangzhong Sun','2608.15533','2026'),
      ('windowedmtp','Windowed-MTP: Removing the Full-Context Draft-KV Tax at Million-Token Context','Alagappan Valliappan','2607.21535','2026'),
      ('kvguard','KVGuard: A KV Cache Safety Checker for LLM Serving Systems','Jonguk Cheong and Myungbin Hwang and Eulgyu Kim and Byoungyoung Lee','2611.06138','2026'),
      ('dicache','DiCache: Let Diffusion Model Determine Its Own Cache','Jiazi Bu and Pengyang Ling and Yujie Zhou and Yibin Wang and Yuhang Zang and Tong Wu and Dahua Lin and Jiaqi Wang','2508.17356','2025'),
      ('dspark','DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation','Xin Cheng and Xingkai Yu and Chenze Shao and Jiashi Li and Yunfan Xiong and Yi Qian and Jiaqi Zhu and Shirong Ma and Xiaokang Zhang and Jiasheng Ye and Qinyu Chen and Chengqi Deng and Jiping Yu and Damai Dai and Zhengyan Zhang and Yixuan Wei and Yixuan Tan and Wenkai Yang and Runxin Xu and Yu Wu and Zhean Xu and Xuanyu Wang and Muyang Chen and Rui Tian and Xiao Bi and Zhewen Hao and Shaoyuan Chen and Huanqi Cao and Wentao Zhang and Anyi Xu and Huishuai Zhang and Dongyan Zhao and Wenfeng Liang','2607.05147','2026')]
    bmeta=[]
    for key,title,authors,arxiv,year in bibmeta:
        url='https://arxiv.org/abs/'+arxiv+'v1'
        bib+='\n@misc{'+key+',\n  author = {'+authors+'},\n  title = {{'+title+'}},\n  year = {'+year+'},\n  eprint = {'+arxiv+'},\n  archivePrefix = {arXiv},\n  url = {'+url+'},\n  note = {Version v1 reviewed; metadata checked 2026-11-16}\n}\n'
        bmeta.append(dict(key=key,metadata_source=url,method_review_version='v1',checked_date='2026-11-16'))
    bib+='''
@inproceedings{idempotence,
  author = {de Kruijf, Marc and Karthikeyan Sankaralingam and Somesh Jha},
  title = {Static Analysis and Compiler Design for Idempotent Processing},
  booktitle = {Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation},
  year = {2012},
  url = {https://research.cs.wisc.edu/vertical/papers/2012/pldi12-idem.pdf}
}
'''
    write_text(O/'04_related_work/references.bib',bib)
    bmeta.append(dict(key='idempotence',metadata_source='https://research.cs.wisc.edu/vertical/papers/2012/pldi12-idem.pdf',checked_date='2026-11-16'))
    write_json(O/'04_related_work/bibliography_provenance.json',dict(existing13_source='08_archive/repository/paper/submission/references.bib',new8=bmeta,
      version_notes=['Windowed-MTP has a v2 dated2026-10-30; review89 compared v1. Metadata lookup detected v2 but does not claim a new full v2 review.','DiCache has v2 dated2025-10-02; the method comparison and explicit bibliography link here use v1.'],
      contents='21 bibliographic entries: 17 reviewed neighbors plus existing model/background references. Paper fulltexts not copied or downloaded into this package.'))
    keys=set(re.findall(r'@\w+\{([^,]+),',bib));assert len(keys)==21
    keymap={'realtimewam_lv':'realtimewam_one','realtimewam_liu':'realtimewam_fast'}
    for r in related['papers']:assert keymap.get(r['id'],r['id']) in keys,r['id']
    write_csv(O/'04_related_work/paper_to_citation_key.csv',[dict(id=r['id'],citation_key=keymap.get(r['id'],r['id']),title=r['title'],primary_url=r['primary_url']) for r in related['papers']])
    write_text(O/'04_related_work/reading_notes.txt','''
comparison.csv与related_work_review89.json提供17项原文、已读章节、共同机制、具体差异及判断。references.bib包含这些17项和4项已有模型/基础文献，共21条；不是论文全文合集。
判断以具体状态、允许读写/重试、保存表示、调度与成本来源为单位。无完整同系统不意味着各组件新；若干论文各有一部分也不等于存在一个已完整覆盖的系统。原理先例、组件重合、具体机制重复分别判断。
两篇RealtimeWAM对波前组件有直接先例；TransKV的事务构件不自动覆盖历史覆盖/借用/重试规则；ReplaySSM、KVTether与幂等重执行是必须认真承认的近邻。商业文章没有足够实现披露，不给它猜一个论文身份。
不同模型、硬件、精度、步数、负载的论文倍数不能放入同一实测性能榜。当前包没有运行这些系统作统一head-to-head，comparison中的差异是方法分析。
部分预印本存在更新版本，bibliography_provenance逐项保留已读版本，不能把v1的方法审阅说成最新版本全文审阅。原13条引文沿用已核验仓库，新增8条作者/标题来自官方arXiv或作者论文首页；提交前可按目标格式导出正式引用。
''')

    copy_repo('evidence/TideKV_Claim_Evidence_86.json','05_claims/claim_to_evidence86.json')
    review89=evidence('TideKV_Repository_Review_89.json')
    write_json(O/'05_claims/reviewer_questions89.json',review89['questions'])
    copy_repo('evidence/TideKV_Paper_Coverage_79.txt','05_claims/completed_question_audit79_HISTORICAL.txt')
    copy_repo('evidence/TideKV_Requirements_66_summary.json','05_claims/original_goal_acceptance_audit66_HISTORICAL.json')
    copy_repo('evidence/TideKV_Measurement_Audit_83.txt','05_claims/measurement_boundaries83.txt')
    write_text(O/'05_claims/status_and_open_boundaries.txt','''
当前状态解释（覆盖历史文件里的旧pending，不更改原始证据）
必要版本集合与反例：02/55完成；普通最小备份也能达到固定集合。借用与错序：58完成。76双候选读集合与77单候选重试：完成。
真实取消用途：29已完成并接受；Lingbot非周期输入取消已有96运行。不是全部用途证据空白。
最终77轨迹与实际路径：81/82已完成；79中这两项待桥接状态已经关闭。71旧保护负结果属于旧版本，不能覆盖82。
信息取得/选择：59和63已完成资格；61和64已完成筛查且未胜强简单规则，137同样无增量。当前没有成功的在线Q拒绝策略；不将支持恢复误写成策略收益。
质量：04/21/29/31/32/50/54及旧Matrix桥接65均有相应收到的反馈。各批接受带不同，不能合并成统一“全接受”。52因质量失败在启动前取消，不算完成性能运行。
当前部署：77，非75+76+77的合并版本。75容量去重是慢约1%的独立取舍。77单未发布候选、两个退休槽；不宣称通用深ROB、自动依赖发现或学习KV寿命预测。
实时：82约48.4FPS，原生60容量门槛未过；Q与首张正确可见响应的统一在线目标未完全闭环。原始目标可以指导后续，不强行写成当前已经实现。
后续实验只由新增主张驱动。例如在线Q决策有效交付、容量扩大可部署范围或跨硬件推广，需要各自证据。已有正反例、同功能控制、实际取消和桥接不重复列为待做。
本包是作者内部资料，包含私有仓库标识、路径和内部实验别名；它不是匿名投稿附件。
''')
    # Preserve corrected and historical wording side by side.
    errata=[dict(id='E90-consumer-status',source='CURRENT_RESULTS.json#rows[id=speculative_increment].scope',original=old,corrected=new,evidence=['Matrix_Consumer_Query_59_r1_summary.json','Matrix_Consumer_Value_61_summary.json','Matrix_Producer_Boundary_63_summary.json','Matrix_Direct_Change_64_summary.json'],effect='Editorial current-state correction only; no numeric changes.'),
      dict(id='E89-protocol81-retries',source='sources/Matrix_Transfer_81_protocol.json#require[2]',original='19 NaN dead-slot rejects per scene before timed arms',corrected='81 uses one at57 per each of four episodes, total4;77 separately tested19 ring positions per scene,total38.',effect='Frozen protocol retained; retry_scope/orders/results already specify actual execution.'),
      dict(id='E83-callback-boundary',source='Historical70/74 statements',corrected='clean.query observed at RGB-ready entry before commit/on_rgb, not at external delivery completion.',effect='Timing interpretation correction; raw timestamps unchanged.')]
    write_json(O/'07_provenance/errata.json',errata)
    # All source/remote locator strings are searchable, without asserting availability.
    references={}
    def walk(x,src,pointer=''):
        if isinstance(x,dict):
            for k,v in x.items():
                if k.startswith('/home/ws/work/kv_video_exp'):
                    refs=references.setdefault(k,dict(path=k,referenced_by=set(),sha256=set()))
                    refs['referenced_by'].add(src)
                    if isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v):refs['sha256'].add(v)
                walk(v,src,pointer+'/'+str(k))
        elif isinstance(x,list):
            for i,v in enumerate(x):walk(v,src,pointer+'/'+str(i))
        elif isinstance(x,str) and x.startswith('/home/ws/work/kv_video_exp') and '\n' not in x and len(x)<500:
            references.setdefault(x,dict(path=x,referenced_by=set(),sha256=set()))['referenced_by'].add(src)
    for n in names:
        if n.endswith('.json'):walk(obj(n),'08_archive/repository/'+n)
    locators=[dict(path=r['path'],referenced_by=sorted(r['referenced_by']),known_sha256=sorted(r['sha256']),availability='historical locator, not rechecked individually') for r in references.values()]
    write_json(O/'07_provenance/remote_artifact_locator.json',locators)
    write_text(O/'07_provenance/large_artifacts.txt','''
本包完整保存当前小型研究档案、可重算数值、标签与源码快照；模型权重、环境、实验视频、原始张量和大体积trace留在5080，以遵守空间及计费流量约束。
远端根目录：/home/ws/work/kv_video_exp。
已收录的专用索引：remote_metadata/evidence68_raw_record_index.json（67系列648原记录）、supplement83_raw_record_index.json（78/81/82系列516原记录）、input_identity/model_configs/environment/source索引。专用索引来自原交付包并已校验清单。
remote_artifact_locator从冻结JSON提取全部已知路径，供搜索；其中可能包含历史失败/已清理中间件，不能把出现过的路径当作刚刚验证仍存在。09/21/29/31/32/50/54视频的定位和哈希在对应receipt/manifest内。
已有论文PDF和绘图产物不用于本轮重新写作/绘图，故未加入本包主材料；省略项和原Git哈希列于repository_file_catalog.csv，可从固定私人提交恢复。
所有核对/复制发生在数据层，不启动GPU，不下载模型，不自动执行archive中的启动脚本。旧脚本可能含原绝对路径和run目录，直接重跑会破坏独立实验条件；需要复现实验时先按协议建立新输出目录。
''')

    write_text(O/'00_START_HERE.txt','''
TideKV 论文写作材料包90

用途：供作者自行组织论文。包含想法、做过的工作、正负结果、比较、标签、相关文献、证据与代码；本轮没有写论文正文或画新图。

建议阅读顺序：
1. 01_ideas/idea_and_evolution_notes.txt：研究目标、澄清、实际机制与演化。
2. 02_results/all_result_comparisons.csv：33项结果及各自基线/范围；core_tables是当前可直接重算的主要表，study_rows覆盖更早机制和失败分支。
3. 02_results/baseline_dictionary.csv、measurement_and_statistics.txt：每个强基线和数字到底表示什么。
4. 03_quality/cohort_index.csv与quality_rows.csv：分批质量、接受性、原话来源；不跨批合并。
5. 04_related_work/comparison.csv与references.bib：17项具体相关工作对照、21条引文；原文链接与已读版本保留。
6. 05_claims：主张对应证据、已回答问题、尚未建立的边界。
7. 07_provenance：本轮复核、勘误、Git来源、硬件/配置/原始记录索引。
8. 08_archive/repository：冻结的小型证据、全部研究源码与历史记录，可离线搜索。历史“running/pending”应结合05_claims当前状态解释。

常用查找：
默认/强普通/保护比较：core_tables/service_runs.csv，existing_table_values86.json。
私有日志88.02%与时间差归因：08_archive/repository/evidence/TideKV_Supplement_83_summary.json及core_tables。
Waypoint同可见性17.92%：08_archive/repository/evidence/TideKV_P4_Same_Visibility_86_audit.json、Waypoint_Continuation_21_summary.json。
版本必要性与普通最小备份：08_archive/repository/evidence/TideKV_Dependency_02_summary.json、Waypoint_Last_Reader_55_summary.json。
投机信号负结果：all_result_comparisons，08_archive/repository/evidence/Matrix_Consumer_Value_61_*和Matrix_Direct_Change_64_*。
原始v1计划是历史设计；后续用户要求、实际协议与当前结果优先。

离线核验（Python3标准库，不用GPU）：
  python3 06_reproduction/verify_package.py
  python3 06_reproduction/recompute_core_tables.py
第一条检查所有包内文件哈希；第二条重算主要计时/内存/端点对照，打印结果，不改包内数据。

数据完整性以MANIFEST.json为准。CSV为UTF-8 BOM，适合表格软件；JSON保留null、嵌套字段和原始精度。数值必须保留其工作点、比较基线、端点及质量批次。
这是作者内部材料，非匿名投稿包。大媒体和模型不搬运，原始位置/哈希可由07_provenance查找。
''')
    write_json(O/'07_provenance/package_scope.json',dict(schema='tidekv_writing_materials90/v1',snapshot_commit=head,
       original_plan=dict(source_name=args.original_plan.name,sha256=digest(plan),bytes=len(plan)),
       source_files_total=len(names),archived_files=sum(r['included'] for r in registry),excluded_files=sum(not r['included'] for r in registry),
       result_catalog_rows=len(corrected['rows']),quality_rows=len(quality),quality_cohorts=len(cohorts),study_exports=exports,
       related_work_papers=17,bibliography_entries=21,remote_locators=len(locators),new_experiments=0,new_labels=0,new_figures=0,new_manuscript_text=0,
       note='Assembly notes are structured author reference material, not a manuscript; originals are frozen and errata explicit.'))
    print(json.dumps(dict(status='assembled',output=str(O),archived_files=sum(r['included'] for r in registry),study_exports=len(exports),quality_rows=len(quality),remote_locators=len(locators))))

if __name__=='__main__':main()
