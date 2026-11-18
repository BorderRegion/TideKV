# TideKV（朝汐）

当前新增任务：共享合并已接入真实流水线：延期串行与原生同父RGB/latent/完整cache/RNG精确；原生/TF各serial和merged四组253帧完成，合并各15对并排空末次维护。20张固定抽帧结构正常，仅助手诊断；批量同父RGB/latent相对RMS3.309%/2.301%，不等同人评。新恢复CPU16次NaN拒绝、8接受和4个撤回父维护反例通过；R58正在真实模型验证保留已完成父clean的单候选恢复。

当前：四latent五组容量对照完成，15/15正式窗口有效。Tide对同功能优化普通保护，配对FPS中位+0.207%（三轮全正），完整路径allocated峰值少1,096.875MiB（−9.653%），私有保护−94.488%；三轮各16块输出/RNG与未保护TF一致。对未保护TF吞吐约持平（配对−0.019%，方向混合）。原生四步14.323、TF13.442、固定一步31.359FPS；新工作点无独立输入/新人工Q，不能据此宣称200ms实时。R54和R57已结束；R58合并排程恢复资格运行中。

下一步：到5080核对R58 PID2040628。核实实际merged父clean不依赖后继相机，再用该实际父状态作为参照，验证普通/Tide各两次NaN拒绝后的RGB/latent/TF/完整状态/RNG。资格通过后做公共合并下固定有限正常/取消成本对照；不得把R56网络−4.518%当Tide或应用FPS。

范围：R45计时/恢复成本有效，但其单latent工作点画质失败，且TF全为首步退出、缺论文共享维护合并；不是完整作者强运行时或已接受质量案例。历史Matrix/Waypoint已接受结果保持。详见[适配与画质审计](evidence/TideKV_External_95_scope_quality_audit.json)、[统一分块诊断](evidence/TideKV_External_95_r48_reflection.json)。

最新六组对照与机制说明：[外部比较总表](evidence/TideKV_External_95_current_comparison.txt)。

恢复时依次读 [当前状态](CURRENT_STATE.json)、[要求](REQUIREMENTS.md)、[当前决策](CURRENT_DECISION.txt)、[下一步](NEXT_DESIGN.json)。总体判断另读 [证据账本](BEST_EVIDENCE_LEDGER.txt) 和 [当前总表](CURRENT_RESULTS.txt)。旧入口全文保存在history，历史文件中的“正在运行”不是当前状态。

审查报告：[最新完整复核89](evidence/TideKV_Repository_Review_89.txt)、[17项原文对照](evidence/TideKV_Related_Work_89.json)、[验证与协议勘误](evidence/TideKV_Review_89_validation.json)；历史[仓库审查84](evidence/TideKV_Repository_Review_84.txt)；[当前主张与证据86](evidence/TideKV_Claim_Evidence_86.json)；[TransKV具体对照84](evidence/TideKV_Related_Work_84.json)。完整索引：[RESULTS_INDEX](RESULTS_INDEX.md)。

当前数值：78同批对默认+1.548%；81对强普通+1.531%、对同释放旧保护+0.468%、对纯波前-0.078%；恢复日志减少88.02%。82实际路径对强普通主机FPS+1.049/+1.178%，约48.4FPS，原生60产能仍不足。Waypoint约13%主机尾间隔、原子ROB存储-37.86%、同可见性P4/P8存储各-17.92%属于各自批次和基线，保留独立质量来源。

贡献定位：按允许读取/重试行为管理历史版本，借用已有副本、消除死备份、分离发布与退休。通用事务KV、普通活跃性分析、原生早RGB回调不是新发明；没有独立选择器或通用多父乱序收益。77仅一个未发布候选、同位置重试，双退休槽不能写成双投机候选。

精简Git保存经过筛选的证据和源码；模型、视频、原张量、追踪及完整运行环境留5080。必要大传输优先IPv6。当前实验补包：/home/ws/work/kv_video_exp/deliverables/TideKV_Final77_Supplement_83（zip498978B）。本地/远端根状态的提交后回执为TideKV_Report94_remote_sync.json，不在提交内形成自引用。

相关工作当前以[复核89](evidence/TideKV_Related_Work_89.json)为准，[85](evidence/TideKV_Overlap_Reassessment_85.txt)保留历史依据。补入ReplaySSM、KVTether、PLDI幂等处理、DeltaLog、Windowed-MTP、KVGuard和DSpark。宽泛活跃性/重执行/事务/波前原理已有先例；未发现所审原文完整覆盖具体保留规则。无完整重复不自动证明贡献强，共享组件也不自动等于方法重复。

论文入口：[完整初稿](paper/TideKV_Draft_86.html)、[纯文本](paper/TideKV_Draft_86.txt)、[中文机制与反思](paper/TideKV_Mechanism_86_zh.txt)、[可重算表](paper/TideKV_Paper_Tables_86.json)。用python3 sources/build_tidekv_paper_86.py重建。86找回P4已接受批次的同可见性存储对照，不能再仅把17.92%关联到P8边界接受。

当前交付：[论文PDF](paper/submission/TideKV.pdf)、[中文导读](paper/submission/REVIEW_NOTES_zh.txt)、[源码与重建说明](paper/submission/README.txt)、[图册](paper/submission/figures/TideKV_Figure_Atlas.pdf)。ac6：/home/ubuntu/ftp/TideKV_OSDI2027_Paper_87.zip（约0.85MB）。[会议与政策](paper/submission/venue.json)、[本轮检查与反思](evidence/TideKV_Paper_87_reflection.txt)。旧86初稿保持可追溯。

中文全文：[阅读PDF](paper/chinese88/TideKV_Chinese_88.pdf)、[重建说明](paper/chinese88/README.txt)。ac6：`/home/ubuntu/ftp/TideKV_Chinese_88.pdf`；双语合包`TideKV_Bilingual_Reading_88.zip`（约1.83MB）。英文87原文件及科学数据均未改动。

材料90：[阅读入口](materials/writing90/00_START_HERE.txt)、[复核结果](evidence/TideKV_Materials_90_review.txt)、[交付与哈希](evidence/TideKV_Materials_90_delivery.json)。ac6 `/home/ubuntu/ftp/TideKV_Writing_Materials_90.zip`。Git此目录为新增资料，完整ZIP另含1306份冻结证据/源码；可离线核验和重算。

最新贡献复核91：[机制与应用论证](evidence/TideKV_Contribution_91_review.txt)、[问题处理结果](evidence/TideKV_Contribution_91_questions.json)、[可重算数据](evidence/TideKV_Contribution_91_analysis.json)、[补包](evidence/TideKV_Contribution_91_delivery.json)。合法回退范围决定必要备份；相同信息的普通最小备份可匹配，旧200ms期限收益保留，当前77在线Q/容量扩展仍未建立。

导师汇报：[9页中文PDF](paper/advisor92/TideKV_Research_Report_zh.pdf)、[源码说明](paper/advisor92/README.txt)、[校验](paper/advisor92/validation.json)、[交付](evidence/TideKV_Report_92_delivery.json)。ac6 `/home/ubuntu/ftp/TideKV_Research_Report_zh.pdf`。本次用户明确授权汇报正文及科研配图，旧稿件保持。

历史重读：[复核与评价修正](evidence/TideKV_History_93_review.txt)、[原始数值重算及Git核验](evidence/TideKV_History_93_audit.json)。同可见性尾部、实际取消和跨后端低成本保护已有证据；有限CPU最小备份不等于外部系统端到端匹配。

当前汇报：[10页中文PDF](paper/advisor92/TideKV_Research_Report_zh.pdf)、[修订说明](evidence/TideKV_Report_94_revision.txt)、[交付校验](evidence/TideKV_Report_94_delivery.json)。原9页版本保留在Git历史；FTP同名文件已更新。
