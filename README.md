# TideKV（朝汐）

[LingBot 与 vLLM 分页写时复制的同卡比较](evidence/TideKV_LingBot_Paged_105/结论.md)。固定重试先交付与连续指令响应的结果分别报告。

[当前双语论文和 ac6 阅读包](paper/ATC2027_READING_DRAFT.md) · [中英文 LaTeX 正文](paper/atc2027/)

Matrix-Game-4 日志释放时刻配对实验，两个场景共八对。在接受时释放，保留物理槽的原有写入栅栏，同时持有的日志峰值从 58.14 降至 29.07 MiB，分配器已分配峰值每对降低 30.32 MiB。每四帧块平均差 0.019 ms，八对中五对更快。同批复核另收录 LingBot 固定回放复制量与 Waypoint 整段分配器峰值。 [配对数据与复核记录](evidence/TideKV_Release_104/结论.txt)

[一月投稿的撰稿入口、主结果与对照来源](materials/WRITING_START_2027_01.md)

LingBot 单卡同位置重试，固定一条已有平稳轨迹的四次撤销并轮换五轮。内部对照采用优化逐行恢复，从判定撤销至替代画面主机就绪平均 106.66 ms，TideKV 为 83.45 ms，缩短 21.77%（23.22 ms）。先保留已经滚动的窗口省 22.73 ms，再跨重试借用旧行省 0.49 ms。需保留历史的位置，每次借用避免新复制 274.22 MiB。团队手写复现 TideKV 两条恢复规则，测得 83.42 ms，用于核对收益来源。 [固定轨迹机制消融](evidence/TideKV_LingBot_Retry_102/结论.md)

Hy-Nomas 在单张 RTX 5080 上完成 54 层 INT8 缓存的交互回退实验。相对同样使用页锁定内存和异步复制的全量恢复，复用驻留历史使 CPU→GPU 的 KV 和量化尺度载荷减少 23.86%–61.59%，回退耗时缩短 18.17%–48.60%。普通增量恢复与 TideKV 的复制计划逐段相同，四个工作点的配对均值差均小于 0.10 ms。这个工作点支持跨架构的恢复机制，未观察到超过普通增量恢复的独立 ROB 收益。 [分条件结果](evidence/TideKV_Hy_Nomas_100/结论.md)

Self Forcing 官方 DMD 在单卡 RTX 5080 上验证了同位置重试。832×480、四步去噪，替代块及其后一块的 RGB、潜变量、全部 30 层 KV、文本缓存、解码器特征、位置及随机数状态均与未执行错误候选的参考逐位一致。官方默认 21 潜帧容量和发生历史淘汰的 6 潜帧滑窗均通过。
在 6 潜帧滑窗，显式恢复→直接覆盖使撤销判定至首批替代画面主机就绪的均值 1591.88→1585.23 ms（缩短 0.42%），私有备份 822.66→0 MiB。原生同位置重试本身也是零备份，同一端点 1587.91 ms。共同滑窗实现带来的差异与重试机制增量分开。 [跨模型结果与逐对核验](evidence/TideKV_Self_Forcing_99/结论.md)

在三个场景的 144 次正式运行中，普通 KV 恢复和 TideKV 使用相同的撤销规则，三秒均产出 84 帧，各自的 180 次输入都在 200 ms 内得到对应的主机画面。TideKV 将输入响应 P95 从 196.2 ms 降到 174.9 ms（缩短 10.83%），距 200 ms 期限的余量从 3.8 ms 增至 25.1 ms。各次运行的出块间隔 P95 平均缩短 11.23%。这两项改善在 12 种输入条件中均可见。[分条件结果](evidence/TideKV_Grid97/cells.csv)

撤销后，TideKV 保留已经就位的有效 KV，让重试直接覆盖过时部分。在历史和输入均可配对的 84 次撤销中，从决定撤销到替代画面在主机就绪，普通恢复平均用时 106.8 ms，TideKV 平均用时 83.5 ms，每次都更早就绪，平均提前 23.3 ms。[配对撤销记录](evidence/TideKV_Grid97/matched_cancellations.csv) · [机制归因](evidence/TideKV_Grid97/结论与归因.txt)

相同外部投机算法、输出和撤销功能下，TideKV 相对普通保护的稳态吞吐变化为 +0.219%，含一次撤销为 +0.560%；全段分别为 +0.164% 和 +0.354%。相对无保护的外部算法，正常稳态为 +0.002%。 私有保护 1,160.860→63.985 MiB，减少 94.488%；稳态分配峰值少 1,096.875 MiB（8.431%）。普通/Tide 的全段分配峰值分别为 13,371.328/13,371.328 MiB，峰值均发生于前八块。

固定对照和机制验证已完成。可支持的主张是按重试的合法读取范围减少保护状态与撤销成本。一般性的整段加速和满足画质要求的 200 ms 显示响应仍未建立。 [六组数值与来源](evidence/TideKV_External_95_current_comparison.txt) · [恢复验证](evidence/TideKV_External_95_r61_analysis.json) · [七页中文汇报](paper/advisor92/TideKV_Research_Report_zh.pdf)。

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


历史重读：[复核与评价修正](evidence/TideKV_History_93_review.txt)、[原始数值重算及Git核验](evidence/TideKV_History_93_audit.json)。同可见性尾部、实际取消和跨后端低成本保护已有证据；有限CPU最小备份不等于外部系统端到端匹配。

当前导师汇报日期为 2026 年 11 月 17 日，第 2–3 页解释机制，第 4 页给出六组外部算法对照。[PDF](paper/advisor92/TideKV_Research_Report_zh.pdf) · [交付校验](evidence/TideKV_Report_96_delivery.json)。
