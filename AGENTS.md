# TideKV 研究上下文恢复

先读 README.md、CURRENT_STATE.json、REQUIREMENTS.md、CURRENT_DECISION.txt、NEXT_DESIGN.json。只在定位证据时读取历史记录。用户后续指令优先于本仓库记录。

- 已完成记录先核对再使用；检查远端进程和状态，避免重复启动或覆盖原始结果。
- 精简仓库不是全部实验档案；缺失结果先沿 RESULTS_INDEX.md 和 manifest 到远端读取小型报告。
- 区分主机就绪、播放重建、真实可见响应；区分服务 FPS、显示 FPS、模型时间/墙钟比。
- 强基线共享所有通用优化。内部投机信息的增量、ROB执行贡献、存储优化分别归因。
- 新工作先检查 NEXT_DESIGN 的进入/停止条件，再冻结实际协议。设计状态不得被默认为实验完成。
- 质量允许在可调复合Q下权衡；已收到的用户口头评审有效，各批不合并评分标准，不强迫重新提交格式。
- 所有大计算和大文件留5080；必要大传输IPv6优先。禁止上传凭证、权重、视频、原始张量或原始追踪。
- 不自动运行整套历史脚本，不因一次负面结果追加网格直到得到正数，不修改固定上游源码。
- 阶段结束更新当前状态、决策、证据索引和小型摘要；新提交不得包含秘密。

- 汇报整个项目、评估paper立足点或选择下一实验前，必须读取BEST_EVIDENCE_LEDGER.txt，并与CURRENT_STATE的最新支线合看。不得用近期FP8失败覆盖review21/31等历史已接受配置，不得把不同基线收益混为一项。

- 项目正式名称为TideKV（朝汐），GitHub私人仓库BorderRegion/TideKV。实验历史文件名与模型名保留；当前结果表见CURRENT_RESULTS.txt和CURRENT_RESULTS.json。

- 贡献和相关工作判断须结合evidence/TideKV_Contribution_Review_74.txt：不要把组合净收益全部归于ROB，把跨度当池深，把原生早发布兼容性当新加速，或把同可见性等价写成对native策略等价。

- 历史75/76见evidence/TideKV_Reflection_16.txt：75显存去重约1.46GiB但慢约1%；76日志200.52MiB是有界同位置重试契约，不能说恢复瞬间物理缓存全等或所有FIFO/深ROB均适用。

- 历史77实现契约：单未发布候选的零私有KV备份，双退休槽不等于双未提交候选；双方共享提交后及时释放。见evidence/TideKV_Reflection_17.txt。该阶段尚未复测浏览器；最终77的82桥接现已完成，当前端点以82/83为准。

- 当前默认/强普通总表读evidence/TideKV_Overall_Comparison_78.txt。78已把默认纳入随机重复计时；不要用77单次native资格参考合算正式收益。当前77方法未改，75容量分支未合并。

- 投稿问题/下一实验选择先读evidence/TideKV_Paper_Coverage_79.txt。必要性/最小备份、真实取消、67独立输入、71真实回调负结果、68/72交付均已做；77版本桥接与可选Q策略扩展分开。旧阶段设计中的pending不代表当前缺口。

- 最终80–83见evidence/TideKV_Final_Reflection_83.txt：81四轨迹强普通+1.531%，同保护+0.468%；82实际交付强普通+1.049/+1.178%，回调尾部对强普通方向不一致，原生60仍约48.4FPS。固定系列已完成，无GPU任务排队。不要把旧71端点负结果当作最终77当前结果。

- 审查84为当前恢复入口：读evidence/TideKV_Repository_Review_84.txt和TideKV_Claim_Evidence_84.json。74的TransKV未核验线索已由84关闭；不能把事务KV/池/提交或通用活跃性当独占创新。历史70/74的clean先后措辞以83/84为准：查询在RGB ready入口、commit/on_rgb之前。

- 相关工作重合程度以复核85为准：共享KV/事务/池术语、使用已有原理、同一应用标签都不能单独判断核心贡献重复或独创。逐项比较状态、读写与恢复义务及收益来源；不把多个近邻的部分能力拼成一个已存在的完整系统。两篇RealtimeWAM与波前组件有直接原理重合，不能夸大成全部版本机制已被覆盖，也不能抹去这项组件先例。

- 最新论文入口86：paper/TideKV_Draft_86.html及TideKV_Mechanism_86_zh.txt，当前claim86。统一机制、条件正确性、强对照归因已经写成完整初稿；下一步为稿件审读/格式，非新实验清单。P4连续21本来就有同可见性owned−17.9238%且直接对应review21接受视频，86已回查原记录；scratch单列，不能写成整卡显存下降。

- 最新稿件入口87：paper/submission/TideKV.pdf，OSDI2027 Research Track官方USENIX模板，9页/五图/三表；data与scripts可无GPU重建。没有新实验或标签。ac6 FTP包已校验，Git保留小型PDF/SVG/PNG是本次用户明确要求的论文资产，实验视频/权重禁令保持。当前是实质AI起草的working draft；OSDI禁止主要AI生成正文，作者需实质修订，不能把披露误当合规终稿或已投稿。

- 最新阅读交付88：paper/chinese88/TideKV_Chinese_88.pdf是英文87全文中文译本（13页），ac6有独立PDF及双语ZIP。只是翻译/排版，科学证据不变；英文paper/submission整目录哈希保持。后续按用户审读意见修改，不自动重启实验。

- 最新复核入口89：evidence/TideKV_Repository_Review_89.txt、TideKV_Related_Work_89.json。补入ReplaySSM/KVTether/PLDI2012等近邻，承认基础原理与波前先例，未证实具体规则完整重复；不可把多个论文能力拼成一篇。当前77 accept-all与强制恢复不等于在线Q选择器收益，29/Lingbot用途证据仍保留。81协议require遗留19次/scene，实际81为4次、77为38次，89有勘误，冻结协议不得改写。本轮用户要求暂不改文章；无新实验。

- 最新材料入口90：materials/writing90/00_START_HERE.txt及evidence/TideKV_Materials_90_summary.json。先审查1375文件，再完成写作包（ac6 FTP）。旧CURRENT_RESULTS消费者未实现措辞已更正：59/63资格、61/64选择筛查均完成；无数值改变。原始全部小型档案在ZIP及固定Git418ba67，新增材料在当前Git；不要把Git子目录误当完整解压包。用户本轮要求材料，不是新图/稿件/实验。

- 最新贡献入口91：evidence/TideKV_Contribution_91_review.txt及questions.json。全树完整性+19位置/2584子集CPU验证：必要保存量依赖合法回退范围；同信息普通最小备份可匹配。初版错误负对照预期与修订已保留。08的预置200ms主机迟到率改善是已存在应用证据，不要说用途空白；当前77自然Q/容量跨越仍未建立。相同81工作点剩余保护全消除条件空间约0.07815%，勿再无依据重开FPS网格。本轮没有新GPU/标签/论文正文。

- 最新交付92：paper/advisor92/TideKV_Research_Report_zh.pdf为9页中文导师汇报，正文无内部阶段号，4张矢量图。当前科学结论仍91，无新实验或标签。ac6磁盘交付后仅约4MB可用；清理仅pip HTTP缓存，模型视频未传输。

- 历史重读93：evidence/TideKV_History_93_review.txt。已重算96次真实到达取消、同可见性14.4%尾间隔与Lingbot保护成本；不得重新泛称用途未验证。普通最小备份为有限CPU语义对照，不是外部完整系统端到端复现。在线Q/容量跨越是扩大主张的可选实验，不是当前论文统一必做项；当前FPS小幅判断保持。

- 当前交付94覆盖92：同一路径paper/advisor92/TideKV_Research_Report_zh.pdf已更新为10页/5图，ac6 FTP同名PDF更新。新增既有同输出尾部、跨后端附加保护成本和96次实际取消内容；原始实验/标签/投稿文件不变。在线Q/容量为可选扩展，无自动新GPU任务。

- 95用户授权补外部方法验证，优先本地单卡持续交互视频、当前输入、时限/质量/显存约束。官方默认、内部强普通、同功能消融与外部论文方法分列。Speculative Forcing TF当前为独立适配资格，不是官方代码或性能复现完成；先查5080实时状态和95最新回执再继续。
