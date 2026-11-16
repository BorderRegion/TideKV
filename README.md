# TideKV（朝汐）

当前：英文OSDI2027模板工作稿87与完整中文阅读译本88均已交付ac6 FTP；中文13页，全文、五张图和三张表已翻译。实验与既有接受性保持，下一步由用户审读。

恢复时依次读 [当前状态](CURRENT_STATE.json)、[要求](REQUIREMENTS.md)、[当前决策](CURRENT_DECISION.txt)、[下一步](NEXT_DESIGN.json)。总体判断另读 [证据账本](BEST_EVIDENCE_LEDGER.txt) 和 [当前总表](CURRENT_RESULTS.txt)。旧入口全文保存在history，历史文件中的“正在运行”不是当前状态。

审查报告：[仓库审查84](evidence/TideKV_Repository_Review_84.txt)；[当前主张与证据86](evidence/TideKV_Claim_Evidence_86.json)；[TransKV具体对照84](evidence/TideKV_Related_Work_84.json)。完整索引：[RESULTS_INDEX](RESULTS_INDEX.md)。

当前数值：78同批对默认+1.548%；81对强普通+1.531%、对同释放旧保护+0.468%、对纯波前-0.078%；恢复日志减少88.02%。82实际路径对强普通主机FPS+1.049/+1.178%，约48.4FPS，原生60产能仍不足。Waypoint约13%主机尾间隔、原子ROB存储-37.86%、同可见性P4/P8存储各-17.92%属于各自批次和基线，保留独立质量来源。

贡献定位：按允许读取/重试行为管理历史版本，借用已有副本、消除死备份、分离发布与退休。通用事务KV、普通活跃性分析、原生早RGB回调不是新发明；没有独立选择器或通用多父乱序收益。77仅一个未发布候选、同位置重试，双退休槽不能写成双投机候选。

精简Git保存经过筛选的证据和源码；模型、视频、原张量、追踪及完整运行环境留5080。必要大传输优先IPv6。当前实验补包：/home/ws/work/kv_video_exp/deliverables/TideKV_Final77_Supplement_83（zip498978B）。本地/远端根状态的提交后回执为TideKV_Paper88_remote_sync.json，不在提交内形成自引用。

相关工作判断以[复核85](evidence/TideKV_Overlap_Reassessment_85.txt)为准：共有系统构件不等于核心贡献重复。当前未见所核对近邻给出完整历史版本/重试规则；波前调度有直接组件先例。既有规则与数值保留，不要求将所有近邻强行改造成新基线。

论文入口：[完整初稿](paper/TideKV_Draft_86.html)、[纯文本](paper/TideKV_Draft_86.txt)、[中文机制与反思](paper/TideKV_Mechanism_86_zh.txt)、[可重算表](paper/TideKV_Paper_Tables_86.json)。用python3 sources/build_tidekv_paper_86.py重建。86找回P4已接受批次的同可见性存储对照，不能再仅把17.92%关联到P8边界接受。

当前交付：[论文PDF](paper/submission/TideKV.pdf)、[中文导读](paper/submission/REVIEW_NOTES_zh.txt)、[源码与重建说明](paper/submission/README.txt)、[图册](paper/submission/figures/TideKV_Figure_Atlas.pdf)。ac6：/home/ubuntu/ftp/TideKV_OSDI2027_Paper_87.zip（约0.85MB）。[会议与政策](paper/submission/venue.json)、[本轮检查与反思](evidence/TideKV_Paper_87_reflection.txt)。旧86初稿保持可追溯。

中文全文：[阅读PDF](paper/chinese88/TideKV_Chinese_88.pdf)、[重建说明](paper/chinese88/README.txt)。ac6：`/home/ubuntu/ftp/TideKV_Chinese_88.pdf`；双语合包`TideKV_Bilingual_Reading_88.zip`（约1.83MB）。英文87原文件及科学数据均未改动。
