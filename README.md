# KV、ROB 与本地实时生成：私人研究记录

仓库地址：https://github.com/BorderRegion/kv-rob-research-memory（private）。

这是 BorderRegion 授权建立的研究状态仓库，用于在会话压缩、换会话或换主机后恢复工作。原始实验数据保存在 RTX5080，仓库保存经过筛选的小文件和可核对的来源。

恢复工作时依次阅读：

1. `CURRENT_STATE.json`：当前阶段、任务状态、下一步及尚未完成的要求。
2. `REQUIREMENTS.md`：用户目标与持续约束。
3. `CURRENT_DECISION.txt`：最新完整反思；历史决定只在需要时追溯。
4. `NEXT_DESIGN.json`：设计状态，不等于已实现、已批准科学结论或已执行。
5. `RESULTS_INDEX.md` 与 `evidence/`：结果及适用范围。

当前状态：42紧凑表示GPU资格通过；43真实32全局历史普通P8测量完成，平均产能63FPS左右，固定相位0有3.11%重复/丢帧、另一相位零，原自动ROB门槛未通过。44同均匀期限的普通串行oracle可消除损失；完全免维护的剩余准入空间均值约2.2—2.6ms、最大约11.5—11.8ms，尚非实测方法收益。下一项先实现/核查因果普通时钟计划，再做最小普通对照；不盲目加ROB、负载网格或新评审。当前GPU空闲，目标active。

交付更新（2026-11-15）：用户指定的review21包已从5080通过IPv6直接传到ac6 `/home/ubuntu/ftp/Waypoint_Continuation_Review_21.zip`，83,159,808字节，源/目的SHA256一致。本机无媒体副本；本批质量反馈现已收到并单独归档。

大文件根目录：5080 的 `/home/ws/work/kv_video_exp`。源码与适配器在 `research/`，实验在 `runs/`，分析在 `reports/`，评审包在 `review_packages/`。本地工作区为 `/home/jiu/vedio_kv_exp`。SSH 使用本机已有别名和凭证配置，仓库不保存认证资料。

`provenance/manifest.json` 为纳入仓库的原文件位置、字节数和 SHA256。`sources/` 是部分关键实现和协议的快照，完整依赖图与冻结源码见远端对应运行的 `sources/`、manifest；不要直接在本机启动 GPU 脚本。

每个阶段结束时更新状态、决定、结果来源并提交。启动任务前重新检查远端 PID、进度与完成标记：仓库快照不能证明任务仍在运行。保留失败尝试和负面结果；禁止把设计、诊断、代理指标写成最终应用收益。
