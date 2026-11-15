# KV、ROB 与本地实时生成：私人研究记录

仓库地址：https://github.com/BorderRegion/kv-rob-research-memory（private）。

这是 BorderRegion 授权建立的研究状态仓库，用于在会话压缩、换会话或换主机后恢复工作。原始实验数据保存在 RTX5080，仓库保存经过筛选的小文件和可核对的来源。

恢复工作时依次阅读：

1. `CURRENT_STATE.json`：当前阶段、任务状态、下一步及尚未完成的要求。
2. `REQUIREMENTS.md`：用户目标与持续约束。
3. `CURRENT_DECISION.txt`：最新完整反思；历史决定只在需要时追溯。
4. `NEXT_DESIGN.json`：设计状态，不等于已实现、已批准科学结论或已执行。
5. `RESULTS_INDEX.md` 与 `evidence/`：结果及适用范围。

当前状态：强普通与ROB两轨迹两相位均稳态无重复/丢帧；ROB平均携带输入帧提前约2.2ms、输入年龄降低1.84至1.87ms，P95输入延迟基本不变；服务FPS下降0.27至0.40%，allocator增加约21.25MiB。生命周期优化单独降低维护1.57%和显式任务+scratch峰值14.46%，整allocator峰值不降。新FP8质量待评审50，不沿用32。 当前GPU空闲，目标active；review32已完成，新review50等待接受性。

交付更新（2026-11-15）：用户指定的review21包已从5080通过IPv6直接传到ac6 `/home/ubuntu/ftp/Waypoint_Continuation_Review_21.zip`，83,159,808字节，源/目的SHA256一致。本机无媒体副本；本批质量反馈现已收到并单独归档。

大文件根目录：5080 的 `/home/ws/work/kv_video_exp`。源码与适配器在 `research/`，实验在 `runs/`，分析在 `reports/`，评审包在 `review_packages/`。本地工作区为 `/home/jiu/vedio_kv_exp`。SSH 使用本机已有别名和凭证配置，仓库不保存认证资料。

`provenance/manifest.json` 为纳入仓库的原文件位置、字节数和 SHA256。`sources/` 是部分关键实现和协议的快照，完整依赖图与冻结源码见远端对应运行的 `sources/`、manifest；不要直接在本机启动 GPU 脚本。

每个阶段结束时更新状态、决定、结果来源并提交。启动任务前重新检查远端 PID、进度与完成标记：仓库快照不能证明任务仍在运行。保留失败尝试和负面结果；禁止把设计、诊断、代理指标写成最终应用收益。
