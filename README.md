# KV、ROB 与本地实时生成：私人研究记录

仓库地址：https://github.com/BorderRegion/kv-rob-research-memory（private）。

这是 BorderRegion 授权建立的研究状态仓库，用于在会话压缩、换会话或换主机后恢复工作。原始实验数据保存在 RTX5080，仓库保存经过筛选的小文件和可核对的来源。

恢复工作时依次阅读：

1. `CURRENT_STATE.json`：当前阶段、任务状态、下一步及尚未完成的要求。
2. `REQUIREMENTS.md`：用户目标与持续约束。
3. `CURRENT_DECISION.txt`：最新完整反思；历史决定只在需要时追溯。
4. `NEXT_DESIGN.json`：设计状态，不等于已实现、已批准科学结论或已执行。
5. `RESULTS_INDEX.md` 与 `evidence/`：结果及适用范围。

当前结论：分组ROB在两条连续轨迹上使私有张量持有量相对原子ROB减少24MiB（37.857%）。cost22的16个窗口进一步确认：相对普通P4，P95/最大主机出帧间隔下降约13.3%，吞吐代价0.25%–0.79%；相同输出参考的最大间隔下降约14.4%。相对原子ROB没有稳定速度增益。当前同工作量调度空间已接近平均成本下界；下一项只审计一个共享三步FP8原生60工作点，维持Q要求，尚未冻结/执行。review21的83.16MB盲评包仍留5080、待本批反馈；跨批数值差异已单独核对。所有cost22 GPU/CPU任务已结束。完整Q、内部信息价值与正常时间本地呈现目标保持active。

大文件根目录：5080 的 `/home/ws/work/kv_video_exp`。源码与适配器在 `research/`，实验在 `runs/`，分析在 `reports/`，评审包在 `review_packages/`。本地工作区为 `/home/jiu/vedio_kv_exp`。SSH 使用本机已有别名和凭证配置，仓库不保存认证资料。

`provenance/manifest.json` 为纳入仓库的原文件位置、字节数和 SHA256。`sources/` 是部分关键实现和协议的快照，完整依赖图与冻结源码见远端对应运行的 `sources/`、manifest；不要直接在本机启动 GPU 脚本。

每个阶段结束时更新状态、决定、结果来源并提交。启动任务前重新检查远端 PID、进度与完成标记：仓库快照不能证明任务仍在运行。保留失败尝试和负面结果；禁止把设计、诊断、代理指标写成最终应用收益。
