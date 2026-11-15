# TideKV

**Versioned KV Maintenance for Real-Time Generation**

中文名：**朝汐**。面向实时生成的版本化KV维护。

仓库地址：https://github.com/BorderRegion/TideKV（private）。

这是 TideKV 的私人研究仓库，由 BorderRegion 授权建立，用于在会话压缩、换会话或换主机后恢复工作。原始实验数据保存在 RTX5080，仓库保存经过筛选的小文件和可核对的来源。

恢复全项目判断时，先读 `BEST_EVIDENCE_LEDGER.txt`，保留跨阶段的强证据及其基线、端点和质量来源，再读取最新支线。

恢复工作时依次阅读：

1. `CURRENT_STATE.json`：当前阶段、任务状态、下一步及尚未完成的要求。
2. `REQUIREMENTS.md`：用户目标与持续约束。
3. `CURRENT_DECISION.txt`：最新完整反思；历史决定只在需要时追溯。
4. `NEXT_DESIGN.json`：设计状态，不等于已实现、已批准科学结论或已执行。
5. `RESULTS_INDEX.md` 与 `evidence/`：结果及适用范围。

当前状态：第一性原则复盘完成，历史正面证据保留。下一项先界定最小KV版本保护与合法普通分组之间的因果差别；当前未启动新GPU实验。详见CURRENT_DECISION.txt和NEXT_DESIGN.json。

交付更新（2026-11-15）：用户指定的review21包已从5080通过IPv6直接传到ac6 `/home/ubuntu/ftp/Waypoint_Continuation_Review_21.zip`，83,159,808字节，源/目的SHA256一致。本机无媒体副本；本批质量反馈现已收到并单独归档。

大文件根目录：5080 的 `/home/ws/work/kv_video_exp`。源码与适配器在 `research/`，实验在 `runs/`，分析在 `reports/`，评审包在 `review_packages/`。本地工作区为 `/home/jiu/vedio_kv_exp`。SSH 使用本机已有别名和凭证配置，仓库不保存认证资料。

`provenance/manifest.json` 为纳入仓库的原文件位置、字节数和 SHA256。`sources/` 是部分关键实现和协议的快照，完整依赖图与冻结源码见远端对应运行的 `sources/`、manifest；不要直接在本机启动 GPU 脚本。

每个阶段结束时更新状态、决定、结果来源并提交。启动任务前重新检查远端 PID、进度与完成标记：仓库快照不能证明任务仍在运行。保留失败尝试和负面结果；禁止把设计、诊断、代理指标写成最终应用收益。


## 当前实验结果

| 验证内容 | 模型与比较基线 | 主要结果 | 质量／当前结论 |
|---|---|---|---|
| 低成本版本隔离 | Lingbot：旧ROB → 共享历史轻量ROB | 30.992→37.825 FPS（+22.05%）；ROB额外allocated峰值4.992→0.440 GiB（−91.19%） | 实现等价性通过；原有运动画质问题未解决 |
| 维护时机与新鲜度 | Lingbot：同样优化后的强普通基线 | 最长产出间隔−28.88%；平均输入状态年龄−11.81%；FPS−0.47% | 时序收益成立；运动画质仍有问题 |
| 渐进提交与回收 | Waypoint：原子ROB → 渐进ROB | 私有持有量63.397→39.397 MiB（−37.86%）；修正载荷48→12 MiB（−75%） | 评审21六段全部满分、全部接受 |
| 同预算执行调度 | Waypoint：强普通P4 | 主机P95出块间隔−13.25%～−13.36%；FPS−0.25%～−0.79% | 同策略评审21接受；计时来自独立运行 |
| 严重迟到控制 | Waypoint：强普通P4 | 200ms主机迟到115→40、95→60；分别−65.22%、−36.84% | 两轨迹技术复测方向一致；旧时间配置 |
| 局部维护取消 | Waypoint：继续全部修正 → 单次提前停止 | 维护组128→120（−6.25%） | 评审29四对八侧全部接受 |
| 完整低频维护 | Waypoint：完整P4 → 完整P8 | 每轨迹维护组216→108（−50%） | 评审31两配置均满分接受 |
| 临时KV生命周期 | Waypoint FP8：旧渐进ROB → 省去已失效保护拷贝 | 任务+scratch峰值83.37→71.31 MiB（−14.46%）；维护耗时−1.57% | 同进程输出/持久状态一致 |
| 原生60FPS候选分支 | Waypoint FP8：强普通因果日历 | 平均输入到携带帧提前约2.2ms；FPS−0.27%～−0.40% | 评审50拒绝；普通三步/四步评审54也因模糊拒绝 |
| 投机信息独立增量 | 跨阶段：同信息时刻的强简单规则 | 尚未证明额外性能增益 | 待验证 |

详细端点、比较范围和可核对来源见 [CURRENT_RESULTS.json](CURRENT_RESULTS.json)；跨阶段有效证据见 [BEST_EVIDENCE_LEDGER.txt](BEST_EVIDENCE_LEDGER.txt)。
