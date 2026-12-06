# 论文贡献与实验依据

在单卡交互式视频生成中，前台已改写的缓存仍可能被重试和延后的维护读取。方法要回答两个具体问题。一次覆写之后，哪些版本要留给合法的后续计算？留下的副本什么时候可以释放？正文先给出只改变回退权限就会改变必要备份的对照，再用重试延迟、维护读取与日志寿命检验这两个判断。

| 论文位置 | 对照与读法 | 随包记录 |
|---|---|---|
| 摘要、图 1 | Matrix-Game 固定四次环形写入，在 19 个满环起点逐一改变可回退的后缀。0、2、4、6 是带标记 CPU 枚举的最少私有张量数。GPU 恢复验证覆盖一、双候选。 | [逐起点枚举](atc2027/figure_source/evidence/rollback_depth.json) |
| 引言、图 4 与图 5 | LingBot 的优化逐行恢复与 TideKV 共用本文的解码前取消策略。同一输入与已接受历史下的 84 对取消全部更早就绪。固定位置回放分离保留窗口与复用旧行各自的贡献。 | [匹配取消](atc2027/figure_source/evidence/TideKV_Grid97/matched_cancellations.csv) · [固定回放](atc2027/figure_source/evidence/TideKV_LingBot_Retry_102/events.csv) |
| 图 6 | Matrix-Game 固定物理栅栏，只改日志释放时机，八对运行的同时存活日志峰值均减半。Waypoint 固定发布边界，逐组跟踪尚待消费的旧行。 | [八对释放计时与存储](../evidence/TideKV_Release_104/summary.json) · [Waypoint 的维护读取](atc2027/figure_source/evidence/waypoint_parent160.json) |
| 表 7 | Hy-Nomas 以官方撤销实现为外部参照，并列另三条路径。54 层合成归档的 128 次正式恢复用于复算四行四列均值。异步全量与缺失行恢复的时间差隔离了驻留复用的作用。 | [四种实现的计时与传输量](atc2027/figure_source/evidence/hynomas_rewind.csv) |
| 第 5.2 节 | 同一套基于 Speculative Forcing 的本地验证器，在同一块各强制拒绝一次。两种恢复方式各三轮的 GPU 流恢复区间中位数为 22.736、0.236 ms。归档可分别核对拒绝后的恢复、模型计算和整段分配。 | [六次恢复的逐次计时](atc2027/figure_source/evidence/verifier_fixed_rejection.csv) · [分阶段分配](../evidence/TideKV_External_95_r62_reflection.json) |

首页给出这项方法、应用收益和验证方法。备份量随回退权限变化在固定布局下检验。LingBot 满窗十一行、三十层，双向逻辑载荷为 5.89 GiB。匹配的 84 次取消均更早就绪，平均提前 23.26 ms。同策略、同三秒产出下，每次运行的出块间隔 P95 跨运行取均值为 208.31 与 184.92 ms，十二种负载各自的均值均下降。对应的原始计量来自[逐次运行](atc2027/figure_source/evidence/TideKV_Grid97/compact_rows.json)与[逐次匹配](atc2027/figure_source/evidence/TideKV_Grid97/matched_cancellations.csv)。

从完整定时记录依次剔除丛林、巨石阵、工业街区，在其余两场景重新汇总后，指令响应 P95 分别缩短 20.88、21.21、22.54 ms。每次每种实现保留 120 条指令。[逐次运行](atc2027/figure_source/evidence/TideKV_Grid97/compact_rows.json) · [复算程序](../sources/paired_timing.py)

这些结果来自已经完成的实验。普通增量规划器在 Hy-Nomas 发出与 TideKV 相同的传输，Self Forcing 的原生同位重试已经无需私有 KV 备份。LingBot 中完整独立分页 CoW 的同取消策略比较仍缺实测。现有的单层 V 环实验、整模型资格检查和 Matrix-Game 整父状态页池均在第 5.2 节交代。

双语论文与数据包的取数、构建和图形来源见[交付记录](ATC2027_READING_DRAFT.md)。
