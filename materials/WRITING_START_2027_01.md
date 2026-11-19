# TideKV 一月投稿撰稿入口

2026 年 11 月 19 日，按私库主线 `e28c032` 复核。可以开始写机制论文。建议首先解释一个可验证的决定：当后继生成改写历史、延后的维护仍要读取父版本，或者未发布候选被要求重试时，运行时如何确定必须保留的旧 KV、可借用的现有副本，以及可以直接覆盖的槽位。

## 开篇可以用的反例

固定两个候选，同一组物理槽位。允许只重试最新者时，在被检查的 Matrix 环形缓存上可以省掉私有 KV 副本；只改变允许的行为，加入父子一起回退，子候选逐出的 K 行和 V 行便都需要保留。这个对照把“允许回退到哪里”和“有几个候选”分开。19 个环位置的 2,584 项枚举检查针对固定写入和恢复程序，不同回退范围的对比属于 CPU 契约检查。模型运行的正确性另有 RGB、缓存和随机数状态核验。以这个例子引出读取顺序、副本寿命、重试覆写和最后读者四项事实，再给出每个后端如何取得这些事实。[机制推导与反例](../evidence/TideKV_Contribution_91_review.txt) · [枚举结果](../evidence/TideKV_Contribution_91_backup_search.json)

## 正文证据

| 用途 | 对照与结果 | 取数入口 |
|---|---|---|
| 拆分同位置重试延迟 | LingBot，内部优化逐行恢复对 TideKV，固定轨迹四处撤销、五轮配对。判定撤销到替代画面在主机就绪平均 106.66→83.45 ms，缩短 21.77%。逐步移除窗口往返和重复制旧行分别省 22.73、0.49 ms。 | [分项与范围](../evidence/TideKV_LingBot_Retry_102/结论.md) · [逐次数据](../evidence/TideKV_LingBot_Retry_102/events.csv) |
| 检查真实输入时是否也有这项收益 | LingBot，三场景、两种运动、两种发送节奏。在 84 个同输入同历史的撤销事件里，替代画面均提前就绪，平均提前 23.26 ms。输入到主机 P95 为 196.18→174.94 ms，两侧三秒产出均为 84 帧。 | [匹配事件](../evidence/TideKV_Grid97/matched_cancellations.csv) · [三场景汇总](../evidence/TideKV_Grid97/paired_comparison.json) |
| 与独立团队的恢复实现比较 | Hy-Nomas 官方归档回退，54 层 INT8 合成 KV、四种历史长度。相对官方实现，GPU 缓存恢复可读的耗时缩短 93.90%–96.48%，含通用数据搬运优化。共享高效复制实现后，相对全量恢复，复用已驻留历史再省 18.17%–48.60% 的恢复时间，少传 23.86%–61.59% 的 KV 与量化尺度。普通增量对照也达到相同的必需传输量。 | [四种实现及归因](../evidence/TideKV_Hy_Nomas_100/结论.md) · [正式记录](../evidence/TideKV_Hy_Nomas_100/formal.json) |
| 说明何时已无额外备份可省 | Self Forcing 官方实现在被测同位置重试上已经能直接覆盖。官方原生和共同优化滑窗上的直接覆盖均为零私有 KV 备份。替代块及后继块的输出和状态已同各自参考比对。 | [官方原生对照](../evidence/TideKV_Self_Forcing_99/结论.md) |
| 衡量共用同一套模型时的整段代价 | Matrix-Game-4 官方默认两步运行时对 TideKV，完整服务吞吐 49.427→50.192 FPS（+1.548%）。另批四轨迹把最终方案、无保护波前和同功能保护分开，精简保护后的完整服务速度距无保护波前约 0.078%。 | [默认比较](../evidence/TideKV_Default_Comparison_78_summary.json) · [归因与跨轨迹复核](../evidence/TideKV_Final_Reflection_83.txt) |
| 延后维护时的最后读者及存储 | Waypoint 的同一输出可见时机下，私有持有量 48.00→39.40 MiB，减少 17.92%，这一批次有直接的用户接受记录。私有持有量与显卡分配峰值分别报告。 | [历史核查与相同可见性对照](../evidence/TideKV_History_93_review.txt) |

最可能的评审问题是：熟悉每个后端的人也能手写这些省略，TideKV 提供了什么？用固定回退范围的反例、跨模型的具体适配与可复现的保存范围回答。再解释外部实现自身已经满足规则时为何增量消失。普通活跃性、事务提交、波前调度都有先例。宽泛的深 ROB 或独立投机预测加速超出现有数据。[近邻机制逐项比较](../evidence/TideKV_Related_Work_89.json) · [投机算法适配的同功能对照](../evidence/TideKV_External_95_r62_reflection.json) · [机制证据复核](../evidence/TideKV_External_Evidence_Gaps_103.md)

## 现有材料

[原写作包目录](writing90/00_START_HERE.txt) 和 [OSDI 工作稿](../paper/submission/main.tex) 可复用早期机制推导与数据。二者于 11 月 16 日冻结，写新稿时应从上表引用后续的三场景实验、官方对照与重试消融。固定轨迹的五种实现在同进程逐位一致，复跑与历史进程从第 0 块就有画面哈希差异。稿件若表述复现范围，应写明这个区别。[跨进程核验](../evidence/TideKV_LingBot_Retry_102/cross_process.json)

本次复核解析了全部 1,063 个受跟踪 JSON，检查了旧稿清单的 46 项文件哈希、写作包精简 Git 副本中可得的 97 项清单文件以及外部比较审计引用的 18 项来源哈希，均一致。另从逐次数据重算了 LingBot 与 Hy-Nomas 主结果，核对了 Matrix 官方参照与 Self Forcing 状态等价记录。

## 一月投稿窗口

原仓库的已排版稿面向 OSDI 2027。对以系统机制、实现和实验为主的这篇稿，建议选择 ACM SIGOPS ATC 2027 常规研究长文。正文含图表和附录上限 12 页，参考文献另计，双盲评审。ATC 第一轮重点看前两页，可在这两页讲完一个必须备份的反例、TideKV 的规则和一项标明比较对象的关键结果。全文截止 2027 年 1 月 19 日 AoE。[ATC 官方征稿](https://atc.sigops.org/2027/call-for-papers/)

同月还有其他窗口。ACM HPDC 摘要注册和全文截止分别为 1 月 11 日和 18 日 AoE，征稿强调并行与分布式计算。ACM SIGMETRICS 冬季轮摘要注册和全文截止分别为 1 月 4 日和 11 日 AoE，适合围绕性能分析和模型验证组织的稿件。[HPDC 官方征稿](https://hpdc.sci.utah.edu/2027/calls-cfp.html) · [SIGMETRICS 官方征稿](https://www.sigmetrics.org/sigmetrics2027/call_for_papers.html)
