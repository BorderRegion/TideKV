# TideKV 双语阅读稿

## 2026-12-02 第二次协作修订

英文 11 页，中文 10 页，均含参考文献。本机正文为 `/home/jiu/paper_go/TideKV_paper/TideKV_ATC2027.pdf` 和同目录下的 `TideKV_ATC2027_zh.pdf`。ac6 的 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_2.zip` 含双语论文、双语图集、LaTeX、可重建的绘图代码与审计数据。本机副本为 `/home/jiu/paper_go/TideKV_Manuscript_Revision_2.zip`。

固定四次 Matrix-Game 环形写入，在 19 个满环起点上逐一改变允许回退的范围。对照独立重放，四种权限所需的私有 KV 张量分别为 0、2、4、6 个。在图 2b 中可以逐候选辨认相应位置。全部 311,296 项为标记张量上的 CPU 写入规划器检查。GPU 性能数据来自单、双候选配置。程序、事先写下的检验方案和各环位结果见 `sources/rollback_depth.py`、`evidence/rollback_depth_protocol.txt` 和 `evidence/rollback_depth.json`。

用 LingBot 丛林固定回放在刷新与保留历史两类取消上的耗时降幅，按另两场景的匹配事件类型组成加权，得到 23.15 ms。直接读取这两个场景的 51 个匹配事件、19 对运行，取消决定到主机替代 RGB 的实际平均降幅为 23.28 ms。输入送达至主机画面的 P95 另按三场景的全部 180 条输入计算，依然是 196.18 到 174.94 ms。上述比较保持取消策略相同，逐行恢复对照由本研究实现。与同策略、同注意力负载的独立分页写时复制实现仍缺少实测。

包内十份分语言插图全部独立重建并核对像素；四份阅读 PDF 中的嵌入位图仅为三张上游条件输入。本机与 ac6 FTP 压缩包逐字节校验一致。旧包另名留存。

- `TideKV_Manuscript_Revision_2.zip` SHA-256 `cc4d6b13ffc48290c59bccb654db6c730200304e6ef1876cae592dd4a988f347`
- `TideKV_ATC2027.pdf` SHA-256 `e1420e4de47750a9d24b2f1e96c6e2a57f24ac58f9d89f031bc3f9b53b2aff5f`
- `TideKV_ATC2027_zh.pdf` SHA-256 `3a7013eacf9f728c125a35cc61e9f2082f6deda07c619f119470af231336260a`

[模拟评审后的证据复核](ATC2027_MOCK_REVIEW_AUDIT.md)列出预算敏感性、Matrix 的配对区间、旧页池与 V 环试验的适用范围，以及可区分布局和恢复规则的对照设计。

## 上一版

英文《TideKV: Reader-Guided KV Cache Recovery for Interactive Video Generation》共 12 页，中文《TideKV：按需恢复交互式视频生成的 KV 缓存》共 10 页，均含参考文献。两种语言均在前两页完整交代问题、方法与贡献。前三图展示滑窗与环形缓存的恢复规则，后两图分别展示指令至主机的延迟和版本寿命。

编辑源目录为本机 `/home/jiu/paper_go/TideKV_paper/`，原投稿工作目录下的 `joint_manuscript` 指向该处。ac6 的 `/home/ubuntu/ftp/TideKV_Manuscript_Revision.zip` 含正文、图集、LaTeX、绘图代码和作图记录。复制本包到任意主机后，可按包内阅读说明重建。

LingBot 的 196.18→174.94 ms 是同一取消策略下与本研究优化逐行恢复对照的 180 条输入 P95。固定回放的 23.22 ms 平均差额中，保留窗口解释 22.73 ms，复用逐出行再省 0.49 ms。Matrix-Game 配对比较中的 58.14→29.07 MiB 是同时存活的日志峰值。单卡上没有测量同策略分页写时复制或多会话接纳上限。本次编辑沿用既有实验结果。

- `TideKV_Manuscript_Revision.zip` SHA-256 `051509356f19b38bb2cd2f3bec064f8da8b760ce9569371d2c991f598763249b`
- `TideKV_ATC2027.pdf` SHA-256 `958162f65183b3085b7222594c66c8d6985da8fe114c1d5d4d0b37184b770f24`
- `TideKV_ATC2027_zh.pdf` SHA-256 `0a1c56b69bc79817dc06e808b1016fa9c827eb4815a5a88c49e45f0575837ef4`
