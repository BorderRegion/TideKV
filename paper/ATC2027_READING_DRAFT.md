# TideKV 双语阅读稿（2026-12-02）

英文《TideKV: Reader-Guided KV Cache Recovery for Interactive Video Generation》共 12 页，中文《TideKV：按需恢复交互式视频生成的 KV 缓存》共 10 页，均含参考文献。两种语言均在前两页完整交代问题、方法与贡献。前三图展示滑窗与环形缓存的恢复规则，后两图分别展示指令至主机的延迟和版本寿命。

编辑源目录为本机 `/home/jiu/paper_go/TideKV_paper/`，原投稿工作目录下的 `joint_manuscript` 指向该处。ac6 的 `/home/ubuntu/ftp/TideKV_Manuscript_Revision.zip` 含正文、图集、LaTeX、绘图代码和作图记录。复制本包到任意主机后，可按包内阅读说明重建。

LingBot 的 196.18→174.94 ms 是同一取消策略下与本研究优化逐行恢复对照的 180 条输入 P95。固定回放的 23.22 ms 平均差额中，保留窗口解释 22.73 ms，复用逐出行再省 0.49 ms。Matrix-Game 配对比较中的 58.14→29.07 MiB 是同时存活的日志峰值。单卡上没有测量同策略分页写时复制或多会话接纳上限。本次编辑沿用既有实验结果。

- `TideKV_Manuscript_Revision.zip` SHA-256 `051509356f19b38bb2cd2f3bec064f8da8b760ce9569371d2c991f598763249b`
- `TideKV_ATC2027.pdf` SHA-256 `958162f65183b3085b7222594c66c8d6985da8fe114c1d5d4d0b37184b770f24`
- `TideKV_ATC2027_zh.pdf` SHA-256 `0a1c56b69bc79817dc06e808b1016fa9c827eb4815a5a88c49e45f0575837ef4`
