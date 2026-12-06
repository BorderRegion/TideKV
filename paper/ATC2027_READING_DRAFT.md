# TideKV 双语阅读稿

## 2026-12-06 第十六版，恢复方法与外部布局对照

英文 13 页（文献始于第 12 页），中文 10 页（文献始于第 9 页）。从同一次取消的两种计时终点解释分页和连续窗口的结果。加入逐格输入响应、四次固定环写入下的具体备份位置、Waypoint 层组的最后读取，以及刷新和沿用两类取消的加权分析。数值取自已有运行。

[阅读与分页核查](ATC2027_FINAL_REVIEW_16.md) · [稿件源码](atc2027)

ac6 阅读包 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_16.zip`，SHA-256 `8563c6adba7231f3a887c3227414460840b779244d2b0e7925139846ae3fe805`。PDF 可直接在该 FTP 的 `TideKV_Revision_16/` 阅读。

## 2026-12-06 第十五版，直接分页对照与单栏图

中文 7 页、英文 9 页，均含参考文献。摘要以收到新指令时的连续窗口为例。五幅单栏图配合正文说明回退权限、同位重试、复制次序、实际指令响应和异步释放。固定回放与定时输入分开报告，两次对照各取同批 TideKV 运行。

[实验与比较对象](../evidence/TideKV_LingBot_Paged_105/结论.md) · [版本说明](ATC2027_FINAL_REVIEW_15.md) · [双语稿源](atc2027/)

ac6 阅读包 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_15.zip`，SHA-256 `9b5d506e5abd847479e398faec68a8e556a789f1191c4485031dfa6f8750c813`。直接阅读 PDF 在同一 FTP 的 `TideKV_Revision_15/`。


## 2026-12-06 第十四版，双语论文终审

图 4 的始终接受对照会准备逐行恢复、同步 GPU 并检查指令。源代码、正文、图注和数据说明现已对齐。每次剔除一个完整场景后，同一取消策略下其余 120 条指令的汇总 P95 仍缩短 20.88–22.54 ms。引言直接交代论文与块共享、暂存待验证写入的关系。双语 PDF 与两份图集从交付源重建后，36 页的渲染逐页一致。

[论文终审](ATC2027_FINAL_REVIEW_14.md) · [源数据与计量索引](ATC2027_NUMERICAL_INDEX.csv) · [剔除场景及配对重采样](../sources/paired_timing.py)

ac6 交付包 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_14.zip`，SHA-256 `3eae5e10264edf688e13489b63178375da1c3de7be1678e6f359fdb33008d5b5`。英文 PDF `d7b3500d3577dacf086c39e0c178f1b179c307ada93552a73e7a7e43cffd0ddd`，中文 PDF `4cd3f28e107a6e82f75d76e0ff54d316eac5ba4d4f8ff303eb611c3f7a6bd7ab`。

## 2026-12-06 第十三版，首页讲清方法、创新和实际收益

固定四次环形写入，只改变允许撤回的后缀长度，所需私有备份便随之改变。双语首页将这个例子与逐后端实现的版本保护规则、现实负载下的收益、部分回退暴露复制次序错误的测试连在一起。LingBot 的同策略指令响应 P95 从 196.2 降至 174.9 ms。输入和已接受历史相同的 84 对取消均更早就绪，平均提前 23.26 ms。两侧每次三秒均交付 84 帧，每次运行出块间隔 P95 的跨运行均值从 208.31 降至 184.92 ms，十二种负载各自的均值均下降。数值均复核已有原始记录。

[贡献与实验依据](ATC2027_CONTRIBUTION_EVIDENCE.md) · [数字索引](ATC2027_NUMERICAL_INDEX.csv) · [中英文稿源](atc2027/)

ac6 交付包 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_13.zip`，SHA-256 `3d960b89408e197135017dcc1c46214447e4a642685797a9023c59c6c900c027`。中文 PDF `9dde62ee354a47ee97bd04489c2f49f949e4529f960444a926680583e4596f7c`，英文 PDF `edccd6ead394b6a060238e7e989e22328185de2eb1a7afc500d1ebbcc32b1828`。

## 2026-12-06 第十二版，重新对照实验仓库组织贡献

固定 Matrix-Game 写入只改回退权限，是判断保留哪些 KV 版本的主对照。LingBot 的匹配取消和固定回放量出重试路径实际少搬了多少。Matrix-Game 接受时释放与 Waypoint 最后维护读取说明何时可以交还备份。中英文摘要、引言及结论按此组织。

表 7 恢复了 Hy-Nomas 官方实现一列，并将共同异步复制、普通增量与 TideKV 并列。128 次正式操作的各格均值已从原始 `formal.json` 重算。第 5.2 节现在报告在同一外部算法的本地验证器下，第 10 块固定拒绝的三对流上恢复区间。逐行恢复与 TideKV 各自的中位数为 22.736、0.236 ms。未新增 GPU 实验。另核对了真实输入的 84 对同历史取消及两种发布时机的结果来源。

[各项证据与对应文件](ATC2027_RELEASE_REVIEW_12.md) · [数字索引](ATC2027_NUMERICAL_INDEX.csv) · [中英文稿源](atc2027/)

ac6 交付包 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_12.zip`，SHA-256 `037ebe0837462e15d923c11a5a5827b94f93e4aae659096cba803598ff1b4704`。中文 PDF `f6deb71c83bfabea9af72df54b0c2deb962782b04021259ff168b686a4ec890d`，英文 PDF `273a2c0e3254a2191364004ca5ad799c434ac7ceb16b2ff0fcde7c0e9d097efc`。

## 2026-12-06 第十一版，主张、机制与复现核查

两种语言在摘要中交代 LingBot 的解码前回调由上游提供，取消控制器由本文加入。用允许回退的后缀长度 d 与图中的旧尾行 h 分别表述备份下限；方法段说明同一槽上，哪个恢复写入会覆盖尚待借用的源值。由每个实现的 180 条指令复算，优化逐行恢复与 TideKV 的送达到主机 RGB P95 为 196.18 和 174.94 ms。固定回放的 22.73 和 0.49 ms 对应另外的计时起点。

后续交付由维护者主动通读前两页并沿每项主结论查回基线、原始样本、计时端点与机制。同步检查双语、图表、书目、分页和投稿要求，从交付包重建并对照读者实际拿到的文件。刊稿主张的实测缺口单列，常规校样自行完成。ATC 的作者责任与正式稿要求已收入阅读说明。

[本版复核](ATC2027_RELEASE_REVIEW_11.md) · [主稿源文件](atc2027/) · [计量索引](ATC2027_NUMERICAL_INDEX.csv)

ac6 交付包 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_11.zip`。ZIP SHA-256 `aecfb618535eaffd89ce74c0e1819a246114fc659ca6b9fc090d636a1cd5399c`，中文 PDF `1642214525a43189bdadd23a33a68ddd52ff9db9aac75c5fce43f2533744afc9`，英文 PDF `b64536c332a1acf1696599f085a249157dfaff29fb7b1768606e56e37e30020a`。

## 2026-12-06 第十版，双栏排版审阅

第九版英文第 7 页正确性表和主结果图同页，图注下左、右栏只余两行与三行。重排后核查表在第 6 页，主结果图在第 7 页并与第 4.1 节结果同页。中文核查表和主结果图分别在第 5、6 页。统一了七张表的表头与文字列对齐，恢复步骤分出三个操作阶段，修正中文行内标题句号和长标题断行，调整书目的网址换行及末页栏平衡。

双语 PDF 分别为 13、11 页（含文献），各 6 图、7 表、23 条书目、59 个 PDF 内部跳转。全部逐页复核，结果数据、图形、文献内容及外链目的地与第九版一致。成品已放在 ac6 的 /home/ubuntu/ftp/TideKV_Manuscript_Revision_10.zip。

[排版审阅](ATC2027_LAYOUT_REVIEW_10.md) · [排版与引文核查](ATC2027_FORMAT_AND_CITATIONS.md)

- ZIP SHA-256 d501deac4211ccb114e1070ce88abb4de751fb746a915f1d6afbd77d8bf41749
- EN PDF SHA-256 f0f315911c53d02b6855c34a42709ae294917ffcbd4a34a4a79afcfdab51336b
- ZH PDF SHA-256 eced6c46d2e871992f6c3a68d3481cc32e5185d9bb866933713c253f9d3217e6

## 2026-12-06 第九版，按正文栏宽重绘六幅图

图 1、3 用同一套环位与版本符号呈现回退范围和恢复次序。图 2 对齐保留行与重试日志。图 4 按同取消策略突出优化逐行恢复与 TideKV 的 196.18 和 174.94 ms，保留每种实现的 180 条指令与十二种负载的配对 P95。图 5 从原始记录绘制 20 对固定回放、51 对跨场景取消。图 6 区分逻辑日志、物理槽及等待维护读取的旧行。未增加 GPU 实验。图 4 场景输入保留上游署名与许可证。

[图文对应及绘图数据](atc2027/figure_source/图文对应.md) · [重建双语矢量图](atc2027/figure_source/rebuild.py) · [排版与引文检查](ATC2027_FORMAT_AND_CITATIONS.md)

中英文分别为 13 和 11 页（含文献），各 6 图、7 表、23 条文献。两种语言的独立图集各 6 页。比较原始事件、核验字体和 PDF 内部跳转、检查灰度与三类色觉模拟，再从解压后的配图源逐图重建，12 张成品在 300 dpi 下逐像素一致。纸面最小字号 6.06 pt。ac6 交付包为 /home/ubuntu/ftp/TideKV_Manuscript_Revision_9.zip。

- ZIP SHA-256 d93d45dd7be1c7f0ac77414eca0f7416c17591b325789482c77f5428cb3cf728
- EN PDF SHA-256 cab48a6cc5bc6b4987ab4d1aac5e004d1fa65d0a8fe10923bd0233aaa7b521f4
- ZH PDF SHA-256 108733194bf7416d608a02725412949470d38670c7651d669ce2534baa02b499

## 2026-12-05 第八版，正文篇幅与机制归因

英文正文由第七版的第 9 页延伸至第 12 页，含参考文献共 13 页；中文正文至第 10 页，含文献共 11 页。两种语言各 6 幅图、7 张表、23 条文献。首页仍以同一环形写入的父子回退开篇。第 3 节加入双候选日志的具体操作与晋升场景，第 4 节补入固定回放的逐次配对、同前缀跨场景比较、等调度吞吐的量级以及上游默认对照。第 5 节交代完整 K/V 布局替换和显存容量的证据边界。

新增图 5 从已归档的逐事件 CSV 重绘。保持窗口位置，仅复用旧行，在一个刷新位置几乎持平，三个保留历史的位置共十五对均更快。用丛林回放的刷新、保留两类均值，按其他两场景的匹配事件组成估计，单次取消预期节省 23.15 ms，51 对实测 23.28 ms。完整定时输入下，优化逐行恢复与 TideKV 的指令到主机 RGB P95 仍为 196.18 与 174.94 ms（−10.8%）。没有新增 GPU 运行。

Matrix-Game 另批上游默认、关闭恢复的波前、波前加 TideKV 分别为 49.43、50.25、50.19 FPS。同一波前下选择性保护相对完整保护的吞吐 +0.47%。以关闭恢复的实测块时固定其余工作，估算这部分保护开销全部消除时的增幅约 0.55%。完整独立分页 CoW 的同策略对照仍待实测。

[正文与操作摘录](atc2027/) · [逐事件图程序](atc2027/figure_source/plates/src/fig6.py) · [数字索引](ATC2027_NUMERICAL_INDEX.csv) · [排版与引用](ATC2027_FORMAT_AND_CITATIONS.md)

本机阅读稿为 `/home/jiu/paper_go/TideKV_paper/`，本机包和 ac6 的 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_8.zip` 已校验一致。

- `TideKV_Manuscript_Revision_8.zip` SHA-256 `a00fa3b2bcfa7ca6e349c4cae6cf0080c81dcc59d48a4e7a154d5af1ecd7ff4b`
- `TideKV_ATC2027.pdf` SHA-256 `8dca517ef1fab7d1a1e27d843a04af1bf2233f22d39836dd563a28b91ad4a08d`
- `TideKV_ATC2027_zh.pdf` SHA-256 `c6f390f69ebefde0eb766417777f2b2e7b0c8fb088668426f9ae2c07c2be0428`

## 2026-12-04 第七版，按读取依赖重组

《TideKV 按读取依赖恢复交互式视频生成的 KV 缓存》。首页在同一组 Matrix-Game 环形写入上改变父子回退权限。新的结果节从 LingBot 单卡指令响应讲起，然后解释回退范围何时需要多留一行、最后一次可能读取又何时允许释放。手写适配器、上游回调、自建取消策略的职责分别标明。

同一取消策略下，与本团队优化逐行恢复对照，各 180 条指令的送达至首个响应块解码并抵达主机 P95 为 196.18 和 174.94 ms，缩短 10.8%。固定回放中，单次取消至替代画面就绪平均节省 23.22 ms，其中窗口留在原位贡献 22.73 ms，复用旧行贡献 0.49 ms。两项计时起点不同。既有配对记录已复算，本次未启动新 GPU 实验。相同取消策略下独立整套分页 CoW 的端到端性能仍待实测。

中文 9 页，英文 10 页，均含文献。两版均为 5 幅图、7 张表、23 条实际引用的文献。[TeX 源文件](atc2027/) · [数字索引，文件名相对于压缩包](ATC2027_NUMERICAL_INDEX.csv) · [格式与引文核查](ATC2027_FORMAT_AND_CITATIONS.md)

本机阅读目录为 `/home/jiu/paper_go/TideKV_paper/`，完整包位于本机 `/home/jiu/paper_go/TideKV_Manuscript_Revision_7.zip` 及 ac6 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_7.zip`。两端 SHA-256 相同。包内补充计量包含默认实现的整体效果、三种 Matrix-Game 对照、全段分配器峰值和布局原型的比较范围。

- `TideKV_Manuscript_Revision_7.zip` SHA-256 `2c81276471732696b8489b93aff913b9f840728b76cab30d01ae85ce3c1cd112`
- `TideKV_ATC2027.pdf` SHA-256 `d07b356f9287c9b354d07f11a1d4bb0a3a34821dcce3f60d51c808ea580aaaf9`
- `TideKV_ATC2027_zh.pdf` SHA-256 `07748682d5b717f628b3a781c8e6fbef43b69214b9d7739af8a7e4d7913b4e34`

## 2026-12-03 第六版格式、排版与引文核查

英文 11 页，中文 10 页。修正 TransKV 暂存与提交、ReplaySSM 回退的机制表述，Matrix-Game 环形写入补上实验对应函数的上游来源。两版均有 23 条被引文献、5 幅图、7 张表，各 56 个内部链接均到达已存在的目标。中文末页重排后检查了书目完整性。格式依据、页码来源和两种语言的成品检查见[核查记录](ATC2027_FORMAT_AND_CITATIONS.md)。本次沿用现有实验。

本机与 ac6 FTP 的 `TideKV_Manuscript_Revision_6.zip` 已逐字节核验。

- `TideKV_Manuscript_Revision_6.zip` SHA-256 `71d98aa6247d94a0add2a966d21bca25001b2ac8f6852e0b2d37c248b431ceec`
- `TideKV_ATC2027.pdf` SHA-256 `0ed7c8210a44f98c58f710f86b66e0d61e8b7b316ec950e367ee62e1df1ce12b`
- `TideKV_ATC2027_zh.pdf` SHA-256 `77fd64fd9019e0b9e07ce66e63ddcae825e5406d739379e6f855b41fc2618da2`

## 2026-12-03 第五次协作修订

围绕读者第一次读摘要、引言和主图时提出的问题修订双语稿。引言交代 LingBot 重试保留已移位窗口后，被逐出的一行在保留历史块与刷新块上的两种去向。摘要用父、子候选的不同回退权限说明相同物理写入为何需要不同备份。图 4 交代四条曲线的取消策略和从指令到首个替代块在主机就绪的端点。图 5 说明 Matrix-Game 的共同槽栅栏及 Waypoint 的相同发布时间，区分任务私有状态、工作区和分配器计量。

复算三场景原始输入，各实现 180 条；相同取消策略下，本项目优化逐行恢复与 TideKV 的 P95 分别为 196.18 与 174.94 ms（缩短 10.8%）。另一个固定回放中，减少窗口往返与复用备份分别节省 22.73 和 0.49 ms/次。此次为写作修订，沿用既有 GPU 测量；完整独立分页 CoW 的同策略端到端对照仍待实测。

中文 10 页，英文 11 页，均含参考文献。[当前正文源码](atc2027/) 已同步。完整包位于本机 `/home/jiu/paper_go/TideKV_Manuscript_Revision_5.zip` 和 ac6 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_5.zip`。

- `TideKV_Manuscript_Revision_5.zip` SHA-256 `646546a7320fc71d5a89d0644e8eb6cc93315b5c4e4800660b47c1102bf8d365`
- `TideKV_ATC2027.pdf` SHA-256 `c0b91c0922e4c6ccceb54b6e9f4e9c56d86f7013501693356a1431c7e2843480`
- `TideKV_ATC2027_zh.pdf` SHA-256 `94d8063971be42250e8d2c7bd681f2e6dc08d9fdc0d260e1bcc416878ced31dd`

## 2026-12-03 第四次协作修订

《TideKV：交互式视频生成中的 KV 缓存版本管理》（中文 10 页，英文 11 页，含参考文献）。本次为叙事与编排修订，沿用第三版实验数据。英文标题为 *TideKV: Managing KV Cache Versions in Interactive Video Generation*。

引言从取消后十一行有效历史已在重试位置说起，在同一组环形写入上改变允许回退的范围来说明版本的去留。Matrix-Game 的接受事件关闭最后一条回退路径，而 GPU 物理槽仍可能在写；Waypoint 的前台越过槽位之后，尚未执行的维护层组仍需要旧版本。评测依据这三种事件展开。Self Forcing 与 Hy-Nomas 形成讨论中的适用边界；合成归档实验的四个工作点均保留，完整传输/上游计量亦收入包内 CSV。LingBot 在同取消策略下与本项目优化逐行恢复对照，从送达到使用该指令的首个块在主机就绪，逐行恢复与 TideKV 的 P95 分别为 196.18 与 174.94 ms；与外部完整分页 CoW 引擎的同策略端到端比较仍留待实测。

- 本机工作稿在 `/home/jiu/paper_go/TideKV_paper/`；完整包在本机 `/home/jiu/paper_go/TideKV_Manuscript_Revision_4.zip` 和 ac6 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_4.zip`。本仓库[当前 TeX 源码](atc2027/) 与该包对应。
- `TideKV_Manuscript_Revision_4.zip` SHA-256 `f9057dec16b485f107d83b0322b794dfe1cccdc2c60b39597369835906a484bb`
- `TideKV_ATC2027.pdf` SHA-256 `92049df838c1f082376c553e12d8a72582bcb8ae6783e8108a0f2b0ed700f433`
- `TideKV_ATC2027_zh.pdf` SHA-256 `3cca90d09833079f6def26e9c7d9100c53dbc3d445cfb5e28bd9b6db072c7062`

## 2026-12-02 第三次协作修订

当前阅读稿为中文 10 页、英文 12 页，均含文献。两人分工改写摘要、方法、评测与讨论，交换审校后重编中英文 PDF。围绕同位重试的有效历史，正文并列说明三个决定：哪一个逻辑版本仍有读者，能从哪里取得，以及何时能释放备份而物理槽仍遵守 CUDA 次序。三种主要引擎、两个边界实例和辅助验证器的证据范围分别交代。

图 4 直接从 720 条存档输入重建。固定取消策略，逐行恢复与 TideKV（各 180 条指令）的主机就绪 P95 为 196.18 与 174.94 ms。预设 200 ms 下均按时；对同一批响应应用 180 ms 阈值，分别有 50 与 0 条超时。Matrix-Game 同波前、同接受时释放的四条轨迹各三对，完整保护与 TideKV 的吞吐几何均值差 +0.468%，轨迹内配对重复的中央 95% 区间为 +0.426% 至 +0.508%。正文亦列同批共享波前 / 整父状态页池的实测，LingBot 等策略全 K/V 环或独立分页 CoW 的端到端对照仍待实测。此次无新 GPU 测量。

- 本机工作稿位于 `/home/jiu/paper_go/TideKV_paper/`。本机包与 ac6 的 `/home/ubuntu/ftp/TideKV_Manuscript_Revision_3.zip` 逐字节校验一致。包内包括两种语言的 PDF、图集、LaTeX、图源、抽取的配对记录和复算程序。
- 本仓库的 [正文与排版源码](atc2027/) 对应该版；从包中取 `artwork/`，可直接用 `build.sh` 重建。预算与区间的私库复算入口为 [recheck_review_measurements.py](../sources/recheck_review_measurements.py)。
- `TideKV_Manuscript_Revision_3.zip` SHA-256 `8c5354cc9c475ddc1c782423ccde2b566c437d842ac2c17e483ebf9e5b8322c5`
- `TideKV_ATC2027.pdf` SHA-256 `5fe8c76bc55b546dc70670f610c65b839848a5671095c4c2bdb03024bbe5e86c`
- `TideKV_ATC2027_zh.pdf` SHA-256 `519adbbbcafdb6486d2243326b0ddb64388cd35a9834db3ffc7322b2c2fb8a18`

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
