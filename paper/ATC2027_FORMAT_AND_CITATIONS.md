# TideKV 第十二版排版与引文核查

2026 年 12 月 6 日检查双语正文和两份独立图集。正文采用 ACM SIGPLAN 双栏 10 pt、US Letter 和连续页码。ATC 2027 长文限 12 页，参考文献不计入。首页以注册后的论文编号代替作者姓名。[ATC 2027 官方要求](https://atc.sigops.org/2027/call-for-papers/)

| 成品项目 | 英文 | 中文 |
|---|---:|---:|
| 总页数（含文献） | 13 | 11 |
| 参考文献起始页 | 12 | 10 |
| 实际引用的书目条目 | 23 | 23 |
| 有正文引用的图 / 表 | 6 / 7 | 6 / 7 |
| 已解析目标的 PDF 内部跳转 | 59 | 59 |
| PDF 中不同的外部网址 | 25 | 25 |
| 嵌入的字体资源 | 28 / 28 | 39 / 39 |

两版的父子回退示意图均位于第一页。英文图 1–6 分别在第 1、4、5、7、9、10 页，中文在第 1、3、5、6、7、8 页。核对了最终分页、末页双栏、图表锚点、全部实际引用的文献目标、纸幅和连续页码。正文、图集和图注索引按相同顺序使用六幅插图。

书目及其固定版本沿用第六版逐条核过的记录。第十二版核对了图注、正文中的面板引用与编译后的跳转目标，两种语言引用的条目和次序一致。下列链接是核对相应论述时使用的来源。

书目源文件与第九版相同，最终 PDF 的 23 项书目已逐条核对。两种语言的书目使用自然词距和悬挂缩进，长网址可折行。终版编译日志中未检出盒子溢出、未解析引用、缺字或中文字体形状回退。

## 引文修正与选择

- TransKV 在紧凑缓冲区保存待验证的 KV，只将接受的前缀提交到分页缓存。ReplaySSM 以周期性检查点和近期输入表示递归状态，投机回退可以移动缓冲区指针。中英文相关工作已按各自机制修改。[TransKV](https://doi.org/10.36227/techrxiv.177101038.80960856/v1) · [ReplaySSM](https://arxiv.org/abs/2610.13778)
- Matrix-Game 的环形布局同时引用论文与上游写入规划器；第 1 节把父子重试作为本文在此布局上研究的情形。公开版本中的 `plan_kv_write` 函数与回退深度实验记录的源码 SHA-256 一致。FlashDreams 的扩散结束回调及滑窗更新、Transformers 的历史记录与裁剪、Hy-Nomas 的片段撤销也已对照固定版本代码。[Matrix-Game 写入规划器](https://github.com/SkyworkAI/Matrix-Game/blob/5446525c80da2a4a2f87801addbbc7faa8d2486e/Matrix-Game-4/matrix_game/inference/rtx5090/causal_model.py#L22-L90) · [FlashDreams 回调](https://github.com/NVIDIA/flashdreams/blob/57917ebc1910e5388a63a79fbabed423341dd6df/flashdreams/flashdreams/infra/pipeline/base.py#L257-L272)
- LingBot 论文条目指向原文，图 4 的场景图署名另链官方输入及许可。Hy-Nomas 的 38 位作者已按发表顺序收入书目。TensorRT-LLM 与 vLLM 的软件引文固定到支持相应论述的文档版本。[LingBot 论文](https://arxiv.org/abs/2607.07534) · [图 4 原始输入](https://github.com/Robbyant/lingbot-world-v2/tree/1895d300d8ac936401689b26389f51cbd36530eb/examples) · [Hy-Nomas 作者页](https://arxiv.org/abs/2610.36729)
- StreamingLLM 补入 ICLR 正式论文集的页码 21875–21895。Self Forcing 的会方论文集与 DOI 登记给出了不同页码，本文采用 NeurIPS 官方论文集的 167283–167308，两个来源使用同一 DOI。[ICLR 论文集](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html) · [NeurIPS 论文集](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4823f831af67a3ef15e41a85434422a-Abstract-Conference.html) · [DOI 登记记录](https://api.crossref.org/works/10.52202/085713-5576)

当前 PDF 首页使用匿名作者占位。正式评审稿须换成注册后分配的论文编号，在排版源文件中填写注册编号后重建即可。[排版设置](atc2027/layout.tex)
