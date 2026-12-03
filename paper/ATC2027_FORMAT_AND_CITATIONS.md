# TideKV 第六版排版与引文核查

核查日期为 2026 年 12 月 3 日。对象为同包中英文阅读稿及独立图集。两份正文采用 ACM SIGPLAN 双栏 10 pt、US Letter 和连续页码。ATC 2027 长文限 12 页，参考文献不计入限额。[会议格式与匿名要求](https://atc.sigops.org/2027/call-for-papers/)

| 成品项目 | 英文 | 中文 |
|---|---:|---:|
| 总页数（含文献） | 11 | 10 |
| 参考文献起始页 | 11 | 9 |
| 有正文引用的书目条目 | 23 | 23 |
| 有正文引用的图 / 表 | 5 / 7 | 5 / 7 |
| PDF 内部跳转，已解析目标 | 56 | 56 |
| PDF 中不同的外部网址 | 25 | 25 |
| 嵌入的字体资源 | 25 / 25 | 35 / 35 |

逐页核对了图表、图注、页脚和末页分栏。逐一解析 PDF 链接，检查文献、章节和图表锚点可达。另以灰度查看五幅图的中英文排印效果。图 4 各条曲线的线型、图 4b 的点形和图 5b 的填充纹理能区分对应方案。重排中文书目后，把全文抽取结果与未平衡栏底的对照 PDF 比较过，文字字符计数完全一致。

## 引文修正与选择

- TransKV 在紧凑缓冲区保存待验证的 KV，只将接受的前缀提交到分页缓存。ReplaySSM 以周期性检查点和近期输入表示递归状态，投机回退可以移动缓冲区指针。中英文相关工作已按各自机制修改。[TransKV](https://doi.org/10.36227/techrxiv.177101038.80960856/v1) · [ReplaySSM](https://arxiv.org/abs/2610.13778)
- Matrix-Game 的环形布局同时引用论文与上游写入规划器；第 1 节把父子重试作为本文在此布局上研究的情形。公开版本中的 `plan_kv_write` 函数与回退深度实验记录的源码 SHA-256 一致。FlashDreams 的扩散结束回调及滑窗更新、Transformers 的历史记录与裁剪、Hy-Nomas 的片段撤销也已对照固定版本代码。[Matrix-Game 写入规划器](https://github.com/SkyworkAI/Matrix-Game/blob/5446525c80da2a4a2f87801addbbc7faa8d2486e/Matrix-Game-4/matrix_game/inference/rtx5090/causal_model.py#L22-L90) · [FlashDreams 回调](https://github.com/NVIDIA/flashdreams/blob/57917ebc1910e5388a63a79fbabed423341dd6df/flashdreams/flashdreams/infra/pipeline/base.py#L257-L272)
- LingBot 论文条目指向原文，图 4 的场景图署名另链官方输入及许可。Hy-Nomas 的 38 位作者已按发表顺序收入书目。TensorRT-LLM 与 vLLM 的软件引文固定到支持相应论述的文档版本。[LingBot 论文](https://arxiv.org/abs/2607.07534) · [图 4 原始输入](https://github.com/Robbyant/lingbot-world-v2/tree/1895d300d8ac936401689b26389f51cbd36530eb/examples) · [Hy-Nomas 作者页](https://arxiv.org/abs/2610.36729)
- StreamingLLM 补入 ICLR 正式论文集的页码 21875–21895。Self Forcing 的会方论文集与 DOI 登记给出了不同页码，本文采用 NeurIPS 官方论文集的 167283–167308，两个来源使用同一 DOI。[ICLR 论文集](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html) · [NeurIPS 论文集](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4823f831af67a3ef15e41a85434422a-Abstract-Conference.html) · [DOI 登记记录](https://api.crossref.org/works/10.52202/085713-5576)

当前 PDF 首页使用匿名作者占位。正式评审稿须换成注册后分配的论文编号，填入位置见[版式设置](atc2027/layout.tex)。
