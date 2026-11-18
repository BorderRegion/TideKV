TideKV 中文导师汇报

TideKV_Research_Report_zh.pdf 共七页。第一页列出核心测量及各自的对照。第二、三页解释被覆盖的历史、环形副本、同位置重试和槽位回收，第四页列出外部投机算法的六组计时。第五至七页分别报告 Matrix 吞吐、Waypoint 出块间隔和真实输入到达后的取消。页眉日期按作者指定为 2026 年 11 月 17 日。

重建时在仓库根目录运行
    python3 paper/advisor92/scripts/export_data.py
    python3 paper/advisor92/scripts/export_external.py
随后在 paper/advisor92 下运行
    python3 scripts/plot_report.py
    xelatex -interaction=nonstopmode -halt-on-error -jobname=TideKV_Research_Report_zh main.tex
    xelatex -interaction=nonstopmode -halt-on-error -jobname=TideKV_Research_Report_zh main.tex
    python3 scripts/verify_report.py

工具包括 Python 3、NumPy、Matplotlib、XeLaTeX/ctex、TeX Gyre、Noto CJK 和 WenQuanYi Zen Hei。文中四幅科研图以矢量 PDF 嵌入。

data/provenance.json 记录历史实验来源。data/external_provenance.json 保存外部方法计时的原始记录哈希和逐行数值。相同配置三次技术重复用于配对比较。论文所述历史长度下的固定抽帧与回退正确性对应 r60_visual 和 r61_analysis；新配置没有新增人工评分。未向本目录移动模型、原张量或视频。

机制核对采用已交付的 TideKV_Writing_Materials_90.zip，其中的 01_ideas/idea_and_evolution_notes.txt 与 01_ideas/existing_method_contracts80.txt 描述方法，当前的回退范围与外部适配实测参见 evidence/TideKV_Contribution_91_review.txt、evidence/TideKV_External_95_r61_analysis.json 和 r62_analysis.json。
