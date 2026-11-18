TideKV 中文导师汇报

TideKV_Research_Report_zh.pdf 共十页。第一页区分官方默认、本项目实现的优化对照和外部论文算法的独立适配。第十页列出同一张 RTX 5080 上六种配置的正式计时，分别给出全段吞吐、稳态吞吐、稳态分配峰值和恢复私有存储。

重建时在仓库根目录运行
    python3 paper/advisor92/scripts/export_data.py
    python3 paper/advisor92/scripts/export_external.py
随后在 paper/advisor92 下运行
    python3 scripts/plot_report.py
    xelatex -interaction=nonstopmode -halt-on-error -jobname=TideKV_Research_Report_zh main.tex
    xelatex -interaction=nonstopmode -halt-on-error -jobname=TideKV_Research_Report_zh main.tex
    python3 scripts/verify_report.py

工具包括 Python 3、NumPy、Matplotlib、XeLaTeX/ctex、TeX Gyre、Noto CJK 和 WenQuanYi Zen Hei。五幅图的矢量文件均已保存。

data/provenance.json 记录历史实验来源。data/external_provenance.json 保存外部方法计时的原始记录哈希和逐行数值。相同配置三次技术重复用于配对比较。论文所述历史长度下的固定抽帧与回退正确性对应 r60_visual 和 r61_analysis；新配置没有新增人工评分。未向本目录移动模型、原张量或视频。
