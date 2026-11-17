TideKV 中文导师汇报

目标：10页以内的连贯结果/机制报告；正文不显示实验内部编号。
主文件：TideKV_Research_Report_zh.pdf
来源：data/provenance.json。原始实验、稿件和质量标签均保持不变。

重建（在拥有字体与工具的主机运行）：
1. 在完整小型研究仓库运行 python3 paper/advisor92/scripts/export_data.py
2. 在此目录运行 python3 scripts/plot_report.py
3. xelatex -interaction=nonstopmode -halt-on-error -jobname=TideKV_Research_Report_zh main.tex（两次）

依赖：Python3、NumPy、Matplotlib；XeLaTeX/ctex；TeX Gyre、Noto CJK、WenQuanYi Zen Hei。
图为矢量PDF/SVG，技术重复点不伪装成独立样本或置信区间。
源码独立于之前投稿稿件与中文译本，未覆盖它们。
本次修订突出同输出尾间隔、跨后端附加保护成本、96次实际取消与已有闭环；复核和重绘使用冻结证据。
大模型、视频、张量不进入此目录，也不为报告重新传输。
