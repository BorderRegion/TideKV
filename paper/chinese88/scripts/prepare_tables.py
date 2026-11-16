"""Translate table headings/arm names while retaining all computed numbers."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=(ROOT.parent/'submission/data/service_table.tex').read_text()
for en,zh in [('Study','批次'),('Arm','方法'),('Log (MiB)','日志（MiB）'),
              ('Native default','原生默认'),('Strong ordinary','强普通'),
              ('Pure wavefront','纯波前'),('Protected','保护参考')]:
    source=source.replace(en,zh)
(ROOT/'data/service_table_zh.tex').write_text(source)
