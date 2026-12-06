"""Generate one-column vector ECDF panels from the two paired LingBot experiments."""
import csv
import json
import math
from pathlib import Path

here=Path(__file__).resolve().parent
old=json.loads((here/"evidence/TideKV_Grid97/compact_rows.json").read_text())
new=list(csv.DictReader((here/"evidence/TideKV_LingBot_Paged_105/inputs.csv").open()))
arms=[[[v for r in old if r["arm"]==arm for v in r["latency_ms"]] for arm in ("row","tide")],
      [[float(r["latency_ms"]) for r in new if r["arm"]==arm] for arm in ("paged","tide")]]
assert all(len(values)==180 for pair in arms for values in pair)
left=10*math.floor(min(min(v) for p in arms for v in p)/10)
right=10*math.ceil(max(max(v) for p in arms for v in p)/10)
blocks=[]
for i,pair in enumerate(arms):
    baseline=r"\Lang{Row undo}{逐行恢复}" if i==0 else r"\Lang{Paged CoW}{分页写时复制}"
    title='a' if i==0 else 'b'
    start=r"""\begin{tikzpicture}
\begin{axis}[width=.98\linewidth,height=33mm,xmin=LEFT,xmax=RIGHT,ymin=0,ymax=1.04,
 axis lines=left,axis line style={slate!65},tick style={slate!65},
 tick label style={font=\sffamily\scriptsize},label style={font=\sffamily\scriptsize},
 ytick={0,0.5,0.95},yticklabels={0,.5,.95},xtick distance=25,
 every axis plot/.append style={no marks},ylabel={\Lang{Fraction ready}{就绪比例}},
 legend style={draw=none,fill=white,font=\sffamily\scriptsize,at={(0.97,0.05)},anchor=south east,inner sep=1.3pt},
 legend cell align=left,EXTRA]
\node[anchor=north west,font=\sffamily\bfseries\footnotesize] at (rel axis cs:0.02,.99) {TITLE};
""".replace('LEFT',str(left)).replace('RIGHT',str(right)).replace('TITLE',title)
    extra=r'xlabel={\Lang{Command latency (ms)}{指令响应延迟（ms）}}' if i else 'xticklabel=\\empty'
    blocks.append(start.replace('EXTRA',extra))
    for j,values in enumerate(pair):
        v=sorted(values);q=.95*(len(v)-1);p95=v[int(q)]+(v[math.ceil(q)]-v[int(q)])*(q-int(q))
        style="color=tideRed,line width=1.0pt" if j else "color=slate,densely dashed,line width=.85pt"
        coords=[(left,0)]+[(t,(n+1)/len(v)) for n,t in enumerate(v)]+[(right,1)]
        blocks.append(r'\addplot[const plot,'+style+'] coordinates {'+' '.join(f'({x:.4f},{y:.5f})' for x,y in coords)+'};')
        blocks.append(r'\addlegendentry{'+('TideKV' if j else baseline)+'}')
        blocks.append(r'\addplot[forget plot,only marks,mark='+('diamond*' if j else 'o')+',mark size=1.8pt,'+style+f'] coordinates {{({p95:.4f},.95)}};')
    blocks.append(r'\end{axis}\end{tikzpicture}\par')
(here.parent/'latency-curves.tex').write_text('\n'.join(blocks)+'\n')
