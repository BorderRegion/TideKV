#!/usr/bin/env python3
# Figure 5 - release follows the last possible reader.
# Rebuild:  python3 fig5.py   (writes ../fig5_en.pdf and ../fig5_zh.pdf)
# Needs pycairo plus the fonts Liberation Sans and Noto Sans CJK SC (SC face of the .ttc).
# Reads only ../assets/fig5_data.json, which fig5_extract.py derives from evidence/.
import json
import math
from pathlib import Path

import cairo

HERE = Path(__file__).resolve().parent
PLATES = HERE.parent
ASSETS = PLATES / 'assets'

W, H = 504.0, 231.0  # two-column width in pt, drawn 1:1
SZ = {'label': 7.0, 'small': 6.5, 'letter': 9.0}
LW = {'hair': 0.4, 'normal': 0.8, 'strong': 1.4}
LATIN, CJK = 'Liberation Sans', 'Noto Sans CJK SC'

# shared palette (opening/direction.json), copied so this file stands alone
C = {
    'ink': '#1E2B35', 'tide': '#0F7C8A', 'baseline': '#C4563A', 'muted': '#8793A0',
    'paper': '#FFFFFF', 'hair': '#D5DADF', 'tide_tint': '#CBE6EA',
    'baseline_tint': '#F3D6CD', 'muted_tint': '#E7EAEE',
}


def rgb(name, a=1.0):
    h = C.get(name, name).lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


# ---- text: Latin runs in Liberation Sans, CJK runs in Noto Sans CJK SC ----
def is_cjk(ch):
    o = ord(ch)
    return 0x2E80 <= o <= 0x9FFF or 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF


def split_runs(s):
    runs = []
    for ch in s:
        k = is_cjk(ch) if ch != ' ' else (runs[-1][1] if runs else False)
        if runs and runs[-1][1] == k:
            runs[-1][0] += ch
        else:
            runs.append([ch, k])
    return runs


def set_font(c, cjk, size, bold=False, italic=False):
    slant = cairo.FONT_SLANT_ITALIC if italic and not cjk else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    c.select_font_face(CJK if cjk else LATIN, slant, weight)
    c.set_font_size(size)


def text_w(c, s, size=SZ['label'], bold=False, italic=False):
    w = 0.0
    for t, k in split_runs(s):
        set_font(c, k, size, bold, italic)
        w += c.text_extents(t).x_advance
    return w


def text(c, x, y, s, size=SZ['label'], color='ink', bold=False, anchor='l', italic=False):
    # baseline at y; anchor l/m/r says where x sits on the string. Returns the advance width.
    w = text_w(c, s, size, bold, italic)
    x0 = x - (w if anchor == 'r' else w / 2 if anchor == 'm' else 0)
    c.set_source_rgba(*rgb(color))
    for t, k in split_runs(s):
        set_font(c, k, size, bold, italic)
        c.move_to(x0, y)
        c.show_text(t)
        x0 += c.text_extents(t).x_advance
    return w


def rich(c, x, y, parts, size=SZ['label'], anchor='l'):
    # parts: [(string, colour, bold), ...] set as one line
    w = sum(text_w(c, s, size, b) for s, _, b in parts)
    x += -w if anchor == 'r' else -w / 2 if anchor == 'm' else 0
    for s, col, b in parts:
        x += text(c, x, y, s, size, col, b)
    return w


# ---- graphic primitives ----
def line(c, x1, y1, x2, y2, color='ink', lw=LW['normal'], dash=None):
    c.set_source_rgba(*rgb(color))
    c.set_line_width(lw)
    c.set_dash(dash or [])
    c.move_to(x1, y1)
    c.line_to(x2, y2)
    c.stroke()
    c.set_dash([])


def rrect(c, x, y, w, h, r=1.5):
    r = min(r, w / 2, h / 2)
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    c.close_path()


def box(c, x, y, w, h, fill=None, stroke=None, lw=LW['normal'], r=1.5, dash=None):
    rrect(c, x, y, w, h, r)
    if fill:
        c.set_source_rgba(*rgb(fill))
        c.fill_preserve() if stroke else c.fill()
    if stroke:
        c.set_source_rgba(*rgb(stroke))
        c.set_line_width(lw)
        c.set_dash(dash or [])
        c.stroke()
        c.set_dash([])


def marker(c, kind, x, y, r, color='ink'):
    c.set_source_rgba(*rgb(color))
    if kind == 'diamond':
        c.move_to(x, y - r)
        c.line_to(x + r, y)
        c.line_to(x, y + r)
        c.line_to(x - r, y)
        c.close_path()
    elif kind == 'square':
        c.rectangle(x - 0.8 * r, y - 0.8 * r, 1.6 * r, 1.6 * r)
    else:
        c.new_sub_path()
        c.arc(x, y, r, 0, 2 * math.pi)
    c.fill()


def panel_a(c, lang, data):
    tr = lambda en, zh: zh if lang == 'zh' else en
    text(c,3,14,'a',12,bold=True)
    text(c,17,14,tr('Matrix-Game: the log and the GPU slot','Matrix-Game：日志与 GPU 槽'),9.4,bold=True)
    text(c,3,31,tr('One candidate, four ordered events','一个候选的四个连续事件'),7.0,'muted')
    xs=[72,116,164,216]
    for x, first, second in zip(xs,
          [tr('Capture','保存'),tr('Accept','接受'),tr('Start','启动'),tr('Writer','写入')],
          ['n','n','n + 1',tr('done','完毕')]):
        text(c,x,46,first,7.1,'ink',False,'m')
        text(c,x,56,second,7.1,'ink',False,'m')
        line(c,x,61,x,147,'hair',.65,[1.6,2])
    labels=[tr('Hold log','晚释日志'), 'TideKV',tr('GPU slot','GPU 槽')]
    for y, label in zip([74,104,136],labels):
        text(c,3,y+2,label,7.5,bold=True)
    def duration(x, right, y, label, early):
        box(c,x,y-5,right-x,10,'tide' if early else 'paper','ink',.65,0)
        text(c,(x+right)/2,y+2.4,label,7,'paper' if early else 'ink',True,'m')
    duration(xs[0],xs[3],70,'n',False)
    duration(xs[2],238,82,'n + 1',False)
    duration(xs[0],xs[1],102,'n',True)
    duration(xs[2],238,102,'n + 1',True)
    line(c,xs[0],134,xs[3],134,'ink',2.4)
    line(c,xs[3],134,238,134,'muted',.65,[2,2])
    marker(c,'square',xs[3],134,2.4)
    text(c,145,146,tr('Background writer in flight','后台写者仍在使用'),6.7,'ink',False,'m')
    line(c,3,158,238,158,'hair',.6)
    text(c,3,175,tr('Peak live log (MiB)','同时存活的日志峰值（MiB）'),8,'ink',True)
    late=data['matrix']['late_peak_log_mib']; early=data['matrix']['early_peak_log_mib']
    for y,label,value in [(192,tr('At slot reuse','槽位可重用时释放'),late),(212,tr('At acceptance','接受时释放'),early)]:
        text(c,3,y+2,label,7.0)
        width=value/late*111
        box(c,90,y-4,width,7,'paper' if value==late else 'tide','ink',.65,0)
        text(c,95+width,y+2.1,f'{value:.2f}',7.5,'ink',True)
    text(c,3,229,tr('Eight paired runs; identical writer fence.','八对运行共用相同的写入栅栏。'),6.8,'muted')


def panel_b(c, lang, data):
    tr = lambda en, zh: zh if lang == 'zh' else en
    text(c,252,14,'b',12,bold=True)
    text(c,266,14,tr('Waypoint: the next layer to read an old row','Waypoint：哪些旧行还有读者'),9.4,bold=True)
    text(c,252,31,tr('Parent 160 · retained old rows (MiB)','父块 160 · 仍保留的旧行（MiB）'),7.0,'muted')
    w=data['waypoint']
    ybase=125; scale=1.76
    for val in (0,12,24,36):
        y=ybase-scale*val
        text(c,269,y+2.2,str(val),6.8,'muted',False,'r')
        line(c,274,y,494,y,'hair',.48)
    xs=[297,353,409,465]
    for x,frame,n,used in zip(xs,w['frames'],w['peak_old'],w['consumed']):
        now=used*w['mib_per_cell']; later=(n-used)*w['mib_per_cell']
        if now:box(c,x-10,ybase-scale*now,20,scale*now,'tide','ink',.55,0)
        if later:
            bottom=ybase-scale*now; top=bottom-scale*later
            box(c,x-10,top,20,bottom-top,'paper','ink',.55,0)
            c.save();c.rectangle(x-10,top,20,bottom-top);c.clip()
            for dy in range(-24,round(bottom-top)+5,4):
                line(c,x-11,top+dy,x+11,top+dy+22,'muted',.52)
            c.restore()
        text(c,x,ybase-scale*(now+later)-4,str(now+later),7.2,'ink',True,'m')
        text(c,x,138,str(frame),7.1,'ink',False,'m')
    box(c,269,148,9,6,'tide','ink',.5,0)
    text(c,282,154,tr('Read in this group','本组读取'),6.9)
    box(c,374,148,9,6,'paper','ink',.5,0)
    for dx in (1,4):line(c,374+dx,149,378+dx,153,'muted',.6)
    text(c,388,154,tr('Read by a later group','后续组读取'),6.9)
    line(c,252,160,500,160,'hair',.6)
    text(c,252,174,tr('Run-level peak (MiB)','整段峰值（MiB）'),7.6,'ink',True)
    text(c,439,174,tr('Advance','预先计算'),7,'muted',False,'r')
    text(c,499,174,'TideKV',7,'ink',True,'r')
    for i,(label,key) in enumerate([(tr('Task-owned','任务私有'),'task_peak_mib'),(tr('Workspace','临时工作区'),'workspace_peak_mib'),(tr('Allocator: allocated','分配器已分配'),'torch_peak_mib')]):
        y=189+i*14
        text(c,252,y,label,7.2)
        for xa,arm in [(439,'early'),(499,'tide')]:
            text(c,xa,y,f"{data['trace'][key][arm]:,.2f}",7.4,'ink',False,'r')
    text(c,252,229,tr('Separate peaks over two 243-block continuations.','两条各 243 块的完整轨迹，各项峰值分别测量。'),6.7,'muted')

def draw(lang, path):
    surf = cairo.PDFSurface(str(path), W, H)
    try:
        surf.set_metadata(cairo.PDF_METADATA_TITLE, 'Figure 5 (' + lang + ')')
    except AttributeError:
        pass
    c = cairo.Context(surf)
    c.set_source_rgba(*rgb('paper'))
    c.paint()
    D = json.loads((ASSETS / 'fig5_data.json').read_text())
    line(c,246,5,246,230,'hair',.5)
    panel_a(c, lang, D)
    panel_b(c, lang, D)
    surf.finish()


if __name__ == '__main__':
    for lang in ('en', 'zh'):
        draw(lang, PLATES / ('fig5_' + lang + '.pdf'))
