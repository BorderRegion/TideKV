"""Vector drawing primitives in PDF points at manuscript size."""
import math
from pathlib import Path
from nature_style import C as PALETTE

import cairo

HERE = Path(__file__).resolve().parent
PLATES = HERE.parent
ASSETS = PLATES / 'assets'

SZ = {'label': 7.0, 'small': 6.5, 'letter': 9.0}
LW = {'hair': 0.4, 'normal': 0.8, 'strong': 1.4}
LATIN, CJK = 'Liberation Sans', 'Noto Sans CJK SC'

# Match the quantitative plates. Labels and shapes carry the same information in grayscale.
C = {
    'ink': PALETTE['ink'], 'tide': PALETTE['accent'], 'baseline': PALETTE['grey_mid'],
    'muted': PALETTE['grey_dark'], 'paper': '#FFFFFF', 'hair': PALETTE['grey_light'],
    'tide_tint': '#F5E2DF', 'baseline_tint': '#E5E5E5', 'muted_tint': '#F4F4F4',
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



def canvas(filename, width, height):
    surf = cairo.PDFSurface(str(PLATES / filename), width, height)
    surf.set_metadata(cairo.PDF_METADATA_CREATE_DATE, '2026-12-06T00:00:00Z')
    ctx = cairo.Context(surf)
    opts = cairo.FontOptions()
    opts.set_hint_metrics(cairo.HINT_METRICS_OFF)
    ctx.set_font_options(opts)
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    return surf, ctx


def arrow(ctx, x1, y1, x2, y2, color='ink', lw=0.85, dash=None):
    angle = math.atan2(y2-y1, x2-x1)
    ctx.save()
    ctx.translate(x2,y2)
    ctx.rotate(angle)
    ctx.move_to(0,0)
    ctx.line_to(-3.4,-1.5)
    ctx.line_to(-3.4,1.5)
    ctx.close_path()
    ctx.set_source_rgba(*rgb(color))
    ctx.fill()
    ctx.restore()
    line(ctx,x1,y1,x2-2.6*math.cos(angle),y2-2.6*math.sin(angle),color,lw,dash)


def heading(ctx,x,y,letter,label):
    text(ctx,x,y,letter,9.2,bold=True)
    text(ctx,x+12,y,label,8.4,bold=True)
