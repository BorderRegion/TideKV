# Nature 风格 matplotlib 辅助：样式、调色板、栏宽、面板字母、注释、保存
# 用法：
#   import sys; sys.path.insert(0, '/home/jiu/skills/nature-paper-figures/scripts')
#   from nature_style import *
#   use_style()
#   fig = new_figure('2col', height_mm=70)
# 所有尺寸按最终印刷尺寸设计，不要画大了再缩小。
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from cycler import cycler

MM = 1 / 25.4
WIDTH_MM = {'1col': 89, '2col': 183}  # Nature 栏宽；其他期刊以作者须知为准
MAX_HEIGHT_MM = 247

C = {
    'ink': '#222222', 'grey_dark': '#6B6B6B', 'grey_mid': '#8C8C8C', 'grey': '#B0B0B0', 'grey_light': '#E3E3E3',
    'accent': '#B5251B', 'blue': '#2E6DA4', 'teal': '#2A9D8F', 'gold': '#E0A030', 'purple': '#7B5EA7',
}
# grey_dark 只用于文字与标注，不用作数据色；数据里的灰用 grey_mid（最强基线）与 grey（其余）
CATEGORICAL = [C['blue'], C['teal'], C['gold'], C['purple'], C['grey_mid']]
OKABE_ITO = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7']


def luma(color):
    # 灰度亮度（0-255），与 PIL 灰度转换同一公式
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b


def check_palette(pairs=(('accent', 'grey'), ('accent', 'grey_mid')), min_gap=40):
    # 同图并排的两种数据色，转灰度后亮度差应不小于 min_gap，否则必须加第二通道
    bad = []
    for a, b in pairs:
        gap = abs(luma(C[a]) - luma(C[b]))
        if gap < min_gap:
            bad.append((a, b, gap))
            print('WARN grayscale gap %s vs %s = %.0f (< %d): add marker, linestyle or direct label' % (a, b, gap, min_gap))
    return bad


def _font_stack(cjk):
    have = {f.name for f in font_manager.fontManager.ttflist}
    stack = [n for n in ('Arial', 'Helvetica', 'Liberation Sans') if n in have][:1]
    if cjk:
        stack += [n for n in ('Noto Sans CJK SC', 'Noto Sans SC', 'Source Han Sans SC') if n in have][:1]
    return stack + ['DejaVu Sans']


def use_style(cjk=False, base_size=6):
    # 字号 5-7 pt；PDF 嵌入 TrueType（fonttype 42），文字在 Illustrator 里可编辑
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': _font_stack(cjk),
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'font.size': base_size, 'axes.labelsize': base_size, 'axes.titlesize': base_size,
        'xtick.labelsize': base_size - 0.5, 'ytick.labelsize': base_size - 0.5,
        'legend.fontsize': base_size - 0.5,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2,
        'lines.linewidth': 1.0, 'lines.markersize': 3, 'patch.linewidth': 0.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
        'axes.edgecolor': C['ink'], 'axes.labelcolor': C['ink'], 'text.color': C['ink'],
        'xtick.color': C['ink'], 'ytick.color': C['ink'],
        'axes.prop_cycle': cycler(color=CATEGORICAL),
        'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.borderaxespad': 0.2,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'figure.dpi': 150, 'savefig.dpi': 300, 'mathtext.default': 'regular',
    })


def new_figure(width='2col', height_mm=70, **kw):
    # width: '1col' | '2col' | 毫米数；不使用 bbox_inches='tight'，以保证导出尺寸精确
    w = WIDTH_MM.get(width, width)
    if height_mm > MAX_HEIGHT_MM:
        raise ValueError('height exceeds %d mm' % MAX_HEIGHT_MM)
    return plt.figure(figsize=(w * MM, height_mm * MM), **kw)


def panel_label(ax, letter, x=-20, y=3, size=8):
    # 小写粗体面板字母，位于坐标轴左上角外侧；x、y 为点（pt）偏移，全图保持一致
    ax.annotate(letter, xy=(0, 1), xycoords='axes fraction', xytext=(x, y),
                textcoords='offset points', fontsize=size, fontweight='bold',
                va='bottom', ha='left', annotation_clip=False)


def label_panels(axes, letters='abcdefghij', **kw):
    for ax, ch in zip(axes, letters):
        panel_label(ax, ch, **kw)


def callout(ax, text, xy, xytext, color=None, size=5.5, **kw):
    # 一处短注释加细箭头，指出关键现象；每张图不超过 2 处
    color = color or C['accent']
    opts = {'ha': 'left', 'va': 'center'}
    opts.update(kw)
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=size, color=color,
                arrowprops=dict(arrowstyle='-|>', lw=0.6, color=color, shrinkA=1,
                                shrinkB=1, mutation_scale=5), **opts)


def reference_line(ax, y, label=None, color=None):
    # 基线、随机水平、理论极限等参照物，用细虚线
    color = color or C['grey_dark']
    ax.axhline(y, ls='--', lw=0.5, color=color, zorder=1)
    if label:
        ax.text(1.0, y, label, transform=ax.get_yaxis_transform(), ha='right',
                va='bottom', fontsize=5, color=color)


def ci95(values, n_boot=2000, seed=0):
    # 均值的 bootstrap 95% 置信区间，仅依赖 numpy
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    if len(v) == 1:
        return (v[0], v[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (n_boot, len(v))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (lo, hi)


def dot_interval(ax, x, values, color, width=0.28, alpha=0.55, seed=0, lw=1.0):
    # 原始数据点（带抖动）叠加均值与 95% CI；样本不多时用它代替只有误差棒的条形图
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    ax.scatter(x + rng.uniform(-width, width, len(v)), v, s=4, color=color,
               alpha=alpha, linewidths=0, zorder=2, clip_on=False)
    mean = float(np.nanmean(v))
    lo, hi = ci95(v)
    ax.plot([x, x], [lo, hi], color=color, lw=lw, solid_capstyle='butt', zorder=3)
    ax.plot([x - width * 0.9, x + width * 0.9], [mean, mean], color=color, lw=lw * 1.4, zorder=4)
    return mean, lo, hi


def save(fig, stem, outdir='.', png=True):
    # 导出矢量 PDF，并可选导出 300 dpi PNG 预览
    os.makedirs(outdir, exist_ok=True)
    paths = [os.path.join(outdir, stem + '.pdf')]
    fig.savefig(paths[0])
    if png:
        paths.append(os.path.join(outdir, stem + '.png'))
        fig.savefig(paths[1], dpi=300)
    w, h = fig.get_size_inches() * 25.4
    print(f'saved {stem}: {w:.0f} x {h:.0f} mm')
    return paths
