"""Localize text only; reuse the frozen English figure code and numerical inputs."""
import importlib.util
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EN=ROOT.parent/'submission'
spec=importlib.util.spec_from_file_location('english_figures',EN/'scripts/plot_figures.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager

# Use an installed TrueType Chinese face: Matplotlib 3.6 mislabels CFF fonts
# embedded as Type42. XeLaTeX independently uses Noto Serif for the prose.
font_manager.findfont('WenQuanYi Zen Hei',fallback_to_default=False)
base.OUT=ROOT/'figures'
base.OUT.mkdir(exist_ok=True)
base.plt.rcParams.update({'font.family':['WenQuanYi Zen Hei','DejaVu Sans'],
                         'svg.hashsalt':'TideKV-Chinese-reading-88'})
TRANSLATIONS={
 'a  Retain a live historical view':'a  保留活跃历史视图',
 'b  Borrow an existing ring copy':'b  借用已有环形副本',
 'c  Omit a dead restore copy':'c  省略失活恢复副本',
 'old $v_0$':'旧 $v_0$','new $v_1$':'新 $v_1$','overwrite':'覆盖',
 'save $v_0$':'保存 $v_0$','late read':'延期读取',
 'Still read → keep a valid version':'仍会读取 → 保留有效版本',
 'prior tail':'前一尾块','ring copy':'环形副本','native move':'原生搬移',
 'restore tail':'恢复尾块','old ring value':'环中旧值',
 'Restore the borrowed value first':'先恢复借用的值',
 'retry write':'重试写入','next read':'后续读取','happens before':'先于',
 'old backup':'旧备份','No old-value read → no backup':'无旧值读取 → 无需备份',
 'd  Acceptance and retirement are different boundaries':'d  接受与退休是不同边界',
 'retry protection':'重试保护','slot ownership':'槽所有权',
 'accepted: release dead log':'接受：释放失活日志','retire':'退休',
 'background accesses may still run':'后台访问可能仍未完成',
 'Default\n(M78)':'默认\n(M78)','Strong ordinary\n(M81)':'强普通\n(M81)',
 'Protected\n(M81)':'保护参考\n(M81)','Pure wavefront\n(M81)':'纯波前\n(M81)',
 'TideKV service FPS change (%)':'TideKV 服务 FPS 变化（%）',
 'a  Complete-service gains':'a  完整服务收益','b  Net protection cost':'b  净保护成本',
 '○ technical pair    ◆ geometric mean; line = observed range':'○ 技术配对  ◆ 几何平均；线段为观察范围',
 'Protected':'保护参考','Strong ordinary':'强普通','Pure wavefront':'纯波前',
 'Net protection time\n(ms / four-frame block)':'净保护耗时\n（ms / 四帧块）',
 'Full-path mean difference from pure wavefront (M81)':'相对纯波前的完整路径平均差（M81）',
 'Codec log':'编解码日志','Private KV':'私有 KV',
 'Private recovery log (MiB)':'私有恢复日志（MiB）',
 'a  Eliminate dead backups':'a  消除失活备份','88.02% smaller':'减少 88.02%',
 'Atomic':'原子','Same-visibility\nreference':'同可见性\n参考',
 'TideKV\nprogressive':'TideKV\n渐进',
 'Separate high-water marks (MiB)':'各自独立高水位（MiB）',
 'b  Release consumed versions':'b  释放已消费版本',
 'Bars: owned state     ◇: scratch (not additive)':'柱：私有持有  ◇：临时空间（不可相加）',
 'Same visibility: −17.92% owned':'同可见性：私有持有 −17.92%',
 'Same-visibility reference':'同可见性参考','TideKV progressive':'TideKV 渐进',
 'a  Trajectory 466':'a  轨迹 466','b  Trajectory 467':'b  轨迹 467',
 'Complete service FPS →':'完整服务 FPS →','Better cadence ↓':'节奏更平稳 ↓',
 'Host output-gap P95 (ms)':'主机出块间隔 P95（ms）',
 'Shape: method. Filled / hollow: repeats 1 / 2. Arrows pair ordinary → progressive.':'形状：方法；实心 / 空心：重复 1 / 2；箭头：普通 → 渐进。',
 'Host service FPS':'主机服务 FPS','native target':'原生目标',
 'a  Service rate and native target':'a  服务速率与原生目标',
 'Software callback-gap P95 (ms)':'软件回调间隔 P95（ms）',
 'b  Software callback gaps':'b  软件回调间隔',
 'Two actual-path visits per arm: ● visit 1; ■ visit 2. Descriptive, unpaired trajectories; software callbacks ≠ display FPS.':'每组两次实际访问：● 第 1 次；■ 第 2 次。非配对描述；软件回调率 ≠ 显示 FPS。',
}
used=set()
original_save=base.save

def localized_save(fig,name):
    # Tick Text is regenerated at draw time; translate its formatter as well.
    for ax in fig.axes:
        for axis in (ax.xaxis,ax.yaxis):
            formatter=axis.get_major_formatter()
            def translate_tick(value,position,original=formatter):
                label=original(value,position)
                if label in TRANSLATIONS:used.add(label)
                return TRANSLATIONS.get(label,label)
            # Numeric ScalarFormatter state must stay under Matplotlib control.
            if any(t.get_text() in TRANSLATIONS for t in axis.get_ticklabels()):
                axis.set_major_formatter(FuncFormatter(translate_tick))
    if name=='fig02_performance_attribution':
        for ax in fig.axes:
            for text in ax.texts:
                if text.get_position()[1]==-.34:
                    text.set_y(-.46)
    for text in fig.findobj(Text):
        old=text.get_text()
        new=TRANSLATIONS.get(old,old)
        if old in TRANSLATIONS:used.add(old)
        if re.fullmatch(r'\d+\.\d+% removed',old):new='消除 '+old.split()[0]
        text.set_text(new)
        if re.search('[\u4e00-\u9fff]',new):
            text.set_fontfamily(['WenQuanYi Zen Hei','DejaVu Sans'])
            text.set_fontsize(max(text.get_fontsize(),8))
    original_save(fig,name)

base.save=localized_save
base.main()
(ROOT/'data/figure_translation.json').write_text(json.dumps(dict(
    mapped_labels=len(used),unmatched_labels=sorted(set(TRANSLATIONS)-used),
    numerical_source='../submission/data/derived.json',
    geometry_and_observations='Numerical geometry and observations unchanged; labels, fonts, and annotation spacing localized.'),ensure_ascii=False,indent=2)+'\n')
