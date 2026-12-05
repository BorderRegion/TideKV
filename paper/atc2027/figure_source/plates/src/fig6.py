"""Paired LingBot cancellation savings, from the event tables in the reading package."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import cairo
from fig5 import line, rgb, text

PLATES = Path(__file__).resolve().parents[1]
EVIDENCE = PLATES.parent / 'evidence'
W, H = 504, 151


def records(path):
    with (EVIDENCE / path).open() as f:
        return list(csv.DictReader(f))


def observations():
    events = records('TideKV_LingBot_Retry_102/events.csv')
    host = {(r['round'], r['index'], r['arm']): float(r['host_ms']) for r in events}
    replay = defaultdict(list)
    by_kind = defaultdict(list)
    for r in events:
        if r['arm'] == 'tide':
            j, i = r['round'], r['index']
            t = host[j, i, 'tide']
            replay[int(i)].append(host[j, i, 'roll_copy'] - t)
            by_kind[r['refresh']].append(host[j, i, 'row'] - t)
    matched = records('TideKV_Grid97/matched_cancellations.csv')
    predictions, measured = defaultdict(list), defaultdict(list)
    for r in matched:
        scene = r['scene']
        if scene in ('01', '02'):
            predictions[scene].append(mean(by_kind[r['refresh']]))
            measured[scene].append(float(r['row_replacement_ms']) - float(r['tide_replacement_ms']))
    assert [len(replay[i]) for i in (26, 29, 32, 35)] == [5]*4
    assert [len(measured[i]) for i in ('01', '02')] == [32, 19]
    return replay, predictions, measured


def dot(c, x, y, r=1.6):
    c.set_source_rgba(*rgb('tide'))
    c.new_path()
    c.arc(x, y, r, 0, 2*math.pi)
    c.fill()


def diamond(c, x, y, r=3):
    c.move_to(x, y-r)
    for a,b in [(x+r,y),(x,y+r),(x-r,y)]:
        c.line_to(a,b)
    c.close_path()
    c.set_source_rgba(*rgb('paper'))
    c.fill_preserve()
    c.set_source_rgba(*rgb('baseline'))
    c.set_line_width(1.3)
    c.stroke()


def point_rows(c, xs, y):
    # Preserve each observed x coordinate. Vertical offsets separate close marks.
    placed = []
    for x in sorted(xs):
        for off in [0,-3.4,3.4,-6.8,6.8,-10.2,10.2,-13.6,13.6]:
            if all((x-a)**2 + (off-b)**2 >= 3.32**2 for a,b in placed):
                placed.append((x,off))
                dot(c,x,y+off)
                break
        else:
            raise ValueError('Insufficient space for this row')


def draw(lang):
    cn = lang == 'zh'
    surface = cairo.PDFSurface(str(PLATES / f'fig6_{lang}.pdf'), W, H)
    surface.set_metadata(cairo.PDF_METADATA_CREATE_DATE, '2026-12-05T00:00:00Z')
    c = cairo.Context(surface)
    c.set_source_rgba(*rgb('paper')); c.paint()
    replay, predicted, measured = observations()
    text(c, 2, 11, 'a', 10, bold=True)
    text(c, 14, 11, '复用一行备份能省多久' if cn else 'Time saved by reusing one row', 9, bold=True)
    text(c, 252, 11, 'b', 10, bold=True)
    text(c, 265, 11, '固定回放能否解释另外两个场景' if cn else 'From fixed replay to the other scenes', 9, bold=True)
    text(c, 2, 26, '相同窗口位置，复制旧行与复用旧行配对' if cn else 'Window stays in place in both implementations', 7.1, 'ink')
    text(c, 252, 26, '同一取消事件，逐行恢复与 TideKV 配对' if cn else 'Matched cancellations, row undo versus TideKV', 7.1, 'ink')
    line(c,243,2,243,143,'hair',0.55)
    ax=lambda ms: 70 + (ms+.2)*134
    bx=lambda ms: 313 + (ms-22.6)*98
    for t in (0,.25,.5,.75,1):
        x=ax(t);line(c,x,34,x,110,'muted' if t==0 else 'hair',0.70 if t==0 else .38)
        text(c,x,122,f'{t:g}',7,'ink',anchor='m')
    for t in (23,23.5,24):
        x=bx(t);line(c,x,34,x,110,'hair',.38)
        text(c,x,122,f'{t:g}',7,'ink',anchor='m')
    for i,y in zip((26,29,32,35),(43,62,81,100)):
        label=('刷新' if i==26 else '保留') if cn else ('refresh' if i==26 else 'retain')
        text(c,2,y+2.5,f'{i}   {label}',7.5)
        point_rows(c,[ax(v) for v in replay[i]],y)
    for key,eng,zh,y in [('01','Stonehenge','巨石阵',51),('02','City street','城市街巷',91)]:
        text(c,252,y,zh if cn else eng,7.5,bold=True)
        text(c,252,y+10,f'n = {len(measured[key])}',6.8,'ink')
        point_rows(c,[bx(v) for v in measured[key]],y-1)
        x=bx(mean(predicted[key]))
        diamond(c,x,y+13)
        x=bx(mean(measured[key]))
        line(c,x,y+9.7,x,y+16.3,'ink',1.8)
    text(c,2,140,'每点为一次轮换配对，单位 ms' if cn else 'One point per paired replay (ms saved)',7.2,'ink')
    diamond(c,257,138,2.8)
    text(c,264,140,'回放估计' if cn else 'Replay estimate',6.9)
    line(c,339,134.5,339,141,'ink',1.8)
    text(c,345,140,'实测均值' if cn else 'Observed mean',6.9)
    text(c,502,140,'节省时间（ms）' if cn else 'Saving (ms)',6.9,anchor='r')
    surface.finish()


if __name__=='__main__':
    for language in ('en','zh'):
        draw(language)
