"""LingBot row geometry and the same-position retry, at full manuscript width."""
import json
from pathlib import Path
from drawing import arrow, box, canvas, heading, line, text


def load_evidence():
    evidence = Path(__file__).resolve().parents[2] / 'evidence'
    geom = json.loads((evidence / 'lingbot_row_geometry.json').read_text())
    runs = json.loads((evidence / geom['journal_receipt']).read_text())
    per_row = set()
    for run in runs:
        c = run['categories']['initial_retain']
        q, r = divmod(c['new_bytes'], c['attempts'])
        assert r == 0
        per_row.add(q)
    row_bytes, = per_row
    layers = geom['layers']
    elements = geom['patches_per_latent_frame'] * geom['hidden_width']
    assert row_bytes == layers * 2 * elements * 2
    row_mib = row_bytes / (2 ** 20)
    shift_gib = (11 * row_bytes) / (2 ** 30)
    roundtrip_gib = (2 * 11 * row_bytes) / (2 ** 30)
    return layers, row_mib, shift_gib, roundtrip_gib


def draw(lang):
    surf,c = canvas(f'fig1_{lang}.pdf',504,234)
    tr = lambda en,zh: zh if lang=='zh' else en
    layers,row,one,both = load_evidence()
    heading(c,2,12,'a',tr('A full LingBot window','LingBot 的满窗口'))
    heading(c,231,12,'b',tr('The interrupted write','取消前已完成的写入'))
    def cell(x,y,w,label,mode='normal'):
        fill,stroke,fg = {
            'normal':('paper','baseline','ink'), 'candidate':('baseline_tint','muted','ink'),
            'new':('tide','tide','paper'), 'log':('paper','muted','ink'),
        }[mode]
        box(c,x,y,w,14,fill,stroke,.62,0,[2,1.3] if mode=='log' else None)
        text(c,x+w/2,y+9.7,label,7.6,fg,True,'m',italic=True)
    def ribbon(x,y,w,accent=False):
        box(c,x,y,w,14,'tide_tint' if accent else 'muted_tint','tide' if accent else 'muted',.72,0)
        for i,sym in enumerate('bcde'):
            if i: line(c,x+i*w/4,y+2,x+i*w/4,y+12,'baseline',.40)
            text(c,x+(i+.5)*w/4,y+9.7,sym,7.6,'tide' if accent else 'ink',True,'m',italic=True)
    for i in range(6): box(c,3+i*4.8,32,3.8,11,'baseline',None,r=0)
    for i in range(11): box(c,38+i*12.4,32,11.4,11,'muted_tint','muted',.6,0)
    cell(181,31,13,'P','candidate')
    text(c,3,27,tr('6 sink rows','6 行汇点'),6.6)
    text(c,105,27,tr('11 surviving rows','11 行保留历史'),7.2,'ink',True,'m')
    text(c,187,27,tr('Tail','尾槽'),6.6,anchor='m')
    line(c,38,46,173,46,'muted',.6)
    text(c,3,63,tr(f'{row:.2f} MiB per row',f'每行 {row:.2f} MiB'),9,'ink',True)
    text(c,3,77,tr(f'Keys and values over {layers} layers',f'含 {layers} 层的键和值'),7,'muted')
    text(c,3,91,tr(f'{one:.2f} GiB per window shift',f'移动这 11 行共 {one:.2f} GiB'),7)
    for y,label in [(33,tr('Before','写入前')),(69,tr('At cancel','取消时'))]:
        text(c,232,y+9,label,7.2, bold=True)
    x=300; step=32
    cell(x,33,step,'a');ribbon(x+step,33,4*step)
    ribbon(x,69,4*step);cell(x+4*step,69,step,'P','candidate')
    arrow(c,x+2.6*step,48,x+1.6*step,66,'muted',1.1)
    text(c,x+2.8*step,60,tr('Shift once','前移一次'),6.9)
    cell(469,69,28,'a','log')
    text(c,483,61,tr('Saved','已保存'),6.8,anchor='m')
    line(c,2,99,502,99,'hair',.55)
    heading(c,2,113,'c',tr('Retry at the same position','同一位置重试'))
    # One connected band represents the four surviving rows, with a single displacement arrow.
    for x,ours in [(2,False),(256,True)]:
        color='tide' if ours else 'ink'
        text(c,x,130,'TideKV' if ours else tr('Row undo','逐行恢复'),8.6,color,True)
        end=x+244
        start=x+64; step=27
        for y,label in [(141,tr('Cancel','取消')),(169,tr('Restore','恢复')),(197,tr('Retry','重试'))]:
            text(c,x,y+9.7,label,7.1)
        for y in [141,197]:
            ribbon(start,y,4*step,accent=ours)
        cell(start+4*step,141,step,'P','candidate');cell(start+4*step,197,step,'R','new' if ours else 'normal')
        if ours:
            ribbon(start,169,4*step,True)
            box(c,start+4*step,169,step,14,'paper','baseline',.55,0,[1.5,1.4])
        else:
            cell(start,169,step,'a');ribbon(start+step,169,4*step)
        log=x+211
        text(c,log+10,137,tr('Log','日志'),6.6,'muted',anchor='m')
        for y,symbol in [(141,'a'),(169,'a' if ours else ''),(197,'a' if ours else 'a′')]:
            cell(log,y,21,symbol,'log')
        if ours:
            line(c,log+10.5,155,log+10.5,168,'muted',.6,[1.3,1.3])
            line(c,log+10.5,183,log+10.5,196,'muted',.6,[1.3,1.3])
        center=start+2*step
        mid=center if ours else center+step
        arrow(c,center,156,mid,167,color,.85)
        arrow(c,mid,184,center,195,color,.85)
        text(c,end,227,
             tr('Surviving rows stay in place','保留行原位不动') if ours else tr(f'{both:.2f} GiB moved per full-window retry',f'满窗口重试往返搬移 {both:.2f} GiB'),
             8.0,color,True,'r')
    surf.finish()


if __name__=='__main__':
    for language in ('en','zh'):
        draw(language)
