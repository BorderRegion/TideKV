"""Check the order of the two restore copies before the parent can mask a fault."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
from drawing import arrow,box,canvas,line,text

diag = json.loads((ROOT / 'evidence/TideKV_Contribution_91_initial_diagnostic.json').read_text())['diagnostic']
assert len(diag) == 19 and all(not v['wrong_order_youngest_exact'] and v['wrong_order_both_exact'] for v in diag)


def sim(ops):
    s = {'r1': 'p', 'tail': 'q', 'saved': 'b', 'parent': 'h'}
    states = [(s['r1'], s['tail'])]
    for dst, src in ops:
        s[dst] = s[src]
        states.append((s['r1'], s['tail']))
    return states


good = sim((('tail', 'r1'), ('r1', 'saved'), ('tail', 'parent')))
bad = sim((('r1', 'saved'), ('tail', 'r1'), ('tail', 'parent')))
assert good[-1] == bad[-1] == ('b', 'h') and good[-2] == ('b', 'p') and bad[-2] == ('b', 'b')


def draw(lang):
    surf,c=canvas(f'fig3_{lang}.pdf',241.5,135)
    tr=lambda en,zh: zh if lang=='zh' else en
    xs=(15,74,137,216)
    for x,s in zip(xs,[tr('Start','初始'),tr('First copy','首次复制'),tr('Child undone','子块已撤回'),tr('Parent undone','父块已撤回')]):
        text(c,238 if x==xs[3] else x,12,s,7.1,'ink',True,'r' if x==xs[3] else 'm')
    text(c,1,26,tr('Slot pair [r₁ | tail]','槽位对 [r₁ | 尾槽]'),6.7,'muted')
    text(c,239,26,tr('Saved row b · parent tail h','已存旧行 b · 父块尾槽 h'),6.7,'muted',anchor='r')
    for y,states,order in [(52,good,True),(100,bad,False)]:
        label=tr('TideKV · read p first','TideKV · 先读 p') if order else tr('Swapped · restore b first','交换次序 · 先还原 b')
        text(c,1,y-12,label,7.5,'tide' if order else 'ink',True)
        for j,(x,vals) in enumerate(zip(xs,states)):
            for k,v in enumerate(vals):
                focus=j==2 and k==1
                fill='tide' if focus and order else ('baseline_tint' if focus else 'paper')
                box(c,x-14+k*14,y,14,14,fill,'tide' if focus and order else 'muted',.8 if focus else .55,0)
                text(c,x-7+k*14,y+9.6,v,8.1,'paper' if focus and order else 'ink',True,'m',True)
        labels=[tr('tail ← r₁','尾 ← r₁'),'r₁ ← b'] if order else ['r₁ ← b',tr('tail ← r₁','尾 ← r₁')]
        labels.append(tr('tail ← h','尾 ← h'))
        for i,s in enumerate(labels):
            a=xs[i]+15; b=xs[i+1]-15
            arrow(c,a,y+7,b,y+7,'muted',.7,None if order or i==2 else [2,1.5])
            text(c,(a+b)/2,y+2.2,s,6.1,'ink',anchor='m')
        text(c,xs[2],y+24,tr('Expected p','预期 p') if order else tr('Wrong tail (b)','尾槽误存 b'),7.1,'tide' if order else 'ink',True,'m')
    line(c,1,82,239,82,'hair',.55)
    # Both rows share the same final pair, even with the order reversed.
    text(c,238,124,tr('Same final state','终态相同'),7,'muted',anchor='r')
    surf.finish()


if __name__=='__main__':
    for language in ('en','zh'): draw(language)
