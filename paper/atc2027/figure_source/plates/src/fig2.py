"""Matrix ring writes and the private backups required by each rollback depth."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
from drawing import arrow,box,canvas,heading,line,text

audit = json.loads((ROOT / 'evidence/TideKV_Contribution_91_backup_search.json').read_text())
assert len(audit['rows']) == 19 and all(
    r['youngest_only_zero_copy_safe'] and r['joint_minimizers'] == [[[], ['K_eviction', 'V_eviction']]]
    for r in audit['rows']
)

depth_report = json.loads((ROOT / 'evidence/rollback_depth.json').read_text())
starts = depth_report['by_depth_and_ring_start']['4']
assert len(starts) == 19
for start in starts:
    assert all(len(r['minimizers']) == 1 for r in start)
    assert [r['minimizers'] for r in start] == [r['minimizers'] for r in starts[0]]


def draw(lang):
    surf,c=canvas(f'fig2_{lang}.pdf',241.5,228)
    tr=lambda en,zh: zh if lang=='zh' else en
    heading(c,2,11,'a',tr('Two writes to one ring','同一环上的两次写入'))
    xs=(87,121,155); w=27
    for x,s in zip(xs,('r₀','r₁',tr('Tail','尾槽'))):
        text(c,x+w/2,23,s,7,'muted',anchor='m')
    text(c,215,23,tr('Evicted','逐出'),7,'muted',anchor='m')
    def slot(x,y,val,style='normal'):
        is_p=style=='borrow'
        box(c,x,y,w,13,'tide_tint' if is_p else 'paper','tide' if is_p else 'baseline',
            .85 if is_p else .55,0,[2,1] if style=='evict' else None)
        text(c,x+w/2,y+9.1,val,8.1,'tide' if is_p else 'ink',True,'m',True)
    for y,label,vals in [(27,tr('Initial','初始'),'xbh'),(51,tr('Parent writes p','父块写 p'),'hbp'),
                         (75,tr('Child writes q','子块写 q'),'hpq')]:
        text(c,2,y+9,label,7.4,bold=y>27)
        for x,val in zip(xs,vals):
            slot(x,y,val,'borrow' if val=='p' else 'normal')
    slot(202,75,'b','evict')
    arrow(c,168,41,100,49,'muted',.65)
    arrow(c,168,65,135,73,'tide',.95)
    arrow(c,148,62,201,79,'muted',.65,[2,1.5])
    text(c,2,100,tr('Child retries','仅子块重试'),7,'ink',True)
    text(c,79,100,tr('Borrow p; discard b','借回 p，丢弃 b'),7.4,'tide',True)
    text(c,2,111,tr('Parent may retry','父块也可重试'),7,'ink',True)
    text(c,79,111,tr('Borrow p; save b','借回 p，保留 b'),7.4,'tide',True)
    line(c,2,119,239,119,'hair',.65)
    heading(c,2,132,'b',tr('Four writes, varying rollback depth','固定四次写入，改变回退深度'))
    text(c,2,150,tr('May retry','允许撤回'),7,'muted')
    xs=[85,109,133,157]
    for x,name in zip(xs,'ABCD'):
        text(c,x,150,name,7.1,'ink',True,'m')
    text(c,236,150,tr('Tensors','张量数'),7,'muted',anchor='r')
    line(c,2,154,237,154,'baseline',.55)
    for j,r in enumerate(starts[0]):
        h=r['max_rollback']; mask=r['minimizers'][0]; y=163+14*j
        text(c,2,y+1.6,tr(f'Last {h}',f'末 {h} 个'),7)
        for i,(x,v) in enumerate(zip(xs,mask)):
            if i<4-h: line(c,x-2,y-.6,x+2,y-.6,'baseline',.65)
            elif v:
                assert v==6
                box(c,x-10,y-6,20,10.4,'tide_tint','tide',.5,0)
                text(c,x,y+1.6,'K,V',6.6,'tide',True,'m')
            else: text(c,x,y+1.6,'0',7,'ink',anchor='m')
        text(c,236,y+1.6,str(r['minimum_private_rows']),8.3,'tide',True,'r')
    line(c,2,211,237,211,'baseline',.55)
    text(c,2,222,tr('Dash = outside rollback range','短线表示超出回退范围'),6.6,'muted')
    surf.finish()


if __name__=='__main__':
    for language in ('en','zh'): draw(language)
