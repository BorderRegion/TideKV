"""Release at acceptance and group-specific reads, using the extracted traces."""
import json
from drawing import ASSETS, PLATES, box, canvas, heading, line, marker, text
from nature_style import use_style

def panel_a(c, lang, data):
    tr = lambda en, zh: zh if lang == 'zh' else en
    heading(c,2,12,'a',tr('Matrix-Game · one candidate','Matrix-Game · 一个候选'))
    text(c,3,30,tr('Event order','事件先后'),7.1)
    xs=[72,116,164,216]
    for x, first, second in zip(xs,
          [tr('Capture','保存'),tr('Accept','接受'),tr('Start','启动'),tr('Writer','写入')],
          ['n','n','n + 1',tr('done','完毕')]):
        text(c,x,46,first,7.1,'ink',False,'m')
        text(c,x,56,second,7.1,'ink',False,'m')
        line(c,x,61,x,147,'hair',.65,[1.6,2])
    labels=[tr('Hold to fence','等栅栏释放'), 'TideKV',tr('GPU slot','GPU 槽')]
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



def panel_b(c, lang, data):
    tr = lambda en, zh: zh if lang == 'zh' else en
    heading(c,254,12,'b',tr('Waypoint · four maintenance groups','Waypoint · 四个维护组'))
    text(c,252,31,tr('Old rows by block (MiB) · parent 160','各块保留的旧行（MiB） · 父块 160'),7.0,'muted')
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
        if frame==162:
            text(c,x,ybase-scale*now/2+2.2,str(now),6.8,'paper',True,'m')
            box(c,x-7,ybase-scale*(now+later/2)-5,14,9,'paper',r=0)
            text(c,x,ybase-scale*(now+later/2)+2,str(later),6.8,'ink',True,'m')
        elif frame==160:
            line(c,x-5,ybase,x+5,ybase,'muted',.85)
        text(c,x,138,str(frame),7.1,'ink',False,'m')
    box(c,269,148,9,6,'tide','ink',.5,0)
    text(c,282,154,tr('Current group','当前组读取'),6.9)
    box(c,374,148,9,6,'paper','ink',.5,0)
    for dx in (1,4):line(c,374+dx,149,378+dx,153,'muted',.6)
    text(c,388,154,tr('Later group','后续组读取'),6.9)
    line(c,252,160,500,160,'hair',.6)
    text(c,252,174,tr('Run-level peak (MiB)','整段峰值（MiB）'),7.6,'ink',True)
    text(c,439,174,tr('Precompute','预先计算'),7,'muted',False,'r')
    text(c,499,174,'TideKV',7,'ink',True,'r')
    for i,(label,key) in enumerate([(tr('Task-owned','任务私有'),'task_peak_mib'),(tr('Workspace','临时工作区'),'workspace_peak_mib'),(tr('Allocator: allocated','分配器已分配'),'torch_peak_mib')]):
        y=189+i*14
        text(c,252,y,label,7.2)
        for xa,arm in [(439,'early'),(499,'tide')]:
            text(c,xa,y,f"{data['trace'][key][arm]:,.2f}",7.4,'ink',False,'r')


def draw(lang, path):
    use_style(cjk=lang=='zh')
    surf,c=canvas(path.name,504,221)
    D = json.loads((ASSETS / 'fig5_data.json').read_text())

    panel_a(c, lang, D)
    panel_b(c, lang, D)
    surf.finish()


if __name__ == '__main__':
    for lang in ('en', 'zh'):
        draw(lang, PLATES / ('fig5_' + lang + '.pdf'))
