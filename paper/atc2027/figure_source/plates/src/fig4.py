"""Draw the pooled latency distribution and the twelve within-workload P95 comparisons."""
from pathlib import Path
import json
import io
import cairo
from matplotlib.artist import Artist
import tempfile
import subprocess
from fontTools.ttLib import TTFont
from matplotlib import font_manager
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PLATES = ROOT/'plates'
SCENE = ROOT/'assets'/'scenes'
ARMS = ('ordinary','observe','row','tide')
SCENES = ('00','01','02')
WORK = [('smooth','uniform'),('smooth','clustered'),('stop_turn','uniform'),('stop_turn','clustered')]
from nature_style import C, use_style

W,H=504,295

class InputThumbnail(Artist):
    """Embed a native-resolution input into the vector PDF at its final physical size."""
    def __init__(self, path, x, y, width, height):
        super().__init__()
        with Image.open(path) as image:
            rgb=image.convert('RGB')
            rgb.thumbnail((480,300),Image.Resampling.LANCZOS)
            buffer=io.BytesIO();rgb.save(buffer,format='PNG');buffer.seek(0)
            self.surface=cairo.ImageSurface.create_from_png(buffer)
            compressed=io.BytesIO();rgb.save(compressed,format='JPEG',quality=94,subsampling=0)
            self.surface.set_mime_data(cairo.MIME_TYPE_JPEG,compressed.getvalue())
        self.bounds=(x,y,width,height)

    def draw(self, renderer):
        ctx=renderer.gc.ctx
        x,y,width,height=self.bounds
        iw,ih=self.surface.get_width(),self.surface.get_height()
        factor=min(width/iw,height/ih)
        ctx.save()
        ctx.translate(x+(width-iw*factor)/2,y+(height-ih*factor)/2)
        ctx.scale(factor,factor)
        ctx.set_source_surface(self.surface);ctx.get_source().set_filter(cairo.FILTER_BEST)
        ctx.rectangle(0,0,iw,ih);ctx.fill();ctx.restore()


def read_data():
    rows=json.loads((ROOT/'evidence/TideKV_Grid97/compact_rows.json').read_text())
    all_values={a:[] for a in ARMS}; cells={}
    for row in rows:
        arm=row['arm']; key=(row['scene'],row['motion'],row['timing'],arm)
        all_values[arm].extend(row['latency_ms']);cells.setdefault(key,[]).extend(row['latency_ms'])
    assert all(len(v)==180 for v in all_values.values())
    quant={key:float(np.percentile(values,95)) for key,values in cells.items()}
    assert len(quant)==48 and {len(v) for v in cells.values()}=={15}
    return all_values,quant

def draw(lang,values,quant):
    zh=lang=='zh'
    tr=lambda en,cn: cn if zh else en
    use_style(cjk=zh,base_size=7.2)
    if zh: plt.rcParams['font.family']='Noto Sans CJK SC'
    fig=plt.figure(figsize=(W/72,H/72))
    def label(x,y,s,size=7,color=C['ink'],bold=False,ha='left'):
        fig.text(x/W,1-y/H,s,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=ha,va='baseline')
    def rule(x1,y1,x2,y2,color,lw=.55,ls='-'):
        fig.add_artist(Line2D([x1/W,x2/W],[1-y1/H,1-y2/H],transform=fig.transFigure,color=color,lw=lw,ls=ls))
    def axis(x,y,w,h):return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    def panel(x,y,k,title):
        label(x,y,k,9.2,bold=True);label(x+12,y,title,8.4,bold=True)
    styles={'ordinary':(C['grey'],'-',.8),'observe':(C['grey_dark'],(0,(1,2)),.9),
            'row':(C['grey_mid'],(0,(4,1.5)),1.25),'tide':(C['accent'],'-',1.7)}
    panel(2,12,'a',tr('Command to first host frame','指令送达到首块画面抵达主机'))
    a=axis(30,37,249,84)
    label(29,29,tr('Fraction ready','就绪比例'),7)
    for key,(color,ls,lw) in styles.items():
        v=np.sort(values[key]); y=np.arange(1,len(v)+1)/len(v)
        a.step(np.r_[85,v,277],np.r_[0,y,1],where='post',color=color,ls=ls,lw=lw)
        q=np.percentile(v,95)
        if key in ('tide','row'):
            a.scatter(q,.95,s=16,marker='D' if key=='tide' else 'o',facecolor=color if key=='tide' else 'white',
                      edgecolor=color,lw=.85,zorder=6)
    a.axvline(200,color=C['grey_dark'],ls=(0,(2,2)),lw=.55,zorder=0)
    a.axhline(.95,color=C['grey'],ls=(0,(1,2)),lw=.5,zorder=0)
    a.set(xlim=(85,277),ylim=(0,1.035),xticks=[100,150,200,250],yticks=[0,.5,.95])
    a.set_yticklabels(['0','0.5','0.95'])
    a.set_xlabel(tr('Latency (ms)','延迟（ms）'))
    names={'ordinary':tr('Ordinary generation','普通生成'),'observe':tr('Always accept','始终接受'),
           'row':tr('Row undo','逐行恢复'),'tide':'TideKV'}
    label(500,12,tr('Commands over cutoff (ms)','超过阈值的指令数（阈值单位 ms）'),6.6,ha='right')
    label(306,28,tr('Implementation','实现'),6.7)
    for x,title in [(432,'P95 (ms)'),(468,'>180'),(500,'>200')]:
        label(x,28,title,6.7,ha='right')
    rule(300,33,500,33,C['grey_light'])
    for i,key in enumerate(ARMS):
        y=(48,63,85,101)[i];color,ls,lw=styles[key];color_text=C['accent'] if key=='tide' else C['ink']
        rule(302,y-2.2,315,y-2.2,color,lw,ls)
        label(319,y,names[key],7,color_text,key=='tide')
        label(432,y,f'{np.percentile(values[key],95):.1f}',7.5,color_text,i>=2,'right')
        for limit,x in [(180,468),(200,500)]:
            label(x,y,str(sum(t>limit for t in values[key])),7,color_text,ha='right')
    rule(300,72,500,72,C['grey_light'])
    delta=np.percentile(values['row'],95)-np.percentile(values['tide'],95)
    relative=delta/np.percentile(values['row'],95)*100
    label(300,123,tr(f'{delta:.2f} ms lower P95 ({relative:.1f}%)',f'P95 缩短 {delta:.2f} ms（{relative:.1f}%）'),9,C['accent'],True)
    label(300,137,tr('Same cancellation policy · 180 inputs per arm','相同取消策略 · 每种实现 180 条指令'),6.8)
    rule(2,151,502,151,C['grey_light'])
    panel(2,165,'b',tr('Twelve workload pairs','十二种负载的配对比较'))
    scenes=[tr('Jungle flight','丛林飞行'),tr('Stonehenge','巨石阵'),tr('Industrial district','工业街区')]
    rowlabels=[tr('Smooth · even','平稳 · 等间隔'),tr('Smooth · clustered','平稳 · 簇发'),
               tr('Stop–turn · even','走停转向 · 等间隔'),tr('Stop–turn · clustered','走停转向 · 簇发')]
    for i,sc in enumerate(SCENES):
        x=83+i*142
        fig.add_artist(InputThumbnail(SCENE/(sc+'-image.jpg'),x,173,37,22))
        label(x+42,186,scenes[i],7.6,bold=True)
        g=axis(x,201,116,61)
        g.set(xlim=(156,203),ylim=(-.45,3.45),xticks=[160,180,200],yticks=[])
        g.spines['left'].set_visible(False)
        g.axvline(200,ls=(0,(2,2)),color=C['grey_dark'],lw=.55,zorder=0)
        for j,(m,t) in enumerate(WORK):
            y=3-j
            old,new=[quant[sc,m,t,arm] for arm in ('row','tide')]
            g.hlines(y,new,old,color=C['grey_mid'],lw=.82)
            g.scatter(old,y,s=17,marker='o',facecolors='white',edgecolors=C['grey_mid'],lw=.9,zorder=3)
            g.scatter(new,y,s=18,marker='D',facecolors=C['accent'],edgecolors='white',lw=.35,zorder=3)
            if i==0:label(76,201+(.45+j)*61/3.90+2.2,rowlabels[j],6.85,ha='right')
    for x,key,m in [(86,'tide','D'),(160,'row','o')]:
        col=styles[key][0]
        fig.add_artist(Line2D([x/W],[1-285/H],transform=fig.transFigure,marker=m,mec=col,
                              mfc=col if key=='tide' else 'white',mew=.85,ms=4,ls='none'))
        label(x+6,287,names[key],7.0)
    label(499,287,tr('Workload P95 (ms) · 15 inputs per arm','各负载 P95（ms） · 每种实现 15 条指令'),7,ha='right')
    fig.savefig(PLATES/f'fig4_{lang}.pdf',backend='cairo')
    plt.close(fig)


def register_cjk_fonts(directory):
    # Matplotlib normally indexes only the first face of a TTC. Select the SC
    # face reported by fontconfig so that labels also survive PDF embedding.
    for weight in ['Regular','Bold']:
        result=subprocess.check_output(['fc-match','-f','%{file}\n%{index}',f'Noto Sans CJK SC:style={weight}'],text=True).splitlines()
        filename,index=result[0],int(result[1])
        target=Path(directory)/(weight+'.otf')
        with TTFont(filename,fontNumber=index) as face:face.save(target)
        font_manager.fontManager.addfont(str(target))

if __name__=='__main__':
    v,q=read_data()
    with tempfile.TemporaryDirectory() as directory:
        register_cjk_fonts(directory)
        for language in ['en','zh']:draw(language,v,q)
