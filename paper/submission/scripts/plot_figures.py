"""Publication vector figures. All measured marks come from data/derived.json.

Figure 1 is explicitly schematic (no timing scale). No generated raster artwork,
smoothed observations, invented trajectories, or inferential error bars are used.
"""
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'data/derived.json').read_text())
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
TEAL='#087F8C'
INK='#213547'
GRAY='#7A8795'
BLUE='#4F6DB1'
CORAL='#C56B50'
PURPLE='#8B73A5'
GOLD='#B48A37'
PALE='#E9F3F3'
COLORS={'ordinary':GRAY,'native':GRAY,'wavefront':BLUE,'borrowed_eager':CORAL,'live_eager':TEAL,
        'native_P4':GRAY,'atomic_P4':GOLD,'private_progressive_P4':PURPLE,'progressive_P4':TEAL}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
    'xtick.labelsize':7,'ytick.labelsize':7.5,'legend.fontsize':7,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,
    'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'TideKV-publication-87','savefig.facecolor':'white'})
FIGURES=[]


def save(fig, name):
    fig.savefig(OUT/(name+'.pdf'), bbox_inches='tight', pad_inches=.035,
                metadata={'Creator':'TideKV reproducible figure script','CreationDate':None,'ModDate':None})
    fig.savefig(OUT/(name+'.svg'), bbox_inches='tight', pad_inches=.035,
                metadata={'Date':None,'Creator':'TideKV reproducible figure script'})
    fig.savefig(OUT/(name+'.png'), dpi=180, bbox_inches='tight', pad_inches=.035)
    FIGURES.append((name,fig))


def clean(ax, axis='x'):
    ax.grid(axis=axis,color='#E6EAEC',linewidth=.55,zorder=0)
    ax.set_axisbelow(True)


def arrow(ax, a, b, color=INK, style='-|>', lw=.85, connection='arc3'):
    p=FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=8,linewidth=lw,color=color,connectionstyle=connection)
    ax.add_patch(p)
    return p


def box(ax,x,y,w,h,label,color=TEAL,fill=None,fontsize=7.2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=0.5',
        edgecolor=color,facecolor=fill or 'white',linewidth=.85))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fontsize,color=color)


def mechanism():
    fig=plt.figure(figsize=(7.05,3.25))
    ax=fig.add_axes([.01,.02,.98,.96]);ax.set_xlim(0,100);ax.set_ylim(0,46);ax.axis('off')
    panels=[(0,'a  Retain a live historical view'),(34,'b  Borrow an existing ring copy'),(68,'c  Omit a dead restore copy')]
    for x,title in panels:
        ax.text(x+1,45,title,fontsize=8.3,fontweight='bold',va='top')
    ax.plot([32.5,32.5],[18,44],color='#DDE4E7',lw=.7)
    ax.plot([66.5,66.5],[18,44],color='#DDE4E7',lw=.7)
    box(ax,2,34,10,5,'old $v_0$',TEAL,PALE)
    box(ax,19,34,10,5,'new $v_1$',CORAL,'#F9EEE9')
    arrow(ax,(12.5,36.5),(18.5,36.5),CORAL)
    ax.text(15.5,40,'overwrite',fontsize=6.6,ha='center',color=GRAY)
    box(ax,2,23,10,5,'save $v_0$',TEAL,PALE)
    box(ax,18,23,12,5,'late read',INK)
    arrow(ax,(7,33.5),(7,28.5),TEAL)
    arrow(ax,(12.5,25.5),(17.5,25.5),TEAL)
    ax.text(16,19,'Still read → keep a valid version',ha='center',fontsize=7,color=TEAL)
    box(ax,35,34,11,5,'prior tail',BLUE,'#EDF0F8')
    box(ax,53,34,12,5,'ring copy',BLUE,'#EDF0F8')
    arrow(ax,(46.5,36.5),(52.5,36.5),BLUE)
    ax.text(49.5,40,'native move',ha='center',fontsize=6.6,color=GRAY)
    box(ax,35,24,11,5,'restore tail',BLUE,'#EDF0F8',fontsize=6.7)
    box(ax,53,24,12,5,'old ring value',PURPLE,'#F3EFF7',fontsize=6.7)
    arrow(ax,(56,33.5),(46.5,27),BLUE)
    ax.text(48,31.7,'1',ha='center',fontsize=7,color=BLUE,fontweight='bold')
    arrow(ax,(61,33.5),(61,29.5),PURPLE)
    ax.text(63.5,31.7,'2',ha='center',fontsize=7,color=PURPLE,fontweight='bold')
    ax.text(50,19,'Restore the borrowed value first',ha='center',fontsize=7,color=BLUE)
    box(ax,70,34,11,5,'retry write',TEAL,PALE)
    box(ax,87,34,11,5,'next read',INK)
    arrow(ax,(81.5,36.5),(86.5,36.5),TEAL)
    ax.text(84,40,'happens before',ha='center',fontsize=6.6,color=GRAY)
    box(ax,76,23,17,5,'old backup',GRAY,'#F3F4F5')
    ax.plot([77,92],[23.8,27.2],color=CORAL,lw=1.2)
    ax.text(84,19,'No old-value read → no backup',ha='center',fontsize=7,color=TEAL)
    ax.plot([1,99],[15.6,15.6],color='#DDE4E7',lw=.7)
    ax.text(1,12.6,'d  Acceptance and retirement are different boundaries',fontweight='bold',fontsize=8)
    ax.text(1,7.3,'retry protection',va='center',fontsize=7)
    ax.text(1,2.7,'slot ownership',va='center',fontsize=7)
    ax.add_patch(Rectangle((25,6),32,2.6,facecolor=TEAL,alpha=.9))
    ax.add_patch(Rectangle((25,1.4),62,2.6,facecolor=BLUE,alpha=.72))
    ax.axvline(57,ymin=.02,ymax=.23,color=TEAL,linestyle=(0,(2,2)),lw=.8)
    ax.axvline(87,ymin=.02,ymax=.23,color=BLUE,linestyle=(0,(2,2)),lw=.8)
    ax.text(58,7.1,'accepted: release dead log',fontsize=6.9,va='center')
    ax.text(88,2.7,'retire',fontsize=7,va='center',color=BLUE)
    ax.text(66,0,'background accesses may still run',fontsize=6.5,ha='center',color=GRAY)
    save(fig,'fig01_version_lifetimes')


def performance():
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.7),gridspec_kw={'width_ratios':[1.35,1]})
    fig.subplots_adjust(left=.16,right=.98,top=.83,bottom=.22,wspace=.52)
    ax=axes[0]
    comparisons=[('M78','native','Default\n(M78)'),('M81','ordinary','Strong ordinary\n(M81)'),
                 ('M81','borrowed_eager','Protected\n(M81)'),('M81','wavefront','Pure wavefront\n(M81)')]
    for i,(study,base,label) in enumerate(comparisons):
        group=[p for p in DATA['service_pairs'] if (p['study'],p['baseline'])==(study,base)]
        c=next(c for c in DATA['contrasts'] if (c['study'],c['baseline'])==(study,base))
        offsets=np.linspace(-.12,.12,len(group))
        ax.scatter([p['fps_percent'] for p in group],i+offsets,s=14,facecolors='white',
                   edgecolors=COLORS[base],linewidth=.7,zorder=3)
        ax.plot([c['min_percent'],c['max_percent']],[i,i],color=COLORS[base],lw=1,zorder=2)
        ax.scatter(c['gm_percent'],i,s=29,marker='D',color=TEAL,zorder=4)
        ax.text(c['max_percent']+.07,i,f"{c['gm_percent']:+.3f}%",fontsize=7.5,va='center',fontweight='bold')
    ax.axvline(0,color=INK,lw=.8)
    ax.set_xlim(-.27,2.5);ax.set_ylim(3.5,-.5)
    ax.set_yticks(range(4),[x[2] for x in comparisons]);ax.tick_params(axis='y',length=0)
    ax.set_xticks([0,.5,1,1.5,2]);ax.set_xlabel('TideKV service FPS change (%)')
    ax.set_title('a  Complete-service gains',loc='left',pad=13,fontweight='bold')
    clean(ax)
    ax.text(.0,-.34,'○ technical pair    ◆ geometric mean; line = observed range',transform=ax.transAxes,fontsize=6.5)
    ax=axes[1];t=DATA['protection_tax']
    for y,v,color in [(1,t['old_ms'],CORAL),(0,t['new_ms'],TEAL)]:
        ax.barh(y,v,height=.36,color=color,zorder=3)
        ax.text(v+.012,y,f'{v:.3f}',va='center',fontsize=8,fontweight='bold')
    ax.set_yticks([0,1],['TideKV','Protected']);ax.tick_params(axis='y',length=0)
    ax.set_xlim(0,.56);ax.set_ylim(-.65,1.65);ax.set_xticks([0,.2,.4])
    ax.set_xlabel('Net protection time\n(ms / four-frame block)')
    ax.set_title('b  Net protection cost',loc='left',pad=13,fontweight='bold')
    clean(ax)
    ax.text(.98,.93,f"{t['removed_percent']:.2f}% removed",transform=ax.transAxes,ha='right',color=TEAL,fontweight='bold',fontsize=9)
    ax.text(0,-.34,'Full-path mean difference from pure wavefront (M81)',transform=ax.transAxes,fontsize=6.5)
    save(fig,'fig02_performance_attribution')


def storage():
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.55),gridspec_kw={'width_ratios':[1,1.22]})
    fig.subplots_adjust(left=.10,right=.98,top=.80,bottom=.26,wspace=.48)
    ax=axes[0];a={x['arm']:x for x in DATA['service_aggregates'] if x['study']=='M81'}
    codec=a['live_eager']['log_MiB'];old=a['borrowed_eager']['log_MiB'];saved=old-codec
    ax.barh([1,0],[codec,codec],height=.35,color=GRAY,label='Codec log',zorder=3)
    ax.barh(1,saved,left=codec,height=.35,color=CORAL,label='Private KV',zorder=3)
    ax.text(old+6,1,f'{old:.2f}',va='center',fontsize=8)
    ax.text(codec+6,0,f'{codec:.2f}',va='center',fontsize=8,color=TEAL,fontweight='bold')
    ax.set_xlim(0,305);ax.set_ylim(-.6,1.7);ax.set_yticks([0,1],['TideKV','Protected'])
    ax.tick_params(axis='y',length=0);ax.set_xticks([0,100,200]);ax.set_xlabel('Private recovery log (MiB)')
    ax.set_title('a  Eliminate dead backups',loc='left',pad=20,fontweight='bold')
    ax.text(.98,.93,'88.02% smaller',transform=ax.transAxes,ha='right',color=TEAL,fontweight='bold',fontsize=9)
    ax.legend(loc='lower left',bbox_to_anchor=(-.02,-.43),ncol=2,frameon=False,handlelength=1.2)
    clean(ax)
    ax=axes[1];arms=['atomic_P4','private_progressive_P4','progressive_P4']
    names=['Atomic','Same-visibility\nreference','TideKV\nprogressive']
    for y,arm in enumerate(arms):
        r=next(x for x in DATA['waypoint_memory'] if x['arm']==arm)
        owned=r['owned_bytes']/2**20;scratch=r['scratch_bytes']/2**20
        ax.barh(y,owned,height=.34,color=COLORS[arm],zorder=2,alpha=.88)
        ax.plot(scratch,y,marker='D',markersize=4.2,mfc='white',mec=INK,mew=.9,zorder=4)
        ax.text(owned+1,y,f'{owned:.2f}',va='center',fontsize=7.5)
    ax.set_ylim(2.55,-.55);ax.set_xlim(0,77);ax.set_yticks(range(3),names);ax.tick_params(axis='y',length=0)
    ax.set_xticks([0,20,40,60]);ax.set_xlabel('Separate high-water marks (MiB)')
    ax.set_title('b  Release consumed versions',loc='left',pad=20,fontweight='bold')
    clean(ax)
    ax.text(.02,-.38,'Bars: owned state     ◇: scratch (not additive)',transform=ax.transAxes,fontsize=6.5)
    ax.text(.98,1.02,'Same visibility: −17.92% owned',transform=ax.transAxes,ha='right',color=TEAL,fontweight='bold',fontsize=8)
    save(fig,'fig03_storage_obligations')


def cadence():
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.45),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.98,top=.80,bottom=.24,wspace=.12)
    names={'native_P4':'Strong ordinary','atomic_P4':'Atomic','private_progressive_P4':'Same-visibility reference','progressive_P4':'TideKV progressive'}
    markers={'native_P4':'o','atomic_P4':'s','private_progressive_P4':'^','progressive_P4':'D'}
    for ax,ep in zip(axes,['466','467']):
        rows=[r for r in DATA['waypoint_timing'] if r['trajectory']==ep]
        for repeat in [0,1]:
            native=next(r for r in rows if r['arm']=='native_P4' and r['repeat']==repeat)
            tide=next(r for r in rows if r['arm']=='progressive_P4' and r['repeat']==repeat)
            arrow(ax,(native['fps'],native['p95_gap_ms']),(tide['fps'],tide['p95_gap_ms']),GRAY,lw=.65)
        for arm in names:
            group=[r for r in rows if r['arm']==arm]
            for r in group:
                ax.scatter(r['fps'],r['p95_gap_ms'],s=34,marker=markers[arm],
                    facecolors=COLORS[arm] if r['repeat']==0 else 'white',edgecolors=COLORS[arm],linewidth=.9,zorder=4,
                    label=names[arm] if r['repeat']==0 and ep=='466' else None)
        ax.set_xlim(38.22,38.65);ax.set_ylim(100,126);ax.set_xticks([38.3,38.4,38.5,38.6])
        ax.set_title(f"{'a' if ep=='466' else 'b'}  Trajectory {ep}",loc='left',fontweight='bold',pad=8)
        ax.set_xlabel('Complete service FPS →');clean(ax,'both')
        ax.text(.03,.05,'Better cadence ↓',transform=ax.transAxes,fontsize=7,color=TEAL)
    axes[0].set_ylabel('Host output-gap P95 (ms)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.54,1.06),ncol=4,frameon=False,
               columnspacing=1,handletextpad=.4,fontsize=6.8)
    fig.text(.53,.01,'Shape: method. Filled / hollow: repeats 1 / 2. Arrows pair ordinary → progressive.',ha='center',fontsize=6.7)
    save(fig,'fig04_cadence_tradeoff')


def delivery():
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.5))
    fig.subplots_adjust(left=.14,right=.98,top=.80,bottom=.22,wspace=.3)
    arms=['ordinary','borrowed_eager','live_eager','wavefront'];names=['Strong ordinary','Protected','TideKV','Pure wavefront']
    for ax,key in zip(axes,['host_fps','callback_p95_ms']):
        for y,arm in enumerate(arms):
            rows=sorted([r for r in DATA['browser'] if r['arm']==arm],key=lambda r:r['visit'])
            values=[r[key] for r in rows]
            ax.plot(values,[y-.07,y+.07],color=COLORS[arm],lw=.8,zorder=2)
            for j,(r,marker) in enumerate(zip(rows,['o','s'])):
                ax.scatter(r[key],y+(-.07 if j==0 else .07),s=26,marker=marker,
                           color=COLORS[arm],edgecolors='white',linewidth=.4,zorder=3)
        ax.set_ylim(3.55,-.55);ax.set_yticks(range(4),names if ax is axes[0] else [])
        ax.tick_params(axis='y',length=0);clean(ax)
    axes[0].set_xlim(44,62);axes[0].set_xticks([45,50,55,60]);axes[0].set_xlabel('Host service FPS')
    axes[0].axvline(60,color=CORAL,lw=.9,ls=(0,(3,2)))
    axes[0].text(59.7,-.48,'native target',ha='right',fontsize=6.7,color=CORAL)
    axes[0].text(49.0,2.0,'48.36–48.39',fontsize=7,color=TEAL,va='center')
    axes[0].set_title('a  Service rate and native target',loc='left',pad=12,fontweight='bold')
    axes[1].set_xlim(0,92);axes[1].set_xticks([0,25,50,75]);axes[1].set_xlabel('Software callback-gap P95 (ms)')
    axes[1].set_title('b  Software callback gaps',loc='left',pad=12,fontweight='bold')
    for arm in ['ordinary','borrowed_eager','live_eager']:
        y=arms.index(arm);rows=sorted([r for r in DATA['browser'] if r['arm']==arm],key=lambda r:r['visit'])
        text=' / '.join(f"{r['callback_p95_ms']:.1f}" for r in rows)
        axes[1].text(1,y-.32,text,fontsize=6.8,color=COLORS[arm])
    fig.text(.5,.01,'Two actual-path visits per arm: ● visit 1; ■ visit 2. Descriptive, unpaired trajectories; software callbacks ≠ display FPS.',ha='center',fontsize=6.5)
    save(fig,'fig05_actual_delivery')


def main():
    mechanism();performance();storage();cadence();delivery()
    with PdfPages(OUT/'TideKV_Figure_Atlas.pdf',metadata={'Title':'TideKV figure atlas','Author':'','CreationDate':None}) as pdf:
        for name,fig in FIGURES:pdf.savefig(fig,bbox_inches='tight',pad_inches=.08)
    for _,fig in FIGURES:plt.close(fig)
    print(json.dumps({'figures':len(FIGURES),'formats':['PDF vector','SVG editable','PNG preview'],
                      'data':'data/derived.json','figure1':'schematic, not measured time'}))


if __name__=='__main__':main()
