"""Vector figures with all observed technical repetitions and no invented CIs."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

R = Path(__file__).resolve().parents[1]
D = json.loads((R/'data/report_data.json').read_text())
d, a = D['derived'], D['contribution']
F = R/'figures'; F.mkdir(exist_ok=True)
NAVY, TEAL, GREY, LIGHT, AMBER = '#173348','#087F8C','#718394','#EAF3F4','#B87724'
plt.rcParams.update({'font.family':'WenQuanYi Zen Hei','font.size':11,
 'axes.labelsize':11,'axes.titlesize':12,'axes.titleweight':'bold',
 'text.color':NAVY,'axes.labelcolor':NAVY,'axes.edgecolor':'#B5C1CA',
 'xtick.color':NAVY,'ytick.color':NAVY,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,
 'savefig.facecolor':'white'})
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.09)
    fig.savefig(F/(name+'.svg'),bbox_inches='tight',pad_inches=.09)
    plt.close(fig)

# Absolute values are in the accompanying table. Here every matched ratio is visible.
fig, axs = plt.subplots(1,2,figsize=(9.2,3.1),gridspec_kw={'width_ratios':[1,1.2]})
for ax,study,title,arms,labels in [
 (axs[0],'M78','同批默认对照 · 6 个技术配对',['native','ordinary','wavefront'],['默认实现','强普通基线','纯波前（无保护）']),
 (axs[1],'M81','四条轨迹确认 · 12 个技术配对',['ordinary','borrowed_eager','wavefront'],['强普通基线','同功能保护参考','纯波前（无保护）'])]:
    for y,(arm,label) in enumerate(zip(arms,labels)):
        vals=[x['fps_percent'] for x in d['service_pairs'] if x['study']==study and x['baseline']==arm]
        gm=next(x['gm_percent'] for x in d['contrasts'] if x['study']==study and x['baseline']==arm)
        ax.scatter(vals,y+np.linspace(-.13,.13,len(vals)),s=17,c=GREY,alpha=.8,zorder=3)
        ax.scatter([gm],[y],marker='D',s=49,c=TEAL,edgecolors='white',linewidths=.7,zorder=4)
        ax.text(2.60,y,f'{gm:+.3f}%',va='center',ha='right',fontsize=10,color=TEAL)
    ax.set_yticks(range(3),labels);ax.invert_yaxis();ax.set_xlim(-.32,2.65);ax.set_xticks([0,1,2])
    ax.axvline(0,c=GREY,lw=.8,ls='--');ax.grid(axis='x',alpha=.13)
    ax.set_xlabel('完整方法相对该基线的 FPS 变化（%）');ax.set_title(title,loc='left',pad=14)
fig.subplots_adjust(left=.15,right=.99,bottom=.23,top=.82,wspace=.76)
save(fig,'performance')

# All sixteen timing windows; deadline counts belong to a separate experiment.
fig,axs=plt.subplots(1,2,figsize=(9.2,3.15),gridspec_kw={'width_ratios':[1.05,1]})
colors={'native_P4':GREY,'atomic_P4':'#6470A8','private_progressive_P4':AMBER,'progressive_P4':TEAL}
names={'native_P4':'强普通基线','atomic_P4':'原子提交 ROB','private_progressive_P4':'同可见性私有参考','progressive_P4':'TideKV 渐进实现'}
markers=['o','s','^','D']
for arm,marker in zip(colors,markers):
    rows=[x for x in d['waypoint_timing'] if x['arm']==arm]
    axs[0].scatter([x['fps'] for x in rows],[x['p95_gap_ms'] for x in rows],c=colors[arm],s=36,marker=marker,label=names[arm],edgecolors='white',linewidths=.4)
axs[0].set(xlabel='服务吞吐（FPS，越高越好）',ylabel='P95 主机出块间隔（ms，越低越好）',xlim=(38.2,38.68),ylim=(102,125))
axs[0].set_title('输出更均匀，平均吞吐略降',loc='left',pad=12);axs[0].grid(alpha=.13)
axs[0].legend(loc='lower left',bbox_to_anchor=(0,1.18),ncol=2,frameon=False,fontsize=10,columnspacing=.6,handletextpad=.4)
rows=[x for x in a['host_deadlines08'] if x['deadline_ms']==200]
y=np.arange(2)
for shift,key,color,label in [(-.17,'baseline_miss_percent',GREY,'强普通基线'),(.17,'candidate_miss_percent',TEAL,'有保护的交错执行')]:
    vals=[x[key] for x in rows];axs[1].barh(y+shift,vals,height=.28,color=color,label=label)
    for yy,v in zip(y+shift,vals):axs[1].text(v+.08,yy,f'{v:.2f}%',va='center',fontsize=9.5)
axs[1].set_yticks(y,['轨迹甲','轨迹乙']);axs[1].invert_yaxis()
axs[1].set_xlim(0,6.7);axs[1].set_xlabel('200 ms 输入→主机就绪迟到率（%）')
axs[1].set_title('另一个批次：越过期限的次数减少',loc='left',pad=12)
axs[1].legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.18),fontsize=10,ncol=1)
axs[1].grid(axis='x',alpha=.13);axs[1].set_axisbelow(True)
fig.subplots_adjust(left=.08,right=.98,bottom=.2,top=.72,wspace=.43)
save(fig,'realtime')

fig,axs=plt.subplots(1,2,figsize=(9.2,3.35),gridspec_kw={'width_ratios':[1,1.15]})
C=30481920/2**20;B=74649600/2**20
axs[0].barh([0,1],[C,C],color=TEAL,height=.44,label='仍需保留的编解码状态')
axs[0].barh([0],[3*B],left=[C],color='#A6B9C5',height=.44,label='可消除的私有 KV 备份')
for y,val in enumerate([3*B+C,C]):axs[0].text(val+4,y,f'{val:.2f}',va='center',fontsize=10)
axs[0].set_yticks([0,1],['同功能保护参考','TideKV']);axs[0].invert_yaxis();axs[0].set_xlim(0,290)
axs[0].set_xlabel('GPU 恢复日志（MiB）');axs[0].set_title('Matrix：恢复日志减少 88.02%',loc='left',pad=13)
axs[0].legend(loc='upper left',bbox_to_anchor=(-.03,-.34),frameon=False,fontsize=10)
g=D['lingbot_shared']['gains']
vals=[g['rob_extra_peak_GiB_before'],g['rob_extra_peak_GiB_after']]
axs[1].barh([0,1],vals,color=['#A6B9C5',TEAL],height=.44)
for y,v in enumerate(vals):axs[1].text(v+.08,y,f'{v:.3f}',va='center',fontsize=10)
axs[1].set_yticks([0,1],['旧 ROB','共享历史 ROB']);axs[1].invert_yaxis()
axs[1].set_xlim(0,5.9);axs[1].set_xlabel('相对各自普通路径的附加峰值（GiB）')
axs[1].set_title('Lingbot：附加保护显存减少 91.19%',loc='left',pad=13)
axs[1].text(0,-.38,'同一套共享优化同时用于普通路径与 ROB',transform=axs[1].transAxes,fontsize=10,color=GREY)
for ax in axs:ax.grid(axis='x',alpha=.13);ax.set_axisbelow(True)
fig.subplots_adjust(left=.14,right=.99,top=.82,bottom=.32,wspace=.4)
save(fig,'memory')

# Model-agnostic logical sketch, no measured time or invented concurrency depth.
fig,ax=plt.subplots(figsize=(9.2,3.65));ax.set_xlim(0,10);ax.set_ylim(0,4);ax.axis('off')
def box(x,y,w,h,title,body,color=TEAL):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.07,rounding_size=.08',facecolor=LIGHT if color==TEAL else '#F4F1EA',edgecolor=color,lw=1.1))
    ax.text(x+w/2,y+h-.29,title,ha='center',va='center',color=color,fontweight='bold',fontsize=11)
    ax.text(x+w/2,y+.36,body,ha='center',va='center',fontsize=11,linespacing=1.6)
def arrow(start,end,color=GREY):ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=13,lw=1.2,color=color))
box(.15,2.35,2.65,1.25,'读取义务','谁还会读旧 KV？\n重试会先写哪些行？')
box(3.65,2.35,2.65,1.25,'按需保留','已有副本 → 借用\n先写后读 → 省略备份')
box(7.15,2.35,2.65,1.25,'有界版本池 / ROB','跟踪父版本、位置与事件\n保留必须的恢复状态')
arrow((2.88,2.98),(3.55,2.98));arrow((6.38,2.98),(7.05,2.98))
box(.15,.3,2.65,1.25,'候选生成','按层依赖交错执行\n只越过已经满足的依赖')
box(3.65,.3,2.65,1.25,'确认与有序发布','接受：提交一次\n拒绝：合法位置重试')
box(7.15,.3,2.65,1.25,'延后回收','提交解除回退义务\n事件完成后才复用槽位')
arrow((2.88,.93),(3.55,.93));arrow((6.38,.93),(7.05,.93))
arrow((8.47,2.25),(8.47,1.65));arrow((1.47,2.25),(1.47,1.65))
ax.text(5,1.96,'保护版本使交错执行可行；发布与存储退休分别推进',ha='center',color=NAVY,fontsize=10)
fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
save(fig,'mechanism')
# Actual-arrival cancellation: disclose both schedules and the matched-observation control.
fig,axs=plt.subplots(1,2,figsize=(9.2,2.95),sharey=True)
for ax,policy,title in zip(axs,['one_retain_p4','one_retain_p8'],['较频维护：期限违约显著减少','较疏维护：取消仍有剩余违约']):
    groups={g['mode']:g for g in D['lingbot_cancel']['groups'] if g['policy']==policy}
    modes=['ordinary','snapshot_only','cancel_stale']
    counts=[groups[m]['misses_200ms'] for m in modes]
    ax.bar(range(3),counts,color=[GREY,AMBER,TEAL],width=.53)
    for x,c in enumerate(counts):ax.text(x,c+1.2,f'{c}/80',ha='center',fontsize=11)
    ax.set_xticks(range(3),['强普通','同快照\n不取消','实际到达\n后取消'])
    ax.set_ylim(0,45);ax.set_yticks([0,10,20,30,40]);ax.grid(axis='y',alpha=.13);ax.set_axisbelow(True)
    ax.set_title(title,loc='left',pad=13)
axs[0].set_ylabel('超过 200 ms 的输入响应数（越低越好）')
fig.subplots_adjust(left=.08,right=.99,top=.82,bottom=.23,wspace=.25)
save(fig,'cancellation')
print('Created five vector scientific figures.')
