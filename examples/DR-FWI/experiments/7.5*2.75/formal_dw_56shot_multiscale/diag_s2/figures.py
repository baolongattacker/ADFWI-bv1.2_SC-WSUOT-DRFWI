"""依据 CSV 的同源 JSON 生成三张诊断图。坐标单位见图。"""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
D=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','axes.titlelocation':'left',
                     'axes.spines.right':False,'axes.spines.top':False,'text.color':'#182f46',
                     'axes.labelcolor':'#182f46','axes.titlepad':13,'figure.dpi':120})

def read(name):
    """读取给定名称的 JSON 全表。"""
    return json.loads((D/(name+'.json')).read_text())

def save(fig,name):
    """保存白底高分辨率图。"""
    fig.savefig(D/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)

def heat(ax,a,rows,cols,title,limit):
    """同图共享零中心色标，格内标出有符号余弦。"""
    a=np.array(a)
    im=ax.imshow(a,cmap='RdBu',norm=TwoSlopeNorm(0,-limit,limit),aspect='auto')
    ax.set_xticks(range(len(cols)),cols)
    ax.set_yticks(range(len(rows)),rows)
    ax.set_title(title)
    ax.tick_params(length=0,pad=7)
    for (i,j),v in np.ndenumerate(a):
        ax.text(j,i,f'{v:+.3f}',ha='center',va='center',fontsize=9,
                color='white' if abs(v)>.57*limit else '#112439')
    for edge in ax.spines.values():
        edge.set_visible(False)
    return im

ct={(r['model'],r['region']):r for r in read('C_models')}
names=list(dict.fromkeys(k for k,r in ct))
labels=['Start','V2  rho040','V2  hybrid','F1  140','F1  280','F3  140','F3  280','F5  140','F5  280']
colors=['#8897a6','#65488e','#65488e','#147c81','#147c81','#be5c24','#be5c24','#3367a1','#3367a1']
fig,axes=plt.subplots(1,3,figsize=(15,5.4),width_ratios=[1.1,2.05,1.2],layout='constrained')
fig.suptitle('C    Model recovery from the same linear start     /     All speeds in m/s',fontsize=16,fontweight='bold')
y=np.arange(len(names))
for j,region,field,low,high,title in [(0,'sediment','net_rms_m_s',0,375,'Net RMS   /   sediment'),
                                       (2,'right_fast','mean_m_s',3200,4500,'Bottom-right fast body   /   mean')]:
    ax=axes[j]
    a=[ct[n,region][field] for n in names]
    ax.hlines(y,low,a,color=colors,lw=2)
    ax.scatter(a,y,color=colors,s=45)
    for i,u in enumerate(a):
        ax.annotate(f'{u:.1f}',(u,i),xytext=(7,0),textcoords='offset points',va='center')
    ax.set_xlim(low,high)
    ax.set_yticks(y,labels if j==0 else ['']*len(y))
    ax.set_ylim(len(y)-.5,-.5)
    ax.set_title(title)
    ax.grid(axis='x',alpha=.2)
    ax.tick_params(axis='y',length=0)
    if j==2:
        true=ct['start',region]['true_mean_m_s']
        ax.axvline(true,color='#172f47',ls='--')
        ax.text(true-40,4,f'Truth   {true:.1f}',rotation=90,ha='right',va='center')
depths=['462-1000','1000-1500','1500-2000','2000-2500','2500-2750']
a=np.array([[ct[n,k]['rmse_m_s'] for k in depths] for n in names])
ax=axes[1]
ax.imshow(a,cmap='YlGnBu',vmin=0,vmax=600,aspect='auto')
ax.set_yticks([])
ax.set_xticks(range(5),[k.replace('-','–\n') for k in depths])
ax.set_title('Depth RMSE   /   lower is better')
ax.set_xlabel('Depth interval (m)')
for (i,j),u in np.ndenumerate(a):
    ax.text(j,i,f'{u:.1f}',ha='center',va='center',color='white' if u>355 else '#122338')
for ax in axes:
    for h in (0.5,2.5,4.5,6.5):
        ax.axhline(h,color='#9aaab6',lw=.7,alpha=.65)
save(fig,'C_recovery')

def index(name):
    """按状态、方法和区域索引平滑梯度记录。"""
    return {(r['state'],r['method'],r['region']):r for r in read(name) if r['gradient']=='smooth'}

a=index('A_direction')
states=list(dict.fromkeys((s,k) for s,k,r in a))
titles=['F1   L2 peak']+[f'{s}   {k}' for s in ('F3','F5') for k in ('L2 peak','WS v2','WS default','Hybrid 0.25','Hybrid 0.50','Hybrid 1.00')]
regions=['sediment','core','deep','deep_left','deep_right','462-2500','2500-2750']
bands=['>800','400–800','200–400','100–200','50–100','<50']
fig,axes=plt.subplots(1,2,figsize=(16,7),width_ratios=[7,6],layout='constrained')
fig.suptitle('A    11 Hz at step 140     /     Cosine of smoothed descent with remaining velocity error',fontsize=16,fontweight='bold')
limit=max(abs(q['cos_down']) for q in a.values())
for j,keys in enumerate([regions,bands]):
    rows=[[a[s,k,r]['cos_down'] for r in keys] for s,k in states]
    im=heat(axes[j],rows,titles if not j else ['']*13,
            ['Sed.','Core','Deep','Deep L','Deep R','462–\n2500','2500–\n2750'] if not j else keys,
            ['Spatial regions and depth (m)','Sediment DCT wavelength (m)'][j],limit)
    for y in [.5,6.5]:
        axes[j].axhline(y,color='#243950',lw=1.2)
fig.colorbar(im,ax=axes,shrink=.85,pad=.012,label='Descent cosine')
save(fig,'A_direction')

b=index('B_channels')
fig,axes=plt.subplots(1,2,figsize=(14.6,5.6),width_ratios=[1,1.5],layout='constrained')
fig.suptitle('B    8.5 Hz stage     /     Smoothed physical gradients',fontsize=16,fontweight='bold')
ax=axes[0]
states=['F1_0','F3_0','F1_80','F3_80']
y=np.arange(4)
left=np.zeros(4)
for k,color in zip(['3.0','5.0','7.5'],['#245581','#278881','#d98837']):
    u=np.array([100*b[s,k,'1000-2000']['norm_share'] for s in states])
    ax.barh(y,u,left=left,height=.62,label=k+' Hz',color=color)
    for j,q in enumerate(u):
        if q>=7:
            ax.text(left[j]+q/2,j,f'{q:.1f}',ha='center',va='center',color='white',fontsize=9,fontweight='bold')
        else:
            ax.text(left[j]+q/2,j+.39,f'{q:.1f}',ha='center',va='center',fontsize=8)
    left+=u
ax.set_yticks(y,['F1 @ 0','F3 @ 0','F1 @ 80','F3 @ 80'])
ax.set_ylim(3.6,-.6)
ax.set_xlim(0,100)
ax.set_xlabel('Channel norm / sum of three norms (%)')
ax.set_title('1–2 km depth   /   gradient norm shares')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),frameon=False,ncol=3)
keys=['1000-2000','>800','deep','2000-2500','2500-2750']
rows=[[b[s,k,r]['cos_down'] for r in keys] for s in ['F3_0','F3_80'] for k in ['mean','inv_rho','unit_norm']]
im=heat(axes[1],rows,[f'{s}    {k}' for s in ['@ 0','@ 80'] for k in ['Mean','1/ρ','Unit norm']],
        ['1000–\n2000','DCT\n>800','Deep','2000–\n2500','2500–\n2750'],
        'F3   /   descent cosine by depth or wavelength (m)',np.max(np.abs(rows)))
axes[1].axhline(2.5,color='#243950',lw=1.2)
fig.colorbar(im,ax=axes[1],shrink=.82,pad=.02)
save(fig,'B_channels')
