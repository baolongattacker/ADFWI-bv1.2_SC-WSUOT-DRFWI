"""论文图仅使用真实轨迹和模型，色标按量分开并跨组锁定。"""
from eval_b import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLORS=['#385375','#148a91','#a14c91','#cd5a32','#cf910a','#557828']
LABELS=['B0  WS / Adam','B1  WS / SD','B2  isqrt / Adam','B3  isqrt / SD','B4  drop18 / SD','B5  L2 / SD']
STYLE=['--','-','--','-','-','-']
MARKS=['o','s','^','D','v','P']

def save(fig,name):
    """在单独临时文件生成高清图，然后原子发布。"""
    tmp=R/(name+'.tmp')
    fig.savefig(tmp,dpi=240,format='png',bbox_inches='tight',facecolor='white')
    tmp.replace(R/(name+'.png'))
    plt.close(fig)

def curves(paths,common,by_path):
    """逐步或按细网累计位移绘制统一模型误差曲线，标明共同路径节点。"""
    keys=['sediment','core','left_overburden','deep_left','deep_right','gt400','gt800',
          'net_rms' if by_path else 'path_rms']
    titles=['Sediment','Core','Left overburden','Deep left','Deep right','Wavelength > 400 m',
            'Wavelength > 800 m','Net displacement' if by_path else 'Cumulative path']
    fig,axes=plt.subplots(4,2,figsize=(15,15),layout='constrained')
    for ax,key,title in zip(axes.flat,keys,titles):
        for i,seq in enumerate(paths):
            x=[r['path_rms'] if by_path else r['update'] for r in seq]
            y=[r['path_rms'] if key=='path_rms' else flat(r)[key] for r in seq]
            ax.plot(x,y,STYLE[i],lw=1.9,marker=MARKS[i],ms=4,markevery=3,color=COLORS[i],label=LABELS[i])
        ax.axhline(y[0],lw=1,ls=':',color='#525861')
        if by_path:
            ax.axvline(common,lw=1.1,ls=':',color='black')
        else:
            ax.set_xticks(range(0,21,2))
        ax.set_title(title,loc='left')
        ax.set_xlabel('Cumulative path RMS (m/s)' if by_path else 'Accepted step')
        ax.set_ylabel('RMS (m/s)' if key.endswith('rms') else 'RMSE (m/s)')
        ax.grid(alpha=.17)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False)
    fig.suptitle('Stage B   /   12.5 m grid   /   '+(f'common path {common:.2f} m/s' if by_path else '20 accepted steps'))
    save(fig,'02_stage_b_vs_path_rms' if by_path else '01_stage_b_trajectories_by_step')

def models():
    """增量及残差各用独立对称全局色标，叠画固定物理位置的垂向曲线。"""
    truth,start,_=inputs_12p5m()
    vp=np.stack([np.load(RUNS/name/'handoff_12p5m.npy') for name in ARMS])
    fig=plt.figure(figsize=(18,22),layout='constrained')
    grid=fig.add_gridspec(8,6,height_ratios=[1]*6+[.13,2.0])
    for j,(data,title) in enumerate([(vp-start,'Velocity change'),(vp-truth,'Velocity residual')]):
        lim=float(abs(data).max()) or 1.
        for i,field in enumerate(data):
            ax=fig.add_subplot(grid[i,j*3:j*3+3])
            im=ax.imshow(field,extent=(-.00625,17.00625,3.50625,-.00625),aspect='auto',
                         interpolation='nearest',cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax.set_title(LABELS[i]+'   /   '+title,loc='left',fontsize=11)
            ax.set_ylabel('Depth (km)')
            if i==5:
                ax.set_xlabel('Distance (km)')
        fig.colorbar(im,cax=fig.add_subplot(grid[6,j*3:j*3+3]),orientation='horizontal',label=title+' (m/s)')
    z=np.arange(281)*.0125
    for j,x in enumerate([3.,6.5,14.]):
        ix=round(x/.0125)
        ax=fig.add_subplot(grid[7,j*2:j*2+2])
        ax.plot(truth[:,ix],z,color='black',lw=2,label='True')
        ax.plot(start[:,ix],z,':',color='0.4',lw=2,label='Initial')
        for i,v in enumerate(vp):
            ax.plot(v[:,ix],z,STYLE[i],color=COLORS[i],label=LABELS[i],lw=1.6)
        ax.set(xlim=(900,4800),ylim=(3.5,0),xlabel='Vp (m/s)',ylabel='Depth (km)',title=f'x = {x:g} km')
        ax.grid(alpha=.2)
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False)
    save(fig,'03_stage_b_velocity_and_residual')

def bars(final,contrasts):
    """留出指标相对初模变化与 2×2 归因，分别以百分比和 m/s 显示。"""
    fig,axes=plt.subplots(3,2,figsize=(17,13),layout='constrained')
    for row,subset in enumerate(['all12','left4']):
        for j,metric in enumerate(['relative_l2','ws_duot']):
            ax=axes[row,j]
            for i,r in enumerate(final):
                vals=[100*r['relative_change_'+k+'_'+subset+'_'+metric] for k in BANDS]
                ax.bar(np.arange(3)+(i-2.5)*.14,vals,.135,color=COLORS[i],label=LABELS[i])
            ax.set_xticks(range(3),['4.5 Hz / 6 km','4.5 Hz / 11 km','8.5 Hz'])
            ax.set_title(('12 holdouts' if row==0 else 'Left 4 holdouts')+'   /   '+['relative L2','WS-dUOT'][j])
            ax.set_ylabel('Change from initial (%)')
    for j,scale in enumerate(['step20','equal_path']):
        ax=axes[2,j]
        pairs=[r for r in contrasts if r['scale']==scale][:7]
        for k,key in enumerate(['left_overburden','gt800','deep_left','deep_right']):
            ax.bar(np.arange(7)+(k-1.5)*.21,[r[key] for r in pairs],.206,label=key,
                   color=['#734d88','#138e8e','#be621b','#4876a6'][k])
        ax.set_xticks(range(7),[r['contrast'] for r in pairs],rotation=25)
        ax.set_title('RMSE attribution   /   '+scale)
        ax.set_ylabel('Difference (m/s)')
        ax.legend(fontsize=8,ncols=2)
    for ax in axes.flat:
        ax.axhline(0,lw=.8,color='black')
        ax.grid(axis='y',alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False)
    save(fig,'04_stage_b_holdout_and_attribution')

def figures(paths,final,aligned,comparisons,init,common):
    """仅用已落盘轨迹和终模，生成四张 PNG。"""
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    curves(paths,common,False)
    curves(paths,common,True)
    models()
    bars(final,comparisons)
