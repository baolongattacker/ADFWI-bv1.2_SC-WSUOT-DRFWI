"""Stage D 绘图与中文诊断，仅读取已计算结果。"""
from common_d import *
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm,PowerNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import csv
FIGS=['01_d1_ws_components.png','02_d2_spatial_crosstalk.png',
      '03_d3_hybrid_feasibility.png','04_p1_shot2_events_and_plan.png']
COLORS=['#1c5688','#da661f','#00887c','#9c3973','#6a5ba7','#77761b','#333333']
LABELS=['Overburden','Deep','Deep left','Left salt 2','High Vp','>400 m','>800 m']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.titlepad':9,'axes.grid':False,'axes.axisbelow':True})

def finish(fig,num):
    """将 SCI 图以 240 dpi 无损写入结果目录。"""
    fig.savefig(R/FIGS[num-1],dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def lookup(rows):
    """按模型、目标、孔径及平滑尺度索引记录。"""
    return {(r['model'],r['loss'],r['offset'],r['smoothing']):r for r in rows}

def figure1(rows):
    """同一列共享纵坐标，比较各孔径的 S0、S3 方向和长波 SD。"""
    ref=lookup(rows)
    fig,axes=plt.subplots(4,2,figsize=(15,12),width_ratios=[2.2,1],sharey='col',layout='constrained')
    for i,(off,s) in enumerate([('6',S0),('11',S0),('6',S3),('11',S3)]):
        for j,(key,labels,keys) in enumerate([('cos_',LABELS[:5],CHECKS[:5]),('dRMSE_',LABELS[5:],CHECKS[5:])]):
            ax=axes[i,j]
            for b,kind in enumerate(LOSSES):
                r=ref[M0,kind,off,s]
                ax.bar(np.arange(len(labels))+.19*(b-1.5),[r[key+k] for k in keys],.18,
                       label=kind,color=COLORS[b])
            ax.set_xticks(range(len(labels)),labels)
            ax.axhline(0,color='k',lw=.8)
            ax.grid(axis='y',alpha=.22)
            ax.set_ylabel(f'{s[:2]}   |   0–{off} km')
            if i==0:
                ax.set_title(['Recovery cosine    /    positive improves direction','SD  ΔRMSE  (m/s)    /    negative improves'][j])
    axes[0,0].set_ylim(-1,1)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False)
    fig.suptitle('D1    Objective components   •   M0 linear   •   native WS-L2   •   sediment step RMS 10 m/s',fontsize=15)
    finish(fig,1)

def figure2(rows,g):
    """6 km S3 负梯度各目标共用本行物理幅值色标，整幅不裁剪，底行显示串扰比。"""
    ref=lookup(rows)
    fig,axes=plt.subplots(4,3,figsize=(17,10),layout='constrained',height_ratios=[1,1,1,1.25])
    for i,kind in enumerate(LOSSES[:3]):
        images=[-smooth(g[m,kind,'6'],S3) for m in [O,L,J]]
        peak=max(abs(x).max() for x in images)
        scale=AsinhNorm(linear_width=peak/80,vmin=-peak,vmax=peak)
        for j,field in enumerate(images):
            ax=axes[i,j]
            im=ax.imshow(field,cmap='RdBu_r',norm=scale,extent=[-.0125,17.0125,3.5125,-.0125],
                         aspect='auto',interpolation='nearest')
            ax.add_patch(Rectangle((0,2.5),3,1,fill=False,lw=1.25,edgecolor='#2b2925'))
            ax.add_patch(Rectangle((0,2.85),3,.4,fill=False,lw=1.1,edgecolor='#be8820'))
            ax.set_yticks([0,1,2,3])
            if i==0:
                ax.set_title(['Overburden error only','Deep-left error only','Joint error'][j])
            if i==2:
                ax.set_xlabel('Distance (km)')
            if j==0:
                ax.set_ylabel(kind+'\nDepth (km)')
        cb=fig.colorbar(im,ax=axes[i,:],pad=.012,aspect=17,ticks=np.array([-1,-.05,0,.05,1])*peak,format='%.1e')
        cb.ax.tick_params(labelsize=8)
        ax=axes[3,i]
        for j,k in enumerate(LOCAL):
            vals=[ref[O,kind,'6',s]['crosstalk_ratio_'+k] for s in SCALES]
            bars=ax.bar(np.arange(4)+.2*(2*j-1),vals,.38,color=COLORS[j],label=LABELS[j+2])
            ax.bar_label(bars,fmt='%.2g',padding=3,fontsize=9)
        ax.set_xticks(range(4),['S0','S1','S2','S3'])
        ax.axhline(1,ls='--',color='0.4',lw=1)
        ax.set_title(kind+'    /    leakage RMS ÷ local RMS')
        ax.set_ylim(0,max(1.4,ax.get_ylim()[1]*1.25))
        ax.legend(ncols=2,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,fontsize=9)
    fig.suptitle('D2    Oracle spatial coupling   •   0–6 km   •   −gradient S3, asinh scale per objective   •   deep left (black), salt 2 (gold)',fontsize=14)
    finish(fig,2)

def figure3():
    """M0 三种混合的 S3 方向及 SD，分开给出两种范数，ΔRMSE 使用同一反双曲正弦轴。"""
    with (R/'d3_hybrid_sweep.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(4,3,figsize=(16,13),layout='constrained',sharex=True)
    lim=max(abs(float(r['dRMSE_'+k])) for r in rows for k in CHECKS if r['model']==M0 and r['smoothing']==S3)*1.1
    for j,name in enumerate(['D3a_6','D3a_11','D3b']):
        for i,method in enumerate(['raw','smoothed']):
            rr=[r for r in rows if r['model']==M0 and r['loss']==name and r['normalization']==method and r['smoothing']==S3]
            for n,key in enumerate(['cos_','dRMSE_']):
                ax=axes[2*i+n,j]
                for color,k,label in zip(COLORS,CHECKS,LABELS):
                    ax.plot([float(r['lambda_ws']) for r in rr],[float(r[key+k]) for r in rr],
                            color=color,marker='o',ms=3.7,lw=1.6,label=label,ls='--' if k.startswith('gt') else '-')
                ax.set_xticks([0,.2,.35,.5,.65,.8,1])
                ax.grid(alpha=.2)
                ax.axhline(0,lw=1,color='0.2')
                if n:
                    ax.set_yscale('asinh',linear_width=.05)
                    ax.set_yticks([-1,-.1,0,.1,1],['−1','−0.1','0','0.1','1'])
                    ax.set_ylim(-lim,lim)
                else:
                    ax.set_ylim(-1,1)
                if j==0:
                    ax.set_ylabel(['S0 norm','S3 norm'][i]+'   /   '+['Cosine','ΔRMSE (m/s)'][n])
        axes[0,j].set_title(['D3a    0–6 km','D3a    0–11 km','D3b    WS (6,11] + L2 [0,6] km'][j])
        axes[-1,j].set_xlabel('WS fraction λ')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=7,frameon=False)
    fig.suptitle('D3    M0 linear   •   S3 directions   •   SD 10 m/s   •   ΔRMSE on common asinh scale',fontsize=15)
    finish(fig,3)

def figure4():
    """P1 波形、散射质量和伴随源与交叉 π。统一全时轴、同频带色标和精确尾箱宽度。"""
    info=read_json(R/'p1_shot2_transport.json')
    fig,axes=plt.subplots(6,4,figsize=(19,18),layout='constrained',height_ratios=[1.2,1,1,1.35,2.3,2.3])
    with np.load(R/'p1_shot2_arrays.npz') as ar:
        t=np.arange(NT)*DT
        for j,row in enumerate(info['records']):
            pre=row['prefix']
            win=row['windows']
            h=win['half_width_s']
            ax=axes[0,j]
            ax.set_title(('M0 linear' if row['model']==M0 else 'Deep-left only')+f"   /   {row['offset_m']/1000:g} km")
            for k,col in zip(['syn','obs'],COLORS):
                ax.plot(t,ar[pre+k]/max(abs(ar[pre+'obs'])),lw=1.1,color=col,label=k)
            for i,f in enumerate(FREQ):
                key=pre+str(f)
                ax=axes[1+i,j]
                for k,col in zip(['a','b'],COLORS):
                    ax.plot(ar[key+'t'],ar[key+k],color=col,lw=1.35,label=k)
            for k,col in zip(LOSSES,COLORS):
                y=ar[pre+k]
                axes[3,j].plot(t,y/max(abs(y)),label=k,lw=1.05,color=col)
            for i in range(4):
                ax=axes[i,j]
                for k,color in enumerate(['#37ad85','#ac74c3']):
                    u=win['obs_s'][k]
                    ax.axvspan(u-h,u+h,color=color,alpha=.23)
                    v=win['syn_s'][k]
                    ax.axvspan(v-h,v+h,fill=False,edgecolor=color,lw=.85,ls='--')
                ax.set_xlim(0,9)
                ax.set_xticks([0,2,4,6,8,9])
                if i==3:
                    ax.set_xlabel('Time (s)')
                if j==0:
                    ax.set_ylabel(['Pressure / obs peak','2.8 Hz mass','4.2 Hz mass','Adjoint / own peak'][i])
        for i,f in enumerate(FREQ):
            peak=max(ar[r['prefix']+str(f)+'pi'].max() for r in info['records'])
            for j,row in enumerate(info['records']):
                key=row['prefix']+str(f)
                ax=axes[i+4,j]
                edge=np.r_[np.arange(0,NT,BANDS[i]['time_bin']),NT]*DT-.5*DT
                im=ax.pcolormesh(edge,edge,ar[key+'pi'],cmap='magma',norm=PowerNorm(.4,0,peak),rasterized=True)
                ax.plot([0,9],[0,9],ls=':',color='w',alpha=.7,lw=.8)
                win=row['windows']
                for k,color in enumerate(['#65ffd3','#f2b2ff']):
                    ax.axhline(win['syn_s'][k],color=color,lw=.65,ls='--')
                    ax.axvline(win['obs_s'][k],color=color,lw=.65,ls='--')
                ax.set_aspect('equal')
                ax.set_xlabel('Observed time (s)')
                if j==0:
                    ax.set_ylabel(f'{f} Hz   /   Synthetic time (s)')
            fig.colorbar(im,ax=axes[4+i,:],label='π per bin pair',pad=.01,aspect=20,format='%.1e')
    handles=[Line2D([],[],color=x,label=k) for x,k in zip(COLORS[:2]+['#37ad85','#ac74c3'],
                                                      ['syn / a','obs / b','salt 1','salt 2'])]
    fig.legend(handles=handles+axes[3,0].get_legend_handles_labels()[0],loc='outside lower center',ncols=8,frameon=False)
    fig.suptitle('P1    Shot 2   •   salt windows: observed shaded, synthetic outlined   •   adjoints scaled individually   •   π power scale 0.4',fontsize=14)
    finish(fig,4)
if __name__=='__main__':
    figure3()
    figure4()

def report(summary):
    """从已验证记录生成中文结论。分离方向、误差增量、零误差注入和 Oracle 边界。"""
    d1,d2=[lookup(summary[k]) for k in ['d1','d2']]
    tasks=summary['tasks']
    p1=summary['p1']
    lines=[]
    add=lines.append
    def signed(r,k):
        """显示余弦与限幅后 ΔRMSE，单位 m/s。"""
        return f"{r['cos_'+k]:+.3f} / {r['dRMSE_'+k]:+.4f}"
    add('# Stage0-Diag-D 单步机理诊断\n')
    add(f"72 训练炮，12 留出炮排除。17 份反传及 1 份在线复核，OOM 回退 {sum(t['fallback'] is not None for t in tasks.values())} 次。"
        f"Stage C 的 13 份梯度通过 SHA-256 和训练索引校验。双带 WS-L2 在线梯度相对差 {summary['online_check']['gradient']:.3e}，"
        f"单道 Séjourné 恒等式最大绝对差 {max(x['abs_error'] for x in p1['identity']):.3e}。\n")
    add('以下方向为负梯度相对真模减各自初模的余弦。斜线后为限幅至 900–4800 m/s、沉积层实际更新 RMS 10 m/s 的 SD 首步 ΔRMSE，单位 m/s，负值改善。'
        'S0 为原始，S3 为纵横 75×150 m 高斯平滑。长波采用沉积层正交 DCT-II 含直流。CSV 含全部 10 个指定区域和四档平滑。\n')
    add('## D1　组成消融\n')
    add('|孔径|目标|深左 S0|深左 S3|左盐 2 S3|高速体 S3|>400 m S3|>800 m S3|')
    add('|---|---|---:|---:|---:|---:|---:|---:|')
    for off in ['6','11','shell']:
        for kind in LOSSES+([W+' 2.8',W+' 4.2',W+' density'] if off=='6' else []):
            a,b=[d1[M0,kind,off,s] for s in [S0,S3]]
            add('|'+('6–11' if off=='shell' else '0–'+off)+' km|'+kind+'|'+signed(a,'deep_left')+'|'+
                '|'.join(signed(b,k) for k in ['deep_left','left_salt2','high','gt400','gt800'])+'|')
    add('')
    for off in ['6','11']:
        for s in [S0,S3]:
            a,b,t,u=[d1[M0,k,off,s]['cos_deep_left'] for k in [L2,W,T,S]]
            changes=[]
            if a<=0:
                changes.append('波形 L2 已非正')
            if b<0:
                changes.append('散射质量平方差已出现反向，产生该符号无需传输')
            if b>=0 and t<0:
                changes.append('完整 UOT 相对 WS-L2 转负')
            if t>=0 and u<0:
                changes.append('去偏后才相对完整 UOT 转负')
            if t<0 and u<0:
                changes.append('去偏前后均反向')
            if u>=0:
                changes.append('去偏目标未见负方向')
            add(f"**{off} km {s[:2]} 深左**　"+'，'.join(changes)+'。\n')
    add('WS-L2 原生值为两带积分质量平方差各乘 ½ 后取均值，density 将每带再除以 0.108 / 0.072 s 的名义箱宽。壳层由 11 减 6 km 的原始梯度得到。'
        'WS-L2 与 L2 同时改变了特征和归一方式，不能单独认定某一步变换致错。完整 T 包括 εmₐmᵦ，S−T 包含自项和质量修正，二者的差不能只归于自项。\n')
    add('## D2　Oracle 空间串扰\n')
    add('局部模型依赖真模。两个掩码乘积最大值为 0，沉积层内平滑，按指定水层锁定保留水底权重跳变。上覆单独扰动时深左和左盐 2 误差严格为零，其局部真实方向无定义。'
        '下表列泄露 / 纯深左梯度 RMS 比值、泄露负梯度相对 M0 恢复方向的余弦和注入 RMSE。CSV 中对 δv₀ 的投影以初模减真模为正向。\n')
    add('|6 km 目标|尺度|区域|泄露比|对 M0 余弦|注入 m/s|纯深左|联合|联合余弦分解（泄露 / 局部 / 耦合）|')
    add('|---|---|---|---:|---:|---:|---:|---:|---:|')
    for k in LOSSES[:3]:
        for s in [S0,S3]:
            o,l,j=[d2[m,k,'6',s] for m in [O,L,J]]
            for a in LOCAL:
                parts=' / '.join(f"{j[q+'_contribution_'+a]:+.3f}" for q in ['leak','local','coupling'])
                add(f"|{k}|{s[:2]}|{a}|{o['crosstalk_ratio_'+a]:.3g}|{o['cos_vs_M0_'+a]:+.3f}|"
                    f"{o['injected_rmse_'+a]:.4f}|{signed(l,a)}|{signed(j,a)}|{parts}|")
    add('\n联合余弦按同一恢复向量与联合梯度范数分解，耦合为联合减两份单独梯度。该余项包含波场和目标的非线性。\n')
    for k in LOSSES[:3]:
        l,j=d2[L,k,'6',S3],d2[J,k,'6',S3]
        far=d2[L,k,'11',S3]
        text=[]
        for a,label in zip(LOCAL,['深左','左盐 2']):
            parts=[j[q+'_contribution_'+a] for q in ['leak','local','coupling']]
            dominant=['上覆泄露','局部误差','非线性耦合'][int(np.argmin(parts))]
            result='纯局部误差已反向' if l['cos_'+a]<0 else '纯局部误差未反向'
            result+=('，联合反向，最大负贡献来自'+dominant) if j['cos_'+a]<0 else '，联合未反向'
            text.append(label+result)
        add(f"**{k}，6 km S3**　"+'。'.join(text)+f"。11 km 纯深左的两区分别为 {signed(far,LOCAL[0])}、{signed(far,LOCAL[1])}。\n")
    add('局部误差之外全用真值，以上不能外推为 M0 的唯一成因或无先验反演优势。\n')
    add('## D3　离线线性混合\n')
    add('λ 是 WS 份额，另一项为 1−λ 的 L2。各自按沉积层原始或对应平滑梯度 L2 范数归一。'
        '要求上覆、全深、深左、左盐 2、高速体、>400 m、>800 m 同时余弦正且 ΔRMSE 负。'
        'D3b 使用 (6,11] km WS 和 [0,6] km L2。\n')
    for name,m in [('D3a_6',M0),('D3a_11',M0),('D3b',M0),('D3b',M1),('D3b',M2)]:
        groups=[x for x in summary['d3']['groups'] if x['mix']==name and x['model']==m]
        hits=[x['smoothing'][:2]+' '+x['normalization']+' λ='+str(x['hits']) for x in groups if x['hits']]
        add('- '+name+' '+m+'　'+('，'.join(hits) if hits else '四档平滑和两种归一均无通过点')+'。')
    add('\nM0 的 D3a 和 D3b 在所给离散权重上均无可行点。只有 Oracle M2 的远偏移纯 WS 端点通过部分尺度，未见内部混合权重通过。'
        '不能推出连续权重无解，也不能据此启动迭代。\n')
    add('## P1　训练炮 2，x=600 m\n')
    add('用中点速度柱按水平分层 Snell 近似估计 2200 / 2850 m 双程到时，含子波峰时。合成、观测各用自身理论窗，半宽取 0.15 s 与两侧最小层间时差的 45% 中较小者。'
        '相关系数按观测窗去均值，伴随源取施加窗链式导数后的 ∂J/∂p，未做时间反转。各对零延迟相关和波形 ±0.16 s 峰值见 JSON。\n')
    add('|模型|偏移 km|Hz|盐 1 / 2 波形相关|盐 1 / 2 L2 与 dUOT 伴随相关|近对角|远距|跨窗|跨窗且远距|π/a|π/b|')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    negative=[]
    for r in p1['records']:
        def pair(key):
            """依盐 1、盐 2 输出零延迟相关。"""
            return ' / '.join(f"{x['zero_lag'][key]:+.3f}" for x in r['correlations'].values())
        for win,x in r['correlations'].items():
            if x['zero_lag']['syn|obs']<0:
                negative.append(f"{r['model']} {r['offset_m']//1000} km {win}")
        for hz,b in r['bands'].items():
            add(f"|{r['model']}|{r['offset_m']//1000}|{hz}|{pair('syn|obs')}|{pair('L2|WS-dUOT')}|"
                f"{b['near']:.2%}|{b['far']:.2%}|{b['cross']:.2%}|{b['cross_far']:.2%}|{b['pi_over_a']:.3f}|{b['pi_over_b']:.3f}|")
    bands=[b for r in p1['records'] for b in r['bands'].values()]
    add(f"\n按 ∂T/∂C 从同一交叉求解器取 π，KL 原始与对偶最大差 {max(x['primal_dual_gap'] for x in bands):.3e}。"
        '近对角 |Δt|≤0.15 s，远距 ≥0.30 s，跨窗为盐 1 与盐 2 两窗互传，均按整道 π 质量计。末两列为总质量比。'
        f"有跨理论窗搬运，跨窗且远距最高 {max(x['cross_far'] for x in bands):.2%}。4 km 窗短，P_dl_only 2.8 Hz 有窗未覆盖箱中心，零占比不能解释为没有错配。\n")
    add('零时差负相关出现在'+ '、'.join(negative)+'。短窗、相移和重叠事件都可产生负相关，两道不足以确认反射极性反转或特定事件被错误匹配。'
        '全部为合成单步诊断，未使用留出炮拟合，未启动多步反演。')
    (R/'report_stage_d_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
