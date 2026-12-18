"""Stage E 图表和诊断文本，所有数值均取自已核验结果。"""
from common_e import *
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
FIGS=['01_e1_8step_cascade.png','02_e2_beta_flip_curve.png','03_e1_obs_mass_and_slices.png']
COL=['#22639b','#ce5c1c','#078473']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                    'axes.titleweight':'bold','axes.axisbelow':True,'axes.titlepad':8})

def finish(fig,i):
    """保存 240 dpi PNG 科研图。"""
    fig.savefig(R/FIGS[i],dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def index(result):
    """映射主链标识、频率和平滑到各行。"""
    return {(r['stage'],r['band'],r['smoothing']):r for r in result['cascade']}

def figures(result,traces,g):
    """两档平滑共用方向尺度。切片按全沉积层梯度 RMS 归一后用统一色标。"""
    ref=index(result)
    fig,axes=plt.subplots(3,2,figsize=(15,11),layout='constrained',sharey='row',sharex=True)
    for j,s in enumerate(SCALES):
        for i,(key,title) in enumerate([('cos_deep_left','Deep left  /  cosine'),('cos_left_salt2','Left salt 2  /  cosine'),
                                       ('SD_rms_deep_left','Deep left  /  SD RMS (m/s)')]):
            ax=axes[i,j]
            for hz,color,mark in zip(BAND,COL,['o','s','D']):
                values=[ref.get((a,'both' if a=='E0' else hz,s),{}).get(key,np.nan) for a in LEVELS]
                ax.plot(range(8),values,marker=mark,c=color,lw=1.8,ms=5,
                        label=hz+' Hz' if hz!='both' else 'Dual band')
                ax.plot([3,4,5],[values[3],ref['E3bd',hz,s][key],ref['E4d',hz,s][key]],
                        marker='x',c=color,ls=':',lw=1.6)
            if i<2:
                ax.axhline(0,c='0.3',lw=.8)
                ax.set_ylim(-1,1)
            else:
                ax.set_yscale('log')
                ax.set_xticks(range(8),[a+'\n'+NAMES[a] for a in LEVELS],fontsize=9)
            ax.grid(alpha=.22)
            ax.set_ylabel(title)
            if not i:
                ax.set_title(['S0    Raw','S3    Smoothed   75 × 150 m'][j])
    handles=axes[0,0].get_legend_handles_labels()[0]+[Line2D([],[],c='0.35',ls=':',marker='x',label='Density controls')]
    fig.legend(handles=handles,loc='outside lower center',ncols=4,frameon=False)
    fig.suptitle('E1    Feature cascade   •   M0 linear   •   common waveform baseline   •   E4b single bands unavailable',fontsize=14)
    finish(fig,0)

    fig,axes=plt.subplots(2,4,figsize=(17,8),layout='constrained',sharex=True)
    for j,s in enumerate(SCALES):
        for k,area in enumerate(LOCAL):
            col=j*2+k
            events=next(t['events'] for t in result['thresholds'] if t['loss']==S and t['smoothing']==s and t['area']==area)
            for i,key in enumerate(['cos_','dRMSE_']):
                ax=axes[i,col]
                for e in events:
                    ax.axvspan(*e['beta'],color=COL[2],alpha=.10)
                    ax.axvline(e['linear_zero'],color=COL[2],ls=':',lw=1)
                for loss,color,mark in zip(OBJECTIVES,COL,['o','s','D']):
                    rr=[r for r in result['beta'] if r['smoothing']==s and r['loss']==loss]
                    ax.plot(BETAS,[r[key+area] for r in rr],marker=mark,color=color,label=loss,lw=1.8,ms=5)
                ax.axhline(0,c='0.25',lw=.8)
                ax.grid(alpha=.2)
                ax.set_xticks(BETAS,['0','.25','.50','.75','1'])
                if i:
                    ax.set_xlabel('Overburden error fraction β')
                    ax.set_yscale('asinh',linear_width=.06)
                    ax.set_yticks([-5,-1,-.1,0,.1,1,5],['−5','−1','−0.1','0','0.1','1','5'])
                    limit=max(5.1,max(abs(r['dRMSE_'+a]) for r in result['beta'] for a in LOCAL))*1.12
                    ax.set_ylim(-limit,limit)
                else:
                    ax.set_ylim(-1,1)
                    ax.set_title(s[:2]+'   /   '+['Deep left','Left salt 2'][k])
                if col==0:
                    ax.set_ylabel(['Recovery cosine','SD ΔRMSE  (m/s, asinh)'][i])
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False)
    fig.suptitle('E2    Oracle β path   •   shading = WS-dUOT cosine bracket   •   dotted = linear zero estimate',fontsize=14)
    finish(fig,1)

    fig=plt.figure(figsize=(17,11),layout='constrained')
    top,bottom=fig.subfigures(2,1,height_ratios=[1,2.1])
    axes=top.subplots(1,3)
    for ax,key,title in zip(axes[:2],['mass','weight'],['Observed mass','Implicit WS-L2 weight']):
        values=[traces[hz]['mass'].astype(float) for hz in BAND[:2]]
        if key=='weight':
            values=[1/np.maximum(x,1e-6)**2 for x in values]
        bins=np.geomspace(min(x.min() for x in values),max(x.max() for x in values),51)
        for v,hz,color in zip(values,BAND,COL):
            ax.hist(v,bins=bins,histtype='step',lw=1.8,color=color,label=hz+' Hz')
        ax.set_xscale('log')
        ax.set_ylabel('Trace count')
        ax.set_title(title+'   /   log bins')
        ax.legend(frameon=False)
    for i,hz in enumerate(BAND[:2]):
        parts=result['mass'][hz]['groups'][1:5]
        for j,key in enumerate(['weight_share','loss_share']):
            axes[2].bar(np.arange(4)+(.19*(2*i+j-1.5)),[100*p[key] for p in parts],.18,color=COL[i],
                       alpha=[1,.52][j],hatch=['','//'][j],label=hz+[' weight',' loss'][j])
    axes[2].set_xticks(range(4),['0–1','1–2.5','2.5–4.5','4.5–6'])
    axes[2].set_xlabel('Offset (km)')
    axes[2].set_ylabel('Share (%)')
    axes[2].set_title('Weight and loss by offset')
    axes[2].set_ylim(0,axes[2].get_ylim()[1]*1.4)
    axes[2].legend(ncols=2,frameon=False,fontsize=9,loc='upper center')
    ax=bottom.subplots(2,4)
    fields=[]
    for key in LEVELS:
        y=-smooth(g[key,'both'],S3)
        fields.append((y/rms(y[SED]))[:,:241])
    lim=max(abs(z).max() for z in fields)
    scale=AsinhNorm(linear_width=.15,vmin=-lim,vmax=lim)
    for n,(a,key,y) in enumerate(zip(ax.flat,LEVELS,fields)):
        im=a.imshow(y,cmap='RdBu_r',norm=scale,interpolation='nearest',extent=[-.0125,6.0125,3.5125,-.0125],aspect='auto')
        a.add_patch(Rectangle((0,2.5),3,1,fill=False,edgecolor='#25272c',lw=1))
        a.add_patch(Rectangle((0,2.85),3,.4,fill=False,edgecolor='#ce9800',lw=1.1))
        a.set_title(key+'   '+NAMES[key])
        if n%4==0:
            a.set_ylabel('Depth (km)')
        if n>=4:
            a.set_xlabel('Distance (km)')
    bottom.colorbar(im,ax=ax.ravel().tolist(),label='−gradient / sediment RMS    (asinh)',pad=.015,aspect=30)
    bottom.suptitle('S3    Main cascade   •   dual band from E1 onward   •   deep left (black), left salt 2 (gold)',fontsize=13)
    fig.suptitle('E1    Trace weighting and left flank    /    72 training shots, offsets ≤6 km',fontsize=15)
    finish(fig,2)

def report(result):
    """从完整扫描中提取首次翻负、首次异号、最大相邻倍数、采样翻转及四项耦合。"""
    ref=index(result)
    lines=[]
    add=lines.append
    tasks=result['tasks']
    info=result['inputs']
    check=tasks['E3b_bm_f2p8']['check']
    add('# Stage0-Diag-E 单步机理诊断\n')
    add('## E1　深左方向与更新幅值\n')
    for s in SCALES:
        rr=[ref[k,'both',s] for k in LEVELS]
        negative=next((r['stage'] for r in rr if r['cos_deep_left']<0),'未出现')
        split=next((k for k in LEVELS if (k,'2.8',s) in ref and
                    ref[k,'2.8',s]['cos_deep_left']*ref[k,'4.2',s]['cos_deep_left']<0),'未观察到')
        ratios=[b['SD_rms_deep_left']/a['SD_rms_deep_left'] for a,b in zip(rr,rr[1:])]
        j=int(np.argmax(ratios))
        first=[]
        for hz in BAND[:2]:
            first.append(next((k for k in LEVELS if (k,hz,s) in ref and ref[k,hz,s]['cos_deep_left']<0),'未观察到'))
        add(f"**{s[:2]}**　双带主链首次负向为 {negative}（{NAMES.get(negative,'无')}），两带首次异号为 {split}。"
            f"2.8 / 4.2 Hz 单带首次观测到负向分别为 {first[0]} / {first[1]}。"
            f"深左更新 RMS 最大相邻倍数出现在 {LEVELS[j]} → {LEVELS[j+1]}，由 {rr[j]['SD_rms_deep_left']:.4f} 增至 "
            f"{rr[j+1]['SD_rms_deep_left']:.4f} m/s，倍数 {ratios[j]:.3f}。\n")
    add('下表为负梯度对真模减当前模型的余弦。E0 共用峰值归一波形基准，E4b 仅存双带梯度，无法由总和唯一恢复单带。'
        'E5 单带来自 A，双带来自 C。双带等权合成后再做平滑、限幅和沉积层实际 RMS 10 m/s 的 SD 标定。ΔRMSE 为负表示改善。\n')
    add('|级别|尺度|2.8 Hz|4.2 Hz|双带或基准|左盐 2|深左 RMS m/s|浅深比|深左 ΔRMSE m/s|')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for s in SCALES:
        for k in ['E0','E1','E2','E3','E3b','E3bd','E4','E4d','E4b','E5']:
            r=ref[k,'both',s]
            cells=[f"{ref[k,h,s]['cos_deep_left']:+.4f}" if (k,h,s) in ref else '—' for h in BAND[:2]]
            add(f"|{k} {NAMES[k]}|{s[:2]}|{'|'.join(cells)}|{r['cos_deep_left']:+.4f}|{r['cos_left_salt2']:+.4f}|"
                f"{r['SD_rms_deep_left']:.4f}|{r['shallow_deep']:.2f}|{r['dRMSE_deep_left']:+.4f}|")
    add('\nE1 至 E3 依次为去直流解析 Morlet、平滑模值、高斯平均并应用源码的 1e−6 正下限。E3b 分箱，E4 加入共享观测质量归一，E4b 为完整 T，E5 为去偏散度。'
        '首次变号只定位沿该链的变化，不能排除前序算子作用。幅值未设暴涨阈值，用最大相邻倍数描述。浅深比为 450 < z < 2000 m 与 z ≥ 2500 m 实际更新 RMS 比。\n')
    add('## E1　分箱与隐式权重\n')
    add('E3bd 用每箱实际宽度独立反传，E4d 按要求沿用名义箱宽，因此密度支线最后一步还含尾箱口径变化。主链 E3b → E4 的质量口径保持一致。'
        '权重为 1/max(m,1e−6)²。源码在分箱前截断散射值，观测总质量自身按 1e−12 截断。偏移分箱右闭且首箱含零，权重排名按道数向上取整。\n')
    for hz,stats in result['mass'].items():
        q=check[hz]
        first,last=stats['groups'][-2:]
        add(f"- {hz} Hz 末箱 {q['tail_samples']} 点，补零 {q['pad_samples']} 点，实际宽度 {q['tail_s']:.3f} s。"
            f"末箱合成与观测质量不等 {stats['tail_unequal']} 道。总质量触及 1e−6 的道数 {stats['floor_count']}，"
            f"最大权重 / 中位数 {stats['weight']['max_over_p50']:.2f}。前 1% 和 5% 的权重份额分别为 "
            f"{first['weight_share']:.2%}、{last['weight_share']:.2%}，对应损失份额 {first['loss_share']:.2%}、{last['loss_share']:.2%}。")
    add('\n权重与损失集中度不能直接替代深左梯度贡献。\n')
    add('## E2　Oracle 上覆误差扫描\n')
    add('β=0 和 1 与 D 的纯深左及联合模型逐比特一致。深左误差固定。线性过零仅为相邻样本插值，不能确认区间内根数或推广到无真模先验的反演。\n')
    add('|目标|尺度|区域|β=0 / .25 / .5 / .75 / 1 余弦|单调性|翻转区间、过零估计和上覆 RMSE 范围 m/s|')
    add('|---|---|---|---|---|---|')
    for t in result['thresholds']:
        k,s,area=[t[x] for x in ('loss','smoothing','area')]
        values=' / '.join(f"{r['cos_'+area]:+.3f}" for r in result['beta'] if r['loss']==k and r['smoothing']==s)
        msg=[]
        for event in t['events']:
            lo,hi=event['left_overburden_rmse']
            msg.append(f"{event['beta']}，β≈{event['linear_zero']:.4f}，{lo:.2f}–{hi:.2f}")
        monotone=dict(flat='持平',nondecreasing='非降',nonincreasing='非升',nonmonotonic='非单调')[t['monotonicity']]
        add(f"|{k}|{s[:2]}|{area}|{values}|{monotone}|{'；'.join(msg) or '未见采样翻转'}|")
    add('\n四项耦合 C₄ = g联合 − g上覆 − g深左 + g真模。下表对照 D 三项式 C₃。比值为局部范数除以联合梯度范数，投影为负耦合梯度对局部恢复方向的有符号余弦贡献。\n')
    add('|目标|尺度|区域|真模 / 联合|C₃ 比值|C₄ 比值|C₃ 投影|C₄ 投影|')
    add('|---|---|---|---:|---:|---:|---:|---:|')
    for r in result['coupling']:
        add(f"|{r['loss']}|{r['smoothing'][:2]}|{r['area']}|{r['true_over_joint']:.3e}|{r['c3_over_joint']:.6f}|"
            f"{r['c4_over_joint']:.6f}|{r['c3_projection']:+.6f}|{r['c4_projection']:+.6f}|")
    add(f"\n加回真模梯度后，投影最大绝对改变量为 {max(abs(r['delta_projection']) for r in result['coupling']):.3e}。"
        '四项差仍包含正演与目标函数的联合非线性，无法单独归因。\n')
    add('## 范围和复核\n')
    add(f"合成真模、72 训练炮、≤6 km、14,368 道，固定真密度，未拟合留出炮。E4 首批逐带分箱逐比特一致，"
        f"损失及压力导数最大相对差 {max(max(x['value_rel'],x['adjoint_rel']) for x in check.values()):.3e}。"
        f"E4、E5 单带均值与双带在线梯度相对差 {info['reuse_qc']['E4']:.3e}、{info['reuse_qc']['E5']:.3e}。"
        f"真模 L2 复用 A 的 gate_frozen_l2，冻结记录下损失 {info['reuse_qc']['A_frozen_l2_loss']:.6g}。\n")
    add(f"19 项任务共 {result['passes']} 次全训练集梯度求导，BM 两个密度导数共享各自的正演。"
        f"从调度启动至两卡退出 {result['gpu']['through_gpu_s']:.1f} s，OOM 回退 {sum(x['fallback'] is not None for x in tasks.values())} 次。"
        '总耗时见 status.json。仅做单步诊断，未启动独立 E3 阶段或多步反演。')
    (R/'report_stage_e_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
