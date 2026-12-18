"""Stage A 输出。图中灰色或空白数值表示无方向或未定义。"""
from metrics import *
import matplotlib.pyplot as plt
from itertools import product

def heat(ax,values,x,y,title,limit=1.,fmt='.2f',size=8):
    """有符号二维量按对称范围绘图，返回颜色映射对象。"""
    a=np.array(values,dtype=float)
    im=ax.imshow(a,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    ax.set_xticks(range(len(x)),x,rotation=30,ha='right')
    ax.set_yticks(range(len(y)),y)
    ax.set_title(title,fontsize=11,pad=9)
    for (i,j),v in np.ndenumerate(a):
        if np.isfinite(v):
            ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=size,
                    color='white' if abs(v)>.62*limit else '#172732')
    return im

def finish(fig,name):
    """独立高清 PNG，布局为色标留出专用空间。"""
    fig.savefig(RESULTS/(name+'.png'),dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def figures(zero,shots,rows,matrices,tests):
    """用同一实测表生成四张图。不同物理量分别设置色标或坐标轴。"""
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    keys=['self_l2','self_ws','frozen_l2','frozen_ws']
    for col,(name,fields,title) in enumerate([
        ('true/start',['loss_ratio','raw_ratio','smooth_ratio'],'Gate 0 | true / start'),
        ('edge RMS',['iz140_139','ix0_1','ix680_679'],'Gate 0b | outer / adjacent RMS')]):
        labels=keys if col==0 else keys[2:]
        idx=np.arange(len(labels))
        for i,f in enumerate(fields):
            vals=[zero[k][f] if col==0 else zero[k]['edges'][f]['ratio'] for k in labels]
            ax[0,col].bar(idx+(i-1)*.24,vals,.23,label=f)
        ax[0,col].set_yscale('symlog',linthresh=1e-9 if col==0 else 1)
        ax[0,col].set_xticks(idx,labels)
        ax[0,col].set_title(title)
        ax[0,col].legend()
        ax[0,col].set_ylabel(name+' (symlog)')
    selected=[r for r in shots if 'band_energy_share' in r]
    for axis,data,labels in [(ax[1,0],selected,[str(f) for f in OLD]),(ax[1,1],shots,None)]:
        if labels:
            values=np.array([r['band_energy_share'] for r in data]).reshape(3,3).T
            tick=CHECK
            labels=[k+' Hz' for k in labels]
            axis.set_title('G2a | independent channel energy')
        else:
            labels=[f'{lo}-{hi} s' for lo,hi in zip(WINDOWS,WINDOWS[1:])]
            values=np.array([[r[f'energy_{lo}_{hi}'] for r in data] for lo,hi in zip(WINDOWS,WINDOWS[1:])])
            tick=[str(r['shot'])+' '+r['objective'] for r in data]
            axis.set_title('Holdout | adjoint energy by time')
        bottom=np.zeros(len(tick))
        for i,(label,v) in enumerate(zip(labels,values)):
            axis.bar(range(len(tick)),v,bottom=bottom,label=label,color=plt.cm.viridis(.12+.18*i))
            bottom+=v
        axis.set_xticks(range(len(tick)),tick,rotation=65 if len(tick)>3 else 0,ha='right')
        axis.set_ylim(0,1)
        axis.set_ylabel('Energy fraction')
        axis.legend(loc='upper left',bbox_to_anchor=(1.,1.))
    fig.suptitle(f"True-model replay  |  frozen relative waveform residual {zero['frozen_ws']['waveform_rel']:.4%}  |  holdouts excluded from training",fontsize=14)
    finish(fig,'01_replay_adjoint')

    groups=['G2a','G2b','G2a030','G2c','G2d','G2d030']
    regions=['sediment','left_overburden','deep','deep_left','gt800']
    fig,axes=plt.subplots(6,5,figsize=(17,18),layout='constrained')
    for i,group in enumerate(groups):
        for j,region in enumerate(regions):
            data=[r for r in matrices if r['group']==group and r['region']==region]
            fs=[r['fj'] for r in data[:3]]
            im=heat(axes[i,j],np.array([r['plain'] for r in data]).reshape(3,3),fs,fs,region if not i else '',size=9)
            if j==0:
                axes[i,j].set_ylabel(group,fontsize=12)
    fig.colorbar(im,ax=axes,shrink=.6,label='Cosine')
    fig.suptitle('Interband direction | smoothed gradient, no edge replacement | Hz',fontsize=15)
    finish(fig,'02_interband_cosine')

    names=['A0_l2','A0_l2_early5s','A0_ws','G2a','G2b','G2c','G2d','G2a030','G2d030',
           'G2a_0.001_early5s','G2a_0.03_early5s','G2d_0.001_early5s','G2d_0.03_early5s',
           'G2a_inv_sqrt_rho','G2a_inv_rho','G2d030_inv_rho','drop18','A6a','A6b','A6c','A6d',
           'A6_rho_smooth_l2','A6_rho_smooth_G2a','A6_rho_smooth_G2d030']
    fields=['sediment','core','left_overburden','left_mid','left_salt2','deep_left','deep_center','deep_right','gt400','gt800']
    delta=['gt800','400_800','gt400','gt800_left_overburden','gt800_deep_left','gt800_deep_right']
    fig,axes=plt.subplots(1,2,figsize=(19,13),layout='constrained')
    for j,cols in enumerate([fields,delta]):
        data=[[rows[k]['plain_'+('SD10_dRMSE_' if j else '')+col] for col in cols] for k in names]
        im=heat(axes[j],data,cols,names,['Smoothed descent cosine','SD | change in projected RMSE (m/s)'][j],
                np.max(np.abs(data)) or 1. if j else 1.,size=8)
        fig.colorbar(im,ax=axes[j],location='bottom',shrink=.7,pad=.04)
    fig.suptitle('A2 / A3 / A4 / A6    |    plain boundary    |    first-step RMS 10 m/s',fontsize=15)
    finish(fig,'03_directions_background')

    names=['A0_l2','A0_ws','G2b','G2c','G2d','G2a030','G2d030','G2a_inv_rho','drop18']
    fig,axes=plt.subplots(2,3,figsize=(19,10),layout='constrained')
    for j,field in enumerate(['shallow_deep','dRMSE_gt800','dRMSE_gt400']):
        data=np.array([[[tests[k,lab,opt,10.][field] for opt in OPT] for k in names] for lab in ['plain','bcond']],dtype=float)
        bound=float(np.nanmax(abs(data))) or 1.
        for i,label in enumerate(['plain','bcond']):
            im=heat(axes[i,j],data[i],list(OPT),names,label+' | '+['shallow / deep RMS','>800 m  dRMSE (m/s)','>400 m  dRMSE (m/s)'][j],bound)
            if j==0:
                im.set_cmap('Blues')
                im.set_clim(0,bound)
        fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.75,pad=.04)
    fig.suptitle('A5   |   calibrated first update, RMS 10 m/s   |   negative dRMSE means improvement',fontsize=15)
    finish(fig,'04_optimizer')

def report(o,probe,rows,tests,matrices):
    """依据实测值输出中文报告，将机制线索和单步证据的解释范围分开。"""
    flags=o['gates']
    verdict=lambda ok:'通过' if ok else '未通过'
    lines=['# Stage 0 单步解耦诊断','', '## 实测与验收','',
           f"titan 双 A10，72 炮、{probe['mask_count']} 条有效道。胜出组合 {probe['selected_pair']}。探测用时 {probe['seconds']:.1f} s，从探测到图表生成用时 {o['elapsed_seconds']:.1f} s，含中间准备时间。最大总显存 {o['peak_bytes']/2**20:.0f} MiB。",
           '','|批量 / 分段|热步 s|总显存峰值|梯度相对差|OOM|','|---|---:|---:|---:|---|']
    for c in probe['candidates']:
        lines.append(f"|{c['pair']}|{c.get('hot_seconds',0):.3f}|{c.get('peak',0):.2%}|{c.get('gradient_relative_l2',0):.3g}|{c['oom']}|")
    lines+=['','|门禁|结果|','|---|---|']
    for i,title in enumerate(['数值一致性','上覆层','宏观背景','深部风险与 L2'],1):
        lines.append(f"|{i} {title}|{verdict(flags['gate'+str(i)])}|")
    passed=[r for r in o['per_candidate'] if r['all_pass']]
    lines+=['',f"逐门列出是否存在达标候选。同一条件同时通过四门的组合共 {len(passed)} 个。详情见 gate_checks.csv。"]
    if passed:
        lines+=['通过组合涉及 '+ '、'.join(sorted({r['name'] for r in passed}))+'。']
    lines+=['','0a 以同目标初模的损失、原始和平滑梯度范数作分母，三项绝对比均 ≤ 1e-5 才通过。这是诊断判据，势的容差不能直接保证模型梯度误差。0b 仅报告幅值与尖峰。','',
            '|回放|损失|原始范数|平滑范数|损失比|原始比|平滑比|波形残差|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['self_l2','self_ws','frozen_l2','frozen_ws']:
        r=o['gate0'][name]
        lines.append('|'+name+'|'+ '|'.join(f'{r[k]:.5g}' for k in ['loss','raw_norm','smooth_norm','loss_ratio','raw_ratio','smooth_ratio','waveform_rel'])+'|')
    lines+=['',f"四次真模合成有效道逐字节相同为 {o['gate0']['same_d_true_32']}。"]
    for key in ['frozen_l2','frozen_ws']:
        r=o['gate0'][key]
        lines.append(f"{key} 真模梯度范数达到初模量级或更高为 {r['grad_ge_start']}。外圈/邻行列原始 RMS 比按底、左、右依次为 "+'、'.join(str(round(v['ratio'],3)) if v['ratio'] is not None else '未定义' for v in r['edges'].values())+'。')
    for key,r in o['online'].items():
        lines.append(f"{key} 离线合成与在线原始梯度相对 L2 差 {r['relative_l2']:.4g}。")
    lines+=['','## 方向与实际更新','',
            '下表采用原边界。余弦以真模减初模为参考。ΔRMSE 为沉积层标定 RMS 10 m/s 的 SD 首步结果，单位 m/s。','',
            '|目标|原始上覆|平滑上覆|深左|>400 m|>800 m|ΔRMSE >800 m|','|---|---:|---:|---:|---:|---:|---:|']
    for key in ['A0_l2','A0_l2_early5s','A0_ws','G2b','G2c','G2d','G2a030','G2d030',
                'G2a_0.001_early5s','G2a_0.03_early5s','G2d_0.001_early5s','G2d_0.03_early5s',
                'G2a_inv_sqrt_rho','G2a_inv_rho','drop18','A6a','A6b','A6c','A6d',
                'A6_rho_smooth_l2','A6_rho_smooth_G2a','A6_rho_smooth_G2d030']:
        lines.append('|'+key+'|'+'|'.join(f'{rows[key][k]:+.4f}' for k in ['raw_left_overburden','plain_left_overburden','plain_deep_left','plain_gt400','plain_gt800','plain_SD10_dRMSE_gt800'])+'|')
    lines+=['','|目标与边界|首步|浅深 RMS 比|深左 RMS|ΔRMSE >800 m|下降|','|---|---|---:|---:|---:|---|']
    for key,label,kind in product(['A0_l2','A0_ws'],['plain','bcond'],OPT):
        r=tests[key,label,kind,10.]
        lines.append(f"|{key} {label}|{kind}|{r['shallow_deep']:.3f}|{r['rms_deep_left']:.3f}|{r['dRMSE_gt800']:+.4f}|{r['descent']}|")
    lines+=['','## 独立留出炮','']
    for shot in CHECK:
        a=[r for r in o['holdout'] if r['shot']==shot]
        ws=next(r for r in a if r['objective']=='G2a')
        parts=[r for r in a if 'band_energy_share' in r]
        lines.append(f"炮 {shot}，G2a 尾波占 {ws['late_6_9']:.2%}，前序参考 {ws['reference_late']:.1%}。1.8/2.8/4.2 Hz 伴随源范数依次为 "+' / '.join(f"{r['adj_norm']:.3g}" for r in parts)+'。')
    ws=rows['A0_ws']
    tail=sum(o['recipes']['A0_ws']['fractions'][-2:])
    cross=[r['plain'] for r in matrices if r['group']=='G2a' and r['region']=='left_overburden' and r['fi']<r['fj']]
    lines+=['','## 机制推断与待验证假设','',
            f"训练炮 G2a 的 6–9 s 伴随源能量占 {tail:.2%}。左上覆层三对分频余弦范围 {min(cross):+.3f} 至 {max(cross):+.3f}。分带相消的方向证据"+('存在。' if min(cross)<0 else '不足。'),
            f"边界预处理使 G2a 深左平滑方向余弦从 {ws['plain_deep_left']:+.4f} 变为 {ws['bcond_deep_left']:+.4f}。这是 boundary gradient conditioning 对照，不能据此认定 AD 错误。"]
    for region in ['left_overburden','deep_left','gt800']:
        raw,sm=ws['raw_'+region],ws['plain_'+region]
        ad=tests['A0_ws','plain','Adam',10.]['cos_'+region]
        tag='原始梯度已反向' if raw<0 else '平滑后首次反向' if sm<0 else 'Adam 首步首次反向' if ad<0 else '三环节均无负余弦'
        lines.append(f"{region} 的原始、平滑、Adam 余弦为 {raw:+.4f}、{sm:+.4f}、{ad:+.4f}，{tag}。")
    lines+=['','### 单变量与交互对照','',
            '以下均为后组减前组。余弦取原边界平滑梯度，ΔRMSE 的差取标定 SD 10 m/s 的 >800 m 背景。正余弦差表示方向改善，负误差差表示首步背景改善。','',
            '|因素|前组 → 后组|上覆余弦差|深左余弦差|>800 m 余弦差|ΔRMSE 差 (m/s)|','|---|---|---:|---:|---:|---:|']
    contrasts=[('参考 ρ','G2a','G2b'),('参考 ρ','G2c','G2d'),('通带','G2a','G2c'),('通带','G2b','G2d'),
               ('去 1.8 Hz','G2a','drop18'),('逆 ρ 权重','G2a','G2a_inv_rho'),
               ('固定 1.8 Hz 降 ρ','A6a','A6b'),('固定 1.8 Hz 降 ρ','A6c','A6d'),
               ('固定 1.8 Hz 提高幅值下限','A6a','A6c'),('固定 1.8 Hz 提高幅值下限','A6b','A6d'),
               ('密度误差','A0_l2','A6_rho_smooth_l2'),('密度误差','G2a','A6_rho_smooth_G2a'),
               ('密度误差','G2d030','A6_rho_smooth_G2d030')]
    for key in ['G2a','G2d']:
        contrasts.extend([('提高幅值下限',key,key+'030'),('早窗',key,key+'_0.001_early5s'),
                          ('早窗',key+'030',key+'_0.03_early5s'),
                          ('早窗内提高幅值下限',key+'_0.001_early5s',key+'_0.03_early5s')])
    for factor,a,b in contrasts:
        diff=[rows[b]['plain_'+k]-rows[a]['plain_'+k] for k in ['left_overburden','deep_left','gt800','SD10_dRMSE_gt800']]
        lines.append(f'|{factor}|{a} → {b}|'+ '|'.join(f'{v:+.4f}' for v in diff)+'|')
    lines+=['','对照仅分辨给定初模附近的方向、幅值及实际首步背景误差。单炮尾波占比和分带余弦不足以单独判定因果。跨初模、迭代恢复和实测资料适用性仍待验证。若门禁 1 未通过，合成消融仅作探索性证据。','',
            '## 计算口径','',
            'G2a/b 用原通带，G2c/d 用新通带，a/c 的参考 ρ 为 0.035，b/d 为 0.025。030 指幅值下限 0.03。改变参考 ρ 后五个 ε 均不变的核验结果为 '+str(all(r['epsilon_unchanged'] for r in o['calibration'].values()))+'。',
            'A6a/c 沿用标定 ρ=1.555555… s²，b/d 仅覆盖为 0.667 s²，c/d 用 0.03 幅值下限。历史 S1a 的 1.5 s² 仅作参考，不能作为通用阈值。单带锁定 J、ε、σ_f、分箱及质量归一化。',
            '物理密度进入体积模量和交错网格浮力，路径与行号见 probe_a10_report.json。固定真密度观测、合成沉积层平滑 100 m 的三组为密度建模误差敏感性诊断。',
            '门禁 2/3 在相同边界下要求左上覆和两档长波平滑余弦分别为正且严格优于 A0_ws。门禁 4 对全深部及左中右分别比较负余弦幅度和实际更新反向投影 RMS，均不增加，且至少一个核心方向或 ΔRMSE 优于同窗 L2。下降条件单列。浅深比采用 450<z<2000 与 z≥2500 m。',
            '正交 DCT-II 在完整沉积矩形上分带后逆变换再分区，ΔE 定义为均方误差变化，ΔRMSE 为均方根误差变化，均按更新后减更新前。负值表示改善。尾窗末点计入。单带能量占比不含交叉项，另报有符号投影贡献。',
            '仅单步，未触发阶段 B。']
    (RESULTS/'report_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
