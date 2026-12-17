"""Stage C 的物理诊断图与报告，只使用实测表。"""
from common_c import *
import matplotlib.pyplot as plt

S0='S0_none'
S3='S3_wide'
SM=[S0,'S1_weak','S2_med',S3]
OFF=['6','11','shell']
NAMES={'drop18':'WS drop18','l2_peak':'L2','A0_ws':'WS original'}
AP={'6':'0–6 km','11':'0–11 km','shell':'6–11 km only'}
COLOR={'drop18':'#ad4928','l2_peak':'#14658c','A0_ws':'#6b498b'}
PALETTE=['#165a79','#e28239','#784f92','#229578','#9b4224']
REGIONS=['sediment','core','left_overburden','left_mid','deep','deep_left','deep_center','deep_right','left_salt2','high']
LABEL={'sediment':'Sediment','core':'Core','left_overburden':'Left overburden','left_mid':'Left middle',
       'deep':'Deep','deep_left':'Deep left','deep_center':'Deep center','deep_right':'Deep right',
       'left_salt2':'Left salt 2','high':'High velocity','gt400':'>400 m','gt800':'>800 m'}
SETS=[(k,o) for k in LOSSES for o in ['6','11']]+[('A0_ws','6')]
BANDS=['gt400','200_400','lt200']

def label(k,o):
    """目标名称和孔径描述。"""
    return NAMES[k]+'  /  '+AP[o]

def save(fig,name):
    """独立高清图，按图外图例及色标扩展边界，原子发布。"""
    path=RESULTS/(name+'.png')
    fig.savefig(path.with_suffix('.tmp'),dpi=240,format='png',bbox_inches='tight',facecolor='white')
    path.with_suffix('.tmp').replace(path)
    plt.close(fig)

def matrix(fig,ax,arr,x,y,title,unit,bound):
    """对称色标无截断，色标独占各自的布局行。"""
    im=ax.imshow(arr,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto',interpolation='nearest')
    for (i,j),v in np.ndenumerate(arr):
        ax.text(j,i,f'{v:+.3f}' if unit=='Cosine' else f'{v:+.2f}',ha='center',va='center',
                fontsize=8.5,color='white' if abs(v)>.58*bound else '#122231')
    ax.set_xticks(range(len(x)),x,rotation=34,ha='right')
    ax.set_yticks(range(len(y)),y)
    ax.set_title(title,loc='left',pad=10)
    fig.colorbar(im,ax=ax,location='bottom',shrink=.75,pad=.035,aspect=45,label=unit)

def fig1(rows):
    """C1：同口径比较 6 种 M0 梯度、实际首步和浅深比。"""
    fig=plt.figure(figsize=(16,15),layout='constrained')
    grid=fig.add_gridspec(3,2,height_ratios=[1.5,1.5,1])
    arms=[(k,o) for k in LOSSES for o in OFF]
    cols=REGIONS+['gt400','gt800']
    y=[label(k,o) for k,o in arms]
    for i,key in enumerate(['cos_','dRMSE_']):
        a=np.array([[rows[0,k,o,S3][key+r] for r in cols] for k,o in arms])
        matrix(fig,fig.add_subplot(grid[i,:]),a,[LABEL[r] for r in cols],y,
               ['A    Descent direction after 75 × 150 m smoothing','B    SD first step at 10 m/s sediment RMS'][i],
               ['Cosine','Change in RMSE (m/s)   |   negative = improvement'][i],1. if i==0 else abs(a).max())
    ax=fig.add_subplot(grid[2,0])
    x=np.arange(len(y))
    for i,s in enumerate([S0,S3]):
        ax.bar(x+(i-.5)*.38,[rows[0,k,o,s]['shallow_deep'] for k,o in arms],.36,
               label=['Raw','75 × 150 m'][i],color=PALETTE[i])
    ax.set_xticks(x,[v.replace('  /  ','\n') for v in y],rotation=28,ha='right')
    ax.set_title('C    Shallow / deep gradient RMS',loc='left')
    ax.axhline(1,color='0.4',ls=':')
    ax.legend()
    ax=fig.add_subplot(grid[2,1])
    zones=['left_overburden','deep','deep_left','deep_right','left_salt2','high']
    for i,k in enumerate(LOSSES):
        ax.bar(x+(i-.5)*.38,[rows[0,k,'shell',S0]['shell_over_6_'+r] for r in zones],.36,
               label=NAMES[k],color=COLOR[k])
    ax.set_xticks(x,[LABEL[r] for r in zones],rotation=28,ha='right')
    ax.set_title('D    Raw gradient RMS   /   shell divided by 0–6 km',loc='left')
    ax.axhline(1,color='0.4',ls=':')
    ax.legend()
    fig.suptitle('C1     Aperture and the added offsets    |    M0 linear    |    72 training shots',fontsize=16)
    save(fig,'01_c1_offset_6_vs_11km')

def fig2(rows):
    """C2：以剩余误差为参考的方向演化，逐初模对应自身真值残差。"""
    fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    zones=['left_overburden','deep_left','left_salt2','high','deep_right','gt800']
    for ax,r in zip(axes.flat,zones):
        for k,o in SETS[:4]:
            ax.plot(range(3),[rows[m,k,o,S3]['cos_'+r] for m in range(3)],
                    color=COLOR[k],linestyle='-' if o=='6' else '--',marker='o' if o=='6' else 's',
                    lw=2.1,ms=6,label=label(k,o))
        ax.set_xticks(range(3),['M0\nLinear','M1\n600 m','M2\n250 m'])
        ax.set_ylim(-1,1)
        ax.set_title(LABEL[r],loc='left')
        ax.set_ylabel('Descent cosine')
        ax.axhline(0,color='#374344',lw=.9)
        ax.grid(alpha=.15)
    fig.suptitle('C2     Local descent alignment    |    75 × 150 m smoothing    |    M1 and M2 use oracle information',fontsize=15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False)
    save(fig,'02_c2_init_basin_oracle')

def fig3(rows,split):
    """C3：左右两列分别对应深左与第二盐层，比较四档方向、频带贡献和局部能量。"""
    fig,axes=plt.subplots(3,2,figsize=(16,14),layout='constrained')
    for j,r in enumerate(['deep_left','left_salt2']):
        ax=axes[0,j]
        for i,(k,o) in enumerate(SETS):
            ax.plot(range(4),[rows[0,k,o,s]['cos_'+r] for s in SM],
                    color=COLOR[k],linestyle='-' if o=='6' else '--',marker=['o','s','^','v','D'][i],
                    lw=2,label=label(k,o))
        ax.set_ylim(-1,1)
        ax.set_title(LABEL[r]+'   /   smoothing sensitivity',loc='left')
        ax.set_xticks(range(4),['Raw','25 × 50','50 × 100','75 × 150'])
        ax.set_xlabel('Gaussian sigma, z × x (m)')
        ax.set_ylabel('Descent cosine')
        ax.axhline(0,color='0.25',lw=.8)
        ax.grid(alpha=.18)
        tab={(d['loss'],d['offset'],d['band']):d for d in split if d['region']==r}
        for n,(field,title) in enumerate([('cos_vs_remaining','Projected gradient vs. remaining error'),
                                          ('energy_share_local_bands','Local component energy share')],1):
            ax=axes[n,j]
            x=np.arange(len(SETS))
            for i,band in enumerate(BANDS):
                ax.bar(x+(i-1)*.26,[tab[k,o,band][field] for k,o in SETS],.25,
                       color=PALETTE[i],label=['>400 m','200–400 m','<200 m'][i])
            ax.set_xticks(x,[label(k,o).replace('  /  ','\n') for k,o in SETS],rotation=18,ha='right')
            ax.set_ylim(-1 if n==1 else 0,1)
            ax.set_ylabel('Cosine' if n==1 else 'Fraction of summed band energies')
            ax.set_title(LABEL[r]+'   /   '+title,loc='left')
            ax.axhline(0,color='0.25',lw=.8)
            ax.grid(axis='y',alpha=.18)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=5,frameon=False)
    fig.legend(*axes[1,0].get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False)
    fig.suptitle('C3     Raw gradient decomposition    |    global sediment DCT-II before regional restriction',fontsize=15)
    save(fig,'03_c3_smoothing_and_dct')

def figures(rows,split):
    """不重算正演，按同一组数据表绘制三图。"""
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig1(rows)
    fig2(rows)
    fig3(rows,split)

def report(rows,summary):
    """中文诊断报告。区分配对测量、机制解释和下一阶段的建议条件。"""
    qc=summary['qc']
    lag=summary['lag']
    split=summary['dct_decomp']
    meta=summary['tasks']
    lookup={(d['loss'],d['offset'],d['region'],d['band']):d for d in split}
    def cell(m,k,o,r,s=S3):
        """返回区域下降余弦和实际首步误差变化。"""
        a=rows[m,k,o,s]
        return f"{a['cos_'+r]:+.3f} / {a['dRMSE_'+r]:+.4f}"
    def aligned(m,k,o):
        """用于建议的方向和实际改善同时成立条件，不作为新训练门禁。"""
        a=rows[m,k,o,S3]
        return all(a['cos_'+r]>0 and a['dRMSE_'+r]<0 for r in ['deep_left','left_salt2','gt800'])
    acceptable=[label(k,o) for k,o in SETS[:4] if aligned(0,k,o)]
    positive=[MODELS[m]+' '+o+' km' for m in [1,2] for o in ['6','11']
              if all(rows[m,'drop18',o,S3]['cos_'+r]>0 for r in ['deep_left','left_salt2'])]
    n_fallback=sum(r['fallback'] is not None for r in meta.values())
    text=['# Stage C 单步诊断','',
          '## 复核与适用范围','',
          f"72 训练炮，12 留出炮完全排除。≤6 km、≤11 km、(6,11] km 分别为 14,368、21,568、7,200 道。13 份有效 FP32 梯度，回退 {n_fallback} 次，成功任务最大总显存 {max(r['peak_bytes'] for r in meta.values())/2**20:.0f} MiB。",
          f"原始梯度相对 L2 差为 WS 壳层可加性 {qc['shell_additivity']:.3e}，阶段 A 对照 drop18 {qc['drop18']:.3e}、L2 {qc['A0_l2']:.3e}。三项均要求 <1e-6，"+('全部通过。' if qc['passed'] else '未全部通过，差分结论仅供排查。'),
          '表中方向为负梯度对真模减当前初模的余弦。斜线后为限幅后沉积层 RMS 标定到 10 m/s 的 SD 首步 ΔRMSE，单位 m/s，负值表示改善。主表使用 S3，S0 为原始方向。没有进行第二步或任何留出拟合。','',
          '## C1　孔径与新增远偏移','',
          '|M0 目标与孔径|上覆层|全深部|深左|左盐 2|高速体|>800 m|',
          '|---|---:|---:|---:|---:|---:|---:|']
    for k in LOSSES:
        for o in OFF:
            text.append('|'+label(k,o)+'|'+'|'.join(cell(0,k,o,r) for r in
                    ['left_overburden','deep','deep_left','left_salt2','high','gt800'])+'|')
    text+=['','**扩大孔径优先改善了高速体，未解决深左问题。** 两种目标的高速体方向在 S3 下都由负转正。drop18 上覆层和长波误差降幅增加，全深部误差增幅减小，但深左与左盐 2 仍反向。L2 在左盐 2 由正转负，深左改善接近零。壳层单独标定到 10 m/s 后的误差变化不可与近孔径直接相加。']
    text+=['','下表为未平滑梯度。幅值随有效道数变化，只在同一目标函数内比较。','',
           '|目标|区域|≤6 km RMS|≤11 km RMS|壳层 / 近孔径 RMS|≤6 → ≤11 km 余弦|壳层余弦|',
           '|---|---|---:|---:|---:|---:|---:|']
    for k in LOSSES:
        a,b,c=[rows[0,k,o,S0] for o in OFF]
        for r in ['deep','deep_left','high']:
            text.append(f"|{k}|{r}|{a['rms_'+r]:.3e}|{b['rms_'+r]:.3e}|{a['shell_over_6_'+r]:.3f}|{a['cos_'+r]:+.3f} → {b['cos_'+r]:+.3f}|{c['cos_'+r]:+.3f}|")
    text+=['']
    for k in LOSSES:
        a,b=[rows[0,k,o,S3] for o in ['6','11']]
        change=b['dRMSE_deep_left']-a['dRMSE_deep_left']
        text.append(f"{k} 扩孔径使深左首步 ΔRMSE 再变化 {change:+.3f} m/s。"+
                    ('扩孔径后深左误差仍增加。' if b['dRMSE_deep_left']>=0 else '扩孔径后深左误差降低。'))
    text+=['','两种目标的 S3 梯度夹角余弦按 ≤6 / ≤11 / 壳层顺序为 '+
           '，'.join(r+' '+' / '.join(f"{rows[0,'drop18',o,S3]['ws_l2_cos_'+r]:+.3f}" for o in OFF)
                   for r in ['deep_left','high','left_overburden'])+'。','']
    for key,title in [('6000','近孔径'),('11000','新增壳层')]:
        q=lag[key]
        text.append(f"{title}中可匹配 {q['matched']}/{q['total']} 道，未匹配 {q['unmatched']} 道。达到半周期的 {q['risk']} 道，占匹配道 {q['risk_over_matched']:.2%}、全部有效道 {q['risk_over_all']:.2%}。")
    diff=lag['11000']['risk_over_matched']-lag['6000']['risk_over_matched']
    text+=['',f"壳层匹配道的半周期风险率变化 {diff*100:+.2f} 个百分点。复用 M0 正演，每道取最强观测散射事件 ±0.20 s，局部归一化相关搜索 ±0.25 s。剔除越界、端点峰和相关 <0.7 的匹配，按 Hann 窗能量中值频率检验 2f|τ|≥1。多事件误配及未匹配道可能产生选择偏差，不能仅凭该比例确认或排除跳周。",'',
           '## C2　Oracle 收敛域','',
           '**M1、M2 使用真模先验，只用于局部收敛域机理诊断。不能据此宣称无先验反演占优。** 初始误差按 RMSE / bias 列示，单位 m/s。','',
           '|初模|沉积层|上覆层|深左|左盐 2|高速体|','|---|---:|---:|---:|---:|---:|']
    for name in MODELS:
        reg=summary['initial'][name]['regions']
        text.append('|'+name+'|'+'|'.join(f"{reg[r]['rmse']:.2f} / {reg[r]['bias']:+.2f}" for r in
                   ['sediment','left_overburden','deep_left','left_salt2','high'])+'|')
    text+=['','|目标与孔径|区域|M0 线性|M1 600 m|M2 250 m|','|---|---|---:|---:|---:|']
    for k,o in SETS[:4]:
        for r in ['deep_left','left_salt2']:
            text.append('|'+label(k,o)+'|'+r+'|'+'|'.join(cell(m,k,o,r) for m in range(3))+'|')
    text+=['','drop18 在两种孔径下、两个 Oracle 初模中的深左及左盐 2 均未翻正，S0 也如此。M1 的左盐 2 初始误差甚至超过 M0。M2 虽显著减小该区初始误差，方向仍为负。',
           ('这支持方向对初始背景敏感。' if positive else '这两档初模改善尚不足以同时修复两个区域的方向。')+
           '初模与剩余误差的空间结构同步变化。单步结果不能唯一归因于收敛域，也不能证明目标函数存在固有多事件匹配缺陷。','',
           '## C3　方向反转来自哪里','',
           '|M0 目标|原始|弱|中|宽|原始 >400 m 余弦|宽平滑外圈贡献|宽平滑内部贡献|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,o in SETS:
        d=lookup[k,o,'deep_left','gt400']
        text.append('|'+label(k,o)+'|'+'|'.join(f"{rows[0,k,o,s]['cos_deep_left']:+.4f}" for s in SM)+
                   f"|{d['cos_vs_remaining']:+.4f}|{d['edge_cos_contribution']:+.4f}|{d['interior_cos_contribution']:+.4f}|")
    text+=['','在 6 km 的原三带 WS 和 drop18 中，深左原始方向及 >400 m 分量均已为负。宽平滑强化了已有反向。将同一平滑算子按底行与两侧最外列、其余像素线性分解，两组外圈对 S3 余弦均贡献正值，未支持最外圈扩散制造反向的解释。此分解不能排除更宽的边界带影响。','',
           '分波长先投影整个沉积层再截区。主余弦参照完整局部剩余误差，同波段参照另列。局部截取破坏正交性，故同时列分量能量占三带能量之和、相对原场能量及交叉项。','',
           '## Stage D 条件判断','']
    if not qc['passed']:
        text.append('建议暂缓。先定位未过的数值一致性检查。')
    else:
        text.append('建议候选至少在 M0 的深左、左盐 2 和 >800 m 三项上同时方向为正、首步误差下降。满足此建议条件的组合为 '+
                    ('、'.join(acceptable) if acceptable else '无')+'。'+
                    ('可优先复核这些组合的事件匹配和深右风险。' if acceptable else '暂缓直接推进多步验证。')+
                    'Oracle 单独翻正不满足该条件。')
    text+=['','不建议仅凭扩孔径或减弱平滑将 drop18 直接推进多步。进入 Stage D 前应以无真模先验的初模复核左盐层与深左方向，并确认上覆层与长波收益仍在。6 km L2 仅作为对照，单步通过不代表持续恢复。']
    if (D/'logs/attempt1/gpu_status.json').exists():
        text+=['','运行说明：首次两卡各完成一项求导后，保存前因缺少清理函数退出。已保留失败日志，修复后重新计算两项。完整队列共 13 份结果，仅统计成功批次。']
    text+=['','以上为合成数据的确定性配对差异，未做统计显著性检验。没有启动 Stage D。']
    (RESULTS/'report_stage_c_zh.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
