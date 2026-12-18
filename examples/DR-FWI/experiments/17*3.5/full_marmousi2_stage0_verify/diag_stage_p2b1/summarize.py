"""只读分析原始梯度，以 Stage E/F 的区域、DCT-II 和限幅 SD10 标定。"""
import csv
import math
import matplotlib.pyplot as plt
from run_p2b1_2d import *

ORDER = [L2,CW,WS,PL,P2,P4,SM]
SHORT = dict(zip(ORDER,['L2','CW-L2','WS-dUOT','PS2-L2','PS2','PS4','Smooth']))
SHORT.update({QUARTER:'PS2 ε/4',DENS:'PS2-L2 density'})
COLORS = dict(zip(ORDER+[QUARTER,DENS],['#252932','#4c74ae','#aa5711','#8a65a4','#047866',
                                       '#d43a4a','#778928','#207dbb','#a0928c']))
MODELS = [M0,B0,B1,S3]
LABEL = dict(zip(MODELS,['M0 linear','Oracle β = 0','Oracle β = 1','Small S3']))
OUT = ['01_p2b1_1d_timeshift_polarity_noise.png','02_p2b1_2d_full_m0_and_j1.png',
       '03_p2b1_2d_small_fastbody_and_slices.png']


def rows_csv(name,rows):
    """原子保存完整行，未定义项保留空值。"""
    p = R/name
    tmp = p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as fh:
        writer = csv.DictWriter(fh,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(p)


def old_ws_power(m):
    """全尺寸原 WS 的 q_pred 三窗份额读取自 P2a 对角项。"""
    file = 'p2a_m0_windows.csv' if m==M0 else 'p2a_oracle_windows.csv'
    group = {M0:'M0_WS_dUOT',B0:'oracle_J0_q0',B1:'oracle_J1_q1'}[m]
    with (D.parent/'diag_stage_p2a/results'/file).open(encoding='utf-8-sig') as src:
        vals = {r['window']:float(r['q_pred_energy_share']) for r in csv.DictReader(src)
                if r['group_id']==group and r['region']=='sediment' and r['smoothing']=='S0_none'}
    return [vals[k] for k in ('w1','w2','w3')]


def metrics(m,k,g,loss,scale,data):
    """由原始梯度计算负梯度与真误差余弦、限幅更新和变化量，单位 m/s。"""
    small = m==S3
    if small:
        v = data['data']['start'].astype(float)
        truth = data['data']['truth'].astype(float)
        reg,long = f.small_regions(truth),f.small_dct_masks()
        u = -f.smooth_small(g,scale)
        delta,alpha = f.sd_calibrated(v,u,reg['sediment'],f.BOUNDS_SMALL,37)
        sigmas = f.SCALES_SMALL[scale]
    else:
        v,truth = f.V_FULL[m].astype(float),f.TRUE_FULL
        reg,long = f.REG_FULL,f.e.LONG
        u = -f.e.smooth(g,scale)
        delta,alpha = f.e.sd(v,u)
        sigmas = [0,0] if scale==f.e.S0 else [3,6]
    err = truth-v
    row = dict(model=m,method=k,smoothing=scale,sigma_z_cells=sigmas[0],sigma_x_cells=sigmas[1],
               loss=loss,sd_scale=alpha,source='archive' if k in BASELINES else 'P2b1')
    for name,mask in reg.items():
        row['cos_'+name] = f.cos(u[mask],err[mask])
        row['rms_'+name] = f.rms(delta[mask])
        row['dRMSE_'+name] = f.rms((err-delta)[mask])-f.rms(err[mask])
    e,h,d = [f.dctn(z[37 if small else 19:],type=2,norm='ortho') for z in (err,u,delta)]
    for name in ['gt400','gt800']:
        mask = long[name]
        row['cos_'+name] = f.cos(h[mask],e[mask])
        row['rms_'+name] = f.norm(d[mask])/math.sqrt(d.size)
        row['dRMSE_'+name] = (f.norm((e-d)[mask])-f.norm(e[mask]))/math.sqrt(e.size)
    return row,u/f.rms(u[reg['sediment']])


def analyze():
    """汇总 11 个新任务和 12 个基线，返回 S3 对比索引和左翼切片。"""
    data = f.load_small_training()
    index,slices,records = {},{},[]
    for m in MODELS:
        small = m==S3
        ids = data['ids']-1 if small else f.TRAIN_FULL
        jobs = [k for queue in PLAN.values() for model,k in queue if model==m]
        powers = {} if small else {WS:old_ws_power(m)}
        meta = {}
        for k in jobs:
            meta[k] = read_json(file_for(m,k).with_suffix('.json'))
            powers.update(meta[k]['energy'])
        for scale in ([f.S0_SMALL,f.S3_SMALL] if small else f.SCALES_FULL):
            cache = {}
            for k in BASELINES+jobs:
                g,loss = load_gradient(m,k,ids)
                r,u = metrics(m,k,g,loss,scale,data)
                q = np.asarray(powers[k],float)
                shares = q/q.sum()
                require(abs(shares.sum()-1)<1e-10 and (shares>=0).all(),'能量')
                r.update(q0_3=shares[0],q3_6=shares[1],q6_9=None if small else shares[2],
                         record_end_s=5.5 if small else 9.,density_loss=meta.get(k,{}).get('density_loss'))
                cache[k] = r
                if scale!=f.e.S0:
                    index[m,k] = r
                    if m==M0:
                        slices[k] = u[:,:321]
            for k,r in cache.items():
                for name in ['deep','deep_left']:
                    r['gain_vs_PS2_L2_'+name] = (r['rms_'+name]/cache[PL]['rms_'+name] if PL in cache else None)
                    r['ratio_vs_WS_'+name] = r['rms_'+name]/cache[WS]['rms_'+name]
                records.append(r)
    require(len(records)==46,'2D 数量')
    rows_csv('p2b1_2d_full_m0_and_oracle.csv',[r for r in records if r['model']!=S3])
    rows_csv('p2b1_2d_small_s3.csv',[r for r in records if r['model']==S3])
    return index,slices,records


def finish(fig,i):
    """以 300 dpi 输出高清图及独立图例。"""
    fig.savefig(R/OUT[i],dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def plot1(rows):
    """两套子波的时移、局部、极性、5 dB 噪声。曲线共用各自的干净峰值。"""
    fig,axes = plt.subplots(2,4,figsize=(19,8),layout='constrained')
    for i,size in enumerate(BIN):
        group = [r for r in rows if r['size']==size and r['method']!=DENS]
        ax,b,c,d = axes[i]
        for j,r in enumerate(group):
            k = r['method']
            path = G/(size+'_'+k+'.npz')
            require(sha256(path)==r['sha256'],'曲线哈希')
            with np.load(path) as ar:
                t,y = ar['t'],ar['loss']
                for a,sel in [(ax,abs(t)<=1),(b,abs(t)<=.05)]:
                    a.plot(t[sel]*1000 if a==b else t[sel],y[sel]/y.max(),color=COLORS[k],
                           label=SHORT[k],lw=1.6,ls='--' if k in (SM,QUARTER) else '-')
                val = r['polarity']/float(y.max())
                c.barh(j,val,color=COLORS[k])
                c.text(val,j,f' {val:.3g}',va='center',fontsize=9)
                drift = ar['snr5_shifts']*1000
                d.scatter(drift,j+np.linspace(-.21,.21,10),color=COLORS[k],s=16)
        for a in (c,d):
            a.set_yticks(range(len(group)),[SHORT[r['method']] for r in group])
            a.invert_yaxis()
        c.set_xlim(right=c.get_xlim()[1]*1.22)
        ax.set_ylabel(('Full  1.5–4.5 Hz' if i==0 else 'Small  2.5–8.5 Hz')+'\nLoss / clean max')
        ax.set_xlabel('Time shift (s)')
        b.set_xlabel('Time shift (ms)')
        c.set_xlabel('ΔL / clean max')
        d.set_xlabel('Offset of minimum (ms)')
        d.axvline(0,color='0.4',lw=.8)
        for a in axes[i]:
            a.grid(alpha=.17)
    for a,title in zip(axes[0],['Single event','Near alignment','Polarity reversal','5 dB   /   10 seeds']):
        a.set_title(title,fontweight='bold')
    axes[0,0].legend(fontsize=8,ncol=2)
    finish(fig,0)


def plot2(idx):
    """全尺寸对比，余弦统一色标，RMS 与 ΔRMSE 分列数轴。"""
    fig,axes = plt.subplots(3,3,figsize=(17,11),layout='constrained',width_ratios=[2.4,1,1])
    areas = ['sediment','core','left_overburden','deep','deep_left','left_salt2','deep_right','high','gt400','gt800']
    labels = ['Sed.','Core','L. ovb','Deep','Deep L','Salt 2','Deep R','High','>400','>800']
    for i,m in enumerate(MODELS[:3]):
        a,b,c = axes[i]
        keys = [k for k in ORDER if (m,k) in idx]
        z = np.asarray([[idx[m,k]['cos_'+r] for r in areas] for k in keys],float)
        im = a.imshow(z,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
        for (j,l),v in np.ndenumerate(z):
            a.text(l,j,f'{v:+.2f}' if np.isfinite(v) else 'n/a',ha='center',va='center',
                   color='white' if abs(v)>.58 else '#202020',fontsize=9)
        a.set_xticks(range(len(labels)),labels)
        a.set_yticks(range(len(keys)),[SHORT[k] for k in keys])
        a.set_title(LABEL[m]+'    /    S3 direction cosine',fontweight='bold')
        for axis,name,title in [(b,'rms_deep_left','Deep left   /   update RMS'),(c,'dRMSE_gt800','>800 m   /   ΔRMSE')]:
            axis.barh(range(len(keys)),[idx[m,k][name] for k in keys],color=[COLORS[k] for k in keys])
            axis.set_ylim(len(keys)-.5,-.5)
            axis.set_yticks([])
            axis.set_xlabel('m/s')
            axis.axvline(0,color='0.3',lw=.8)
            axis.grid(axis='x',alpha=.25)
            axis.set_title(title)
    for col in [1,2]:
        low = min(a.get_xlim()[0] for a in axes[:,col])
        high = max(a.get_xlim()[1] for a in axes[:,col])
        for a in axes[:,col]:
            a.set_xlim(low,high)
    fig.colorbar(im,ax=axes[:,0],shrink=.7,label='Cosine')
    finish(fig,1)


def plot3(idx,slices):
    """小尺度方向与更新，附 M0 全沉积层 RMS 归一的负梯度，共用对称色标。"""
    fig,axes = plt.subplots(3,3,figsize=(16,11),layout='constrained')
    keys = [k for k in ORDER if (S3,k) in idx]
    for a,key,title in zip(axes[0],['cos_deep','cos_fast_body','rms_deep'],
                           ['Deep cosine','Fast body cosine','Deep update RMS (m/s)']):
        a.barh(range(len(keys)),[idx[S3,k][key] for k in keys],color=[COLORS[k] for k in keys])
        a.set_yticks(range(len(keys)),[SHORT[k] for k in keys])
        a.invert_yaxis()
        a.axvline(0,color='0.3',lw=.8)
        if key.startswith('cos'):
            a.set_xlim(-1,1)
        a.grid(axis='x',alpha=.25)
        a.set_title('Small S3   /   '+title)
    limit = max(abs(slices[k]).max() for k in keys)
    for a,k in zip(axes[1:].flat,keys):
        im = a.imshow(slices[k],extent=(-.0125,8.0125,3.5125,-.0125),cmap='RdBu_r',
                      vmin=-limit,vmax=limit,aspect='auto',interpolation='nearest')
        a.set_title('Full M0   /   '+SHORT[k])
        a.set_xlabel('x (km)')
        a.set_ylabel('z (km)')
    fig.colorbar(im,ax=axes[1:],label='−S3 gradient / sediment RMS',shrink=.9)
    finish(fig,2)


def first_part():
    """发布 1D 图、门禁与阶段性结论，保留所有原始曲线。"""
    part = read_json(R/'part1.json')
    rows = part['rows']
    plot1(rows)
    ix = {(r['size'],r['method']):r for r in rows}
    lines = ['# P2b-1 极性分通道目标函数检验','','## 1D 机理与数值门禁','']
    for tol,checks in part['gate']['checks'].items():
        lines.append(f"- 求解容差 {tol}，六组最大方向导数相对误差 {max(r['max_relative'] for r in checks):.3g}，"
                     f"最大自回放绝对损失 {max(abs(r['replay']) for r in checks):.3g}，最大梯度范数 "
                     f"{max(r['grad_norm'] for r in checks):.3g}。通过 {sum(r['passed'] for r in checks)}/6。")
    lines += ['','按授权以 1e-9 复核决定放行。1D 曲线与 2D 使用 1e-5，不能据复核宣称生产梯度达到 1e-6。'
              '随机相位道与含精确零样点的道各测三个单位方向，FP64 中心差分步长 1e-6。'
              '硬分解在零取 ReLU 次梯度 0，平滑正支在零斜率 0.5，单通道底座为 0.0005。'
              '只有进入对数传输时对归一质量使用原生 1e-12 保护。','',
              '|尺度|方法|全宽 s|周期数|相对 L2|局部极小数|曲率|反极性 ΔL|5 dB 平均绝对漂移 ms|',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        s,k = r['size'],r['method']
        ratio = r['width_s']/ix[s,L2]['width_s']
        lines.append(f"|{s}|{SHORT[k]}|{r['width_s']:.3f}|{r['width_T0']:.2f}|{ratio:.2f}×|"
                     f"{r['local_minima']}|{r['curvature']:.4g}|{r['polarity']:.4g}|{1000*r['snr5_mae_s']:.2f}|")
    lines += ['','冻结子波零延拓，峰值居中。主周期取零填充频谱峰的倒数。全宽取 ±1 s 内从 0 向左右逐样点严格递增的连通区间，'
              '触及边界时仅为下界。局部极小含内部全局极小，曲率按原采样间隔计算。各目标单位和尺度不同，曲率绝对值不可直接排名。',
              '','等幅双事件仅移动第二个事件，在 ±半间距内按 10 ms 采样。安全窗要求损失严格外增、第二事件导数指向回正且幅值超过第一事件。'
              '串扰比为全扫描内第一、第二事件时间导数绝对峰值之比。带限噪声加在观测端，按整道能量设 SNR，种子 1234–1243。'
              '极小值在 ±1 s 按 10 ms 扫描，±20 ms 内使用原采样。详见 CSV 与 cache_grads 中各道曲线。','']
    for s in BIN:
        a,b = ix[s,P2],ix[s,SM]
        for k in (P2,P4):
            row = ix[s,k]
            lines.append(f"- {s} {SHORT[k]} 的 0.4 / 0.8 s 双事件安全窗全宽分别为 "
                         f"{row['gap400_width_s']:.3f} / {row['gap800_width_s']:.3f} s，"
                         f"串扰峰值比分别为 {row['gap400_cross_ratio']:.3g} / {row['gap800_cross_ratio']:.3g}，"
                         f"反极性处梯度范数为 {row['polarity_grad']:.3g}。")
        lines.append(f"- {s} 平滑底座对照与硬 PS2 的全宽分别为 {b['width_s']:.3f} / {a['width_s']:.3f} s，"
                     f"反极性 ΔL 为 {b['polarity']:.4g} / {a['polarity']:.4g}，"
                     f"5 dB 平均绝对漂移为 {1000*b['snr5_mae_s']:.2f} / {1000*a['snr5_mae_s']:.2f} ms。")
    if not part['passed']:
        lines += ['','数值门禁未通过，停止于 2D 前。']
    else:
        lines += ['','1D 已完成，2D 结果待汇总。']
    return part,ix,lines


def report(ix,lines,idx):
    """按实测数值逐方案判断，区分方向、幅度与首步误差变化。"""
    lines = lines[:-1]+['## 2D 单步结果','',
        '表中为 S3 平滑负梯度与真模减初模的余弦。限幅后沉积层实际更新 RMS 为 10 m/s，ΔRMSE 为更新后减更新前，负值表示改善。'
        'S0、所有区域及伴随能量见两份 CSV。Oracle 两端同时改变敏感核与残差，仅反映联合表现，不能单独归因于 J。','',
        '|模型|目标|深左|左盐2|深部|高速体|深左 RMS|深部 RMS|深部 ΔRMSE|>800 m ΔRMSE|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v):
        """未定义方向显示为空缺。"""
        return '—' if v is None else f'{v:+.4f}'
    for (m,k),r in idx.items():
        lines.append(f"|{LABEL[m]}|{SHORT[k]}|"+'|'.join(fmt(r.get(a)) for a in
                     ['cos_deep_left','cos_left_salt2','cos_deep','cos_fast_body','rms_deep_left','rms_deep',
                      'dRMSE_deep','dRMSE_gt800'])+'|')
    lines += ['','Stage F 的 −0.3304 为 MW-L2 的 fast_body，WS-dUOT 为 −0.0483，其 deep 为 +0.4037。'
              '全尺寸 72 训练炮、≤6 km，小尺度 48 训练炮。Oracle 无 PS2-L2 单步，未推算其增益。'
              'PS2-L2 的密度附报按实际尾箱宽度折算损失，不另求速度梯度。'
              'q 为预处理反传后的伴随源，窗为 [0,3)、[3,6)、[6,9] s。小尺度截止 5.5 s，第三窗无采样。'
              '全尺寸 WS 三窗来自 P2a，其余由同批记录求得。','']
    verdict = ['## 联合判读','']
    for k in (P2,P4):
        ratios = [ix[s,k]['width_s']/ix[s,L2]['width_s'] for s in BIN]
        wsrat = [ix[s,k]['width_s']/ix[s,WS]['width_s'] for s in BIN]
        a,b,c,h = [idx[m,k] for m in MODELS]
        positive = all(row['cos_'+reg]>0 for row in (a,b,c) for reg in ('deep_left','left_salt2'))
        gain = [a['gain_vs_PS2_L2_deep_left'],h['gain_vs_PS2_L2_deep']]
        base = idx[S3,WS]
        flags = []
        if any(ix[s,k]['polarity']<=0 for s in BIN):
            flags.append('存在反极性损失不增的频带')
        if min(ratios)<=1:
            flags.append('至少一套子波吸引域未超过 L2')
        if not positive:
            flags.append('全尺寸深左或左盐 2 仍有非正方向')
        if h['cos_fast_body']<=0:
            flags.append('小尺度高速体未翻正')
        if h['cos_deep']<base['cos_deep']:
            flags.append('小尺度深部余弦低于原 WS')
        if min(gain)<=1:
            flags.append('相对 PS2-L2 的更新放大未同时保留')
        result = '未同时满足，'+'、'.join(flags) if flags else '方向与相对增益均满足，两个频带的宽度均超过 L2'
        verdict.append(f"- **{SHORT[k]}** {result}。全尺寸、小尺度宽度分别为 L2 的 {ratios[0]:.2f}、{ratios[1]:.2f} 倍，"
                       f"为 WS 的 {wsrat[0]:.2f}、{wsrat[1]:.2f} 倍。M0 深左和小尺度深部更新相对 PS2-L2 为 "
                       f"{gain[0]:.2f}、{gain[1]:.2f} 倍，相对原 WS 为 {a['ratio_vs_WS_deep_left']:.2f}、"
                       f"{h['ratio_vs_WS_deep']:.2f} 倍。小尺度高速体 ΔRMSE {h['dRMSE_fast_body']:+.4f} m/s。")
    verdict += ['','宽度以实测倍数描述，未指定显著性阈值。联合判读采用两端及 M0 区域余弦均正、'
                '高速体翻正、小尺度深部余弦不低于原 WS、相对 PS2-L2 的两处更新均放大。'
                '更新大不保证误差下降，合成数据单步不代表多步反演或实测资料恢复。','']
    smooth = idx[M0,SM]
    lines.append(f"平滑底座在 M0 的深左余弦为 {smooth['cos_deep_left']:+.4f}，硬 PS2 为 "
                 f"{idx[M0,P2]['cos_deep_left']:+.4f}。相应深左 ΔRMSE 为 {smooth['dRMSE_deep_left']:+.4f} 和 "
                 f"{idx[M0,P2]['dRMSE_deep_left']:+.4f} m/s。")
    return lines[:2]+verdict+lines[2:]


def publish(final):
    """先发布 1D，双卡均完成后再发布完整图表与中文报告。"""
    if not final:
        part,ix,lines = first_part()
        doc = dict(inputs=read_json(R/'inputs.json'),part1=part,stage='part1',report_lines=lines)
    else:
        doc = read_json(R/'p2b1_summary.json')
        part = doc['part1']
        ix = {(r['size'],r['method']):r for r in part['rows']}
        idx,slices,records = analyze()
        plot2(idx)
        plot3(idx,slices)
        lines = report(ix,doc.pop('report_lines'),idx)
        doc.update(stage='completed',rows_2d=records,
                   tasks=[read_json(file_for(m,k).with_suffix('.json')) for q in PLAN.values() for m,k in q])
    save_json(R/'p2b1_summary.json',doc)
    tmp = R/'report.tmp'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    tmp.replace(R/'report_p2b1_zh.md')


if __name__=='__main__':
    publish(sys.argv[1]=='final')
