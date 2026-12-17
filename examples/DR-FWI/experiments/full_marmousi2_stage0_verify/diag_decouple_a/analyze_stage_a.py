"""只读载入单步缓存，在 CPU 上合成、投影、评价并出图。"""
import csv
from metrics import *
from run_task import queues,single
from itertools import product
from collections import defaultdict

GROUPS={'G2a':(.035,OLD,False),'G2b':(.025,OLD,False),'G2c':(.035,NEW,False),
        'G2d':(.025,NEW,False),'G2a030':(.035,OLD,True),'G2d030':(.025,NEW,True),
        'drop18':(.035,OLD[1:],False)}
BC=['plain','bcond']
MODES=['equal','inv_sqrt_rho','inv_rho']

def csv_out(name,rows):
    """以各记录键的并集为表头，原子发布 UTF-8 CSV。"""
    path=RESULTS/name
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def load(key):
    """按任务名校验缓存和炮索引，返回元数据与数组。"""
    meta=read_json(CACHE/(key+'.json'))
    path=CACHE/(key+'.npz')
    require(meta['task_id']==key and meta['sha256']==sha256(path),'缓存损坏 '+key)
    expected=[int(key.split('_')[0][4:])] if key.startswith('shot') else TRAIN
    require(meta['indices']==expected,'炮集合不一致 '+key)
    with np.load(path) as f:
        return meta,dict(f)

def holdout():
    """三炮独立统计。单带能量分母为三带独立平方范数之和，另报投影交叉项。"""
    rows=[]
    for shot,x in zip(CHECK,[800,2200,13400]):
        keys=['l2','G2a',*map(str,OLD),'G2a030','G2d030']
        data={k:load(f'shot{shot}_{k}') for k in keys}
        adj={k:v[1]['adjoint'].astype(float) for k,v in data.items()}
        a=adj['G2a']
        parts=[adj[str(f)] for f in OLD]
        combo=sum(parts)/3
        band_energy=sum(norm(p)**2 for p in parts)
        for k,(meta,arr) in data.items():
            g=arr['g_raw'].astype(float)
            row=dict(shot=shot,x_m=x,objective=k,adj_norm=norm(adj[k]),loss=meta['loss'],
                     late_6_9=sum(meta['fractions'][-2:]),adj_l2_cos=cos(adj[k],adj['l2']),
                     adj_combo_error=ratio(norm(combo-a),norm(a)) if k=='G2a' else None,
                     reference_late={3:.537,10:.645,66:.373}[shot] if k=='G2a' else None)
            if k in list(map(str,OLD)):
                row.update(band_energy_share=norm(adj[k])**2/band_energy,
                           band_norm_share=norm(adj[k])/sum(map(norm,parts)),
                           band_signed_share=float(np.vdot(adj[k]/3,a))/norm(a)**2,
                           reference_norm={'1.8':66900,'2.8':20000,'4.2':9370}[k] if shot==3 else None)
            for lo,hi,frac in zip(WINDOWS,WINDOWS[1:],meta['fractions']):
                row[f'energy_{lo}_{hi}']=frac
            for lo,hi in [(1,2.5),(2.5,4),(4,6),(6,9)]:
                idx=slice(round(lo/DT),round(hi/DT) if hi<9 else NT)
                row[f'adj_cos_{lo}_{hi}']=cos(adj[k][idx],adj['l2'][idx])
            # 单边频谱按 Parseval 加权，补充物理频率能量占比，区别于 Morlet 通道。
            spectrum=(abs(np.fft.rfft(adj[k],axis=0))**2).sum(axis=1)
            spectrum[1:]*=2
            hz=np.fft.rfftfreq(NT,DT)
            for lo,hi in [(0,1.5),(1.5,2.3),(2.3,3.5),(3.5,4.5),(4.5,251)]:
                row[f'fft_{lo}_{hi}']=float(spectrum[(hz>=lo)&(hz<hi)].sum()/spectrum.sum())
            for label,u in [('raw',-g),('plain',-conditioned(g,False)[1]),('bcond',-conditioned(g,True)[1])]:
                row.update({label+'_'+k:v for k,v in direction(u,True).items()})
            rows.append(row)
    csv_out('holdout_shots.csv',rows)
    return rows

def replay(meta,grads):
    """以同目标初模归一化 0a/0b，报告真模外圈和对应初模外圈，均无边界替换。"""
    out={}
    digests=set()
    for r,kind in product(['self','frozen'],['l2','ws']):
        name='gate_'+r+'_'+kind
        base='A0_'+kind
        m=meta[name]
        digests.add(m['d_true_32_sha256'])
        g,g0=grads[name],grads[base]
        sm,sm0=conditioned(g,False)[1],conditioned(g0,False)[1]
        ratios=[abs(m['loss'])/meta[base]['loss'],norm(g)/norm(g0),norm(sm)/norm(sm0)]
        edges=spikes(g)
        out[r+'_'+kind]=dict(loss=m['loss'],raw_norm=norm(g),smooth_norm=norm(sm),
            loss_ratio=ratios[0],raw_ratio=ratios[1],smooth_ratio=ratios[2],
            waveform_rel=0. if r=='self' else m['relative_waveform_l2'],edges=edges,
            smooth_edges=spikes(sm),initial_edges=spikes(g0),grad_ge_start=max(ratios[1:])>=1,
            outer_exceeds_inner=[k for k,v in edges.items() if v['outer']>v['inner']],
            passed=max(ratios)<=1e-5 if r=='self' else None)
    out['same_d_true_32']=len(digests)==1
    out['passed_0a']=len(digests)==1 and all(out['self_'+k]['passed'] for k in ['l2','ws'])
    return out

def compose(meta,grads):
    """严格按单带损失及梯度做归一化线性组合，检查锁参及在线误差。"""
    check={}
    for f in (*OLD,2.5,3.2):
        p,q=[meta[single(ref,f)]['bands'][0] for ref in (.035,.025)]
        check[str(f)]=dict(epsilon_unchanged=p['epsilon']==q['epsilon'],high=p,low=q)
    aliases={'A6a':single(.035,1.8),'A6c':single(.035,1.8,True)}
    for alias,original in aliases.items():
        grads[alias]=grads[original]
        meta[alias]=dict(meta[original],alias_of=original)
    orig=meta['A6a']['bands'][0]
    for name in ['A6a','A6b','A6c','A6d']:
        expect=dict(orig,rho=.667 if name in ['A6b','A6d'] else orig['rho'],
                    amplitude_floor=.03 if name in ['A6c','A6d'] else .001)
        require(meta[name]['bands']==[expect] and meta[name]['sigma_f_hz']==[.45],name+' 锁参异常')
    channels={}
    for key,(ref,fs,high) in GROUPS.items():
        ids=[single(ref,f,high) for f in fs]
        channels[key]=ids
        bands=[meta[i]['bands'][0] for i in ids]
        for mode in MODES:
            name=key if mode=='equal' else key+'_'+mode
            w=weights(bands,mode)
            grads[name]=sum(a*grads[i] for a,i in zip(w,ids))
            meta[name]=dict(loss=sum(float(a)*meta[i]['loss'] for a,i in zip(w,ids)),
                            weights=w.tolist(),bands=bands,components=ids,mode=mode)
    online={}
    for off,on in [('G2a','A0_ws'),('G2a_inv_rho','A4_inv_rho')]:
        diff=grads[off]-grads[on]
        online[off]=dict(relative_l2=norm(diff)/norm(grads[on]),
                         smooth_relative_l2=norm(conditioned(diff,False)[1])/norm(conditioned(grads[on],False)[1]),
                         loss_relative=abs(meta[off]['loss']/meta[on]['loss']-1))
    return check,channels,online

def summarize(meta,grads,channels):
    """输出原始与两种边界路径的方向、下降检验、更新及分带矩阵。"""
    rows=[]
    sweep=[]
    smooth={}
    tests={}
    for key,g in grads.items():
        band=meta[key].get('bands',[])
        row=dict(name=key,loss=meta[key]['loss'],norm_raw=norm(g),weights=str(meta[key].get('weights',[])),
                 freq_hz=str([p['frequencies'][0] for p in band]),rho_s2=str([p['rho'] for p in band]))
        if len(band)==1:
            row.update({k:band[0][k] for k in ['J','epsilon','rho','time_bin','amplitude_floor','mass_floor']})
        row.update({'raw_'+k:v for k,v in direction(-g).items()})
        arrays=dict(g_raw=g)
        # 仅多带候选和 L2 作五优化器扫描，其余诊断单带和密度对照只附标定 SD。
        candidate=(key.startswith(('G2','drop18','A0_')) and key!='G2a')
        for label in BC:
            c,s=conditioned(g,label=='bcond')
            smooth[key,label]=s
            arrays['g_smooth_'+label]=s
            if label=='bcond':
                arrays['g_bcond']=c
                arrays['g_smooth']=s
            prefix=label+'_'
            row.update({prefix+k:v for k,v in direction(-s).items()})
            for tag,u in [('pre',c),('smooth',s)]:
                dot=-float(np.vdot(g,u))
                row[prefix+tag+'_dot']=dot
                row[prefix+tag+'_descent']=dot<0
            row[prefix+'norm_smooth']=norm(s)
            if key.startswith('gate_'):
                continue
            for opt,target in product(OPT if candidate else ['SD'],[10.,8.] if candidate else [10.]):
                rec=dict(name=key,conditioning=label,**update(g,s,opt,target))
                if target==10. and opt=='SD':
                    for k,v in rec.items():
                        if k.startswith(('dE_','dRMSE_','cos_','rms_')) or k in ('descent','shallow_deep'):
                            row[prefix+'SD10_'+k]=v
                if candidate:
                    sweep.append(rec)
                    tests[key,label,opt,target]=rec
        save_npz(RESULTS/'gradients'/(key+'.npz'),**arrays)
        rows.append(row)
    csv_out('stage_a_summary.csv',rows)
    # 优化器长表保留全部分区，并在同行并列关键控制变量便于横向核查。
    for r in sweep:
        for label in BC:
            alt=tests[r['name'],label,r['optimizer'],r['target']]
            for k in ['shallow_deep','dot','descent','dRMSE_gt400','dRMSE_gt800','cos_left_overburden','rms_deep']:
                r[label+'_'+k]=alt[k]
    csv_out('optimizer_offline_sweep.csv',sweep)
    matrices=[]
    for group,ids in channels.items():
        if group=='drop18':
            continue
        fs=GROUPS[group][1]
        for i,j in product(range(3),repeat=2):
            for region in ['sediment','left_overburden','deep','deep_left','gt800']:
                row=dict(group=group,fi=fs[i],fj=fs[j],region=region)
                for label in BC:
                    a,b=[smooth[ids[n],label] for n in (i,j)]
                    if region=='gt800':
                        a,b=dct(a)[BAND[region]],dct(b)[BAND[region]]
                    else:
                        a,b=a[REG[region]],b[REG[region]]
                    row[label]=cos(a,b)
                matrices.append(row)
    csv_out('interband_cosine.csv',matrices)
    return {r['name']:r for r in rows},tests,matrices

def gates(rows,tests,zero,online):
    """同边界、优化器及目标 RMS 配对判定，不把不同候选拼成总通过。"""
    gate1=zero['passed_0a'] and all(v['relative_l2']<1e-6 for v in online.values())
    checks=[]
    for (key,label,opt,target),u in tests.items():
        if key.startswith('A0_'):
            continue
        prefix=label+'_'
        ws=rows['A0_ws']
        l2='A0_l2_early5s' if 'early' in key else 'A0_l2'
        row=rows[key]
        v=tests['A0_ws',label,opt,target]
        gate2=row[prefix+CORE[0]]>max(0.,ws[prefix+CORE[0]])
        gate3=all(row[prefix+k]>max(0.,ws[prefix+k]) for k in CORE[1:])
        # 深部反向风险按负余弦和实际更新在错误方向上的 RMS 投影分别检查。
        risk={}
        for region in RISK:
            neg=max(0.,-row[prefix+region])
            neg0=max(0.,-ws[prefix+region])
            harm=max(0.,-u['cos_'+region])*u['rms_'+region]
            harm0=max(0.,-v['cos_'+region])*v['rms_'+region]
            risk[region]=dict(negative_cos=neg,baseline=neg0,reverse_m_s=harm,baseline_m_s=harm0,
                              ok=neg<=neg0 and harm<=harm0)
        better=[k for k in CORE if row[prefix+k]>rows[l2][prefix+k]]
        better_update=[k for k in CORE if u['dRMSE_'+k]<tests[l2,label,opt,target]['dRMSE_'+k]]
        gate4=all(r['ok'] for r in risk.values()) and bool(better or better_update)
        checks.append(dict(name=key,conditioning=label,optimizer=opt,target=target,gate1=gate1,
                           gate2=gate2,gate3=gate3,gate4=gate4,risk=risk,l2_comparator=l2,
                           beats_l2_cos=better,beats_l2_dRMSE=better_update,descent=u['descent'],
                           all_pass=gate1 and gate2 and gate3 and gate4))
    flags={k:any(r[k] for r in checks) for k in ['gate1','gate2','gate3','gate4','all_pass']}
    csv_out('gate_checks.csv',checks)
    return flags,checks

def main():
    """全部队列成功才汇总，计算完成后退出。"""
    from present import figures,report
    probe=read_json(RESULTS/'probe_a10_report.json')
    require(probe['passed'] and sha256(FROZEN/'models_and_geometry.npz')==
            probe['fingerprints']['models_and_geometry.npz'],'指纹或探测异常')
    meta,grads={},{}
    for key in ['A0_ws',*queues()[0],*queues()[1]]:
        if key.startswith('shot'):
            continue
        meta[key],arr=load(key)
        require(meta[key]['pair']==probe['selected_pair'],'批量/分段混用')
        grads[key]=arr['g_raw'].astype(float)
    peak=max(m['peak_bytes'] for m in meta.values())
    shots=holdout()
    zero=replay(meta,grads)
    check,channels,online=compose(meta,grads)
    rows,tests,matrices=summarize(meta,grads,channels)
    flags,checks=gates(rows,tests,zero,online)
    figures(zero,shots,rows,matrices,tests)
    all_peak=max(peak,*[read_json(CACHE/(k+'.json'))['peak_bytes'] for k in queues()[1] if k.startswith('shot')],
                 *[c[tag]['peak_bytes'] for c in probe['candidates'] for tag in ['warmup','hot'] if tag in c])
    output=dict(gate0=zero,gates=flags,per_candidate=checks,online=online,calibration=check,
                holdout=shots,selected_pair=probe['selected_pair'],peak_bytes=all_peak,
                elapsed_seconds=time.time()-probe['start_epoch'],finished=now(),
                recipes=meta,source_audit=probe['source_audit'],stage_b=False)
    report(output,probe,rows,tests,matrices)
    save_json(RESULTS/'gate0_and_stage_a.json',output)
    print(now(),flags,'END no further stages')

if __name__=='__main__':
    main()
