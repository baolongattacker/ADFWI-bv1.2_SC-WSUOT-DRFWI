"""Stage E 确定性离线分析。只读取已完成的梯度和特征统计。"""
from common_e import *
import csv

def table(name,rows):
    """按记录字段并集原子发布 CSV，未定义量留空。"""
    path=R/name
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def load_tasks(cfg):
    """核验新旧缓存、实际任务数和质量统计，补齐双带均值，返回 FP64 分析梯度。"""
    g,hashes,qc=reuse()
    require(hashes==cfg['gradient_sha256'] and qc==cfg['reuse_qc'] and
            sha256(G/'beta_models.npz')==cfg['beta_models_sha256'],'输入变化')
    for p,h in cfg['source_sha256'].items():
        require(sha256(p)==h,p)
    tasks={}
    traces={}
    for i,queue in enumerate(QUEUES):
        for key,m,k,b in queue:
            rec=read_json(G/(key+'.json'))
            path=G/(key+'.npz')
            require([rec[x] for x in ['key','model','kind','band']]==[key,m,k,b]
                    and rec['uuid']==cfg['cards'][str(i)]['uuid'] and rec['valid_traces']==14368
                    and sha256(path)==rec['sha256'],key)
            tasks[key]=rec
            with np.load(path) as f:
                np.testing.assert_array_equal(f['train_indices'],TRAIN)
                require(float(f['loss'])==rec['loss'],key)
                if b is None:
                    g[m,k]=f['g_raw'].astype(float)
                else:
                    hz=BAND[b]
                    g[k,hz]=f['g_raw'].astype(float)
                    if k=='E3b':
                        g['E3bd',hz]=f['g_density'].astype(float)
                        traces[hz]={x:f[x] for x in ['mass','ws_trace_loss','shot','receiver','offset','tail_a','tail_b','mass_l2']}
    check=tasks['E3b_bm_f2p8']['check']
    require(len(tasks)==19 and len(check)==2 and all(max(r['value_rel'],r['adjoint_rel'])<1e-6 for r in check.values()),'E4 复核')
    for i,hz in enumerate(BAND[:2]):
        g['E4d',hz]=g['E4',hz]/BIN[i]
    for level in ['E1','E2','E3','E3b','E3bd','E4d']:
        g[level,'both']=(g[level,'2.8']+g[level,'4.2'])/2
    for k in OBJECTIVES:
        g[beta_key(0),k],g[beta_key(1),k]=g[L,k],g[J,k]
    return g,tasks,traces

def mass_stats(traces,tasks):
    """按频带统计观测质量、隐式权重和损失份额。偏移距右闭，前百分位按道数向上取整。"""
    summary={}
    rows=[]
    with np.load(FROZEN/'models_and_geometry.npz') as ar:
        offsets=abs(ar['source_x'][TRAIN,None]-ar['receiver_x'][None,:])*25
    ii,jj=np.nonzero(offsets<=6000)
    for i,hz in enumerate(BAND[:2]):
        t=traces[hz]
        np.testing.assert_array_equal(t['shot'],np.array(TRAIN)[ii])
        np.testing.assert_array_equal(t['receiver'],jj)
        np.testing.assert_array_equal(t['offset'],offsets[ii,jj])
        mass,loss,off=[t[k].astype(float) for k in ('mass','ws_trace_loss','offset')]
        floor=BANDS[i]['mass_floor']
        weight=1/np.maximum(mass,floor)**2
        require(len(mass)==14368 and np.isfinite(weight).all() and loss.sum()>0,'有效道统计')
        suffix=hz.replace('.','p')
        ref=read_json(PREV/'cache_grads'/f'D1_wsl2_6km_f{suffix}.json')['loss']
        err=abs(float(loss.sum())/ref-1)
        require(err<1e-6,'与 Stage D WS-L2 道损失不闭合')
        q={name:float(val) for name,val in zip(['min','p01','p05','p50','p95','p99','max'],
                                                 np.percentile(mass,[0,1,5,50,95,99,100]))}
        w={name:float(val) for name,val in zip(['p50','p95','p99','max'],np.percentile(weight,[50,95,99,100]))}
        w['max_over_p50']=w['max']/w['p50']
        ranked=np.argsort(-weight,kind='stable')
        groups={'all':ranked}
        for lo,hi in [(0,1000),(1000,2500),(2500,4500),(4500,6000)]:
            groups[f'{lo}-{hi}m']=np.flatnonzero((off<=hi)&((off>lo) if lo else off>=0))
        for p in [1,5]:
            groups[f'top{p}%']=ranked[:math.ceil(len(mass)*p/100)]
        parts=[]
        for name,ix in groups.items():
            part=dict(group=name,n=int(len(ix)),weight_share=float(weight[ix].sum()/weight.sum()),
                      loss_share=float(loss[ix].sum()/loss.sum()),loss_sum=float(loss[ix].sum()),
                      weight_sum=float(weight[ix].sum()))
            parts.append(part)
            rows.append(dict(hz=hz,**part,**{'mass_'+k:v for k,v in q.items()},**{'weight_'+k:v for k,v in w.items()},
                             mass_floor=floor,floor_count=int((mass<=floor).sum()),loss_rel_D=err))
        for col in ['weight_share','loss_share']:
            require(abs(sum(x[col] for x in parts[1:5])-1)<1e-10,'偏移距分箱未闭合')
        rec=tasks['E3b_bm_f'+suffix]
        tail=t['tail_a'].astype(float)-t['tail_b']
        summary[hz]=dict(mass=q,weight=w,floor=floor,floor_count=int((mass<=floor).sum()),
             obs_mass_clamp_count=int((mass<=1e-12).sum()),loss_rel_D=err,groups=parts,
             tail_mass_nonzero_obs=int(np.count_nonzero(t['tail_b'])),tail_unequal=int(np.count_nonzero(tail)),
             tail_density_correction=.5*float(np.dot(tail,tail))*(1/((NT%BANDS[i]['time_bin'] or BANDS[i]['time_bin'])*DT)-1/BIN[i]),
             density_loss=rec['density_loss'],nominal_density_loss=rec['loss']/BIN[i])
        r=summary[hz]
        require(abs((r['nominal_density_loss']+r['tail_density_correction'])/r['density_loss']-1)<1e-6,'尾箱密度不闭合')
    return summary,rows

def measure(v,g):
    """与 C/D 一致。方向为负梯度对真模减本模型，SD 含限幅，单位 m/s。"""
    v=v.astype(float)
    error=TRUE-v
    dv,scale=sd(v,-g)
    r=dict(sd_scale=scale,step_rms=rms(dv[SED]),clip_fraction=float(np.mean(((v-scale*g<900)|(v-scale*g>4800))[SED])))
    for k,m in REGIONS.items():
        r['cos_'+k]=cos(-g[m],error[m])
        r['rms_'+k]=rms(g[m])
        r['initial_rmse_'+k]=rms(error[m])
        r['bias_'+k]=-float(error[m].mean())
        r['SD_rms_'+k]=rms(dv[m])
        r['dRMSE_'+k]=rms((error-dv)[m])-rms(error[m])
    r['SD_rms_shallow']=rms(dv[REG['shallow']])
    r['shallow_deep']=div(r['SD_rms_shallow'],r['SD_rms_deep'])
    r['shallow_deep_left']=div(r['SD_rms_shallow'],r['SD_rms_deep_left'])
    U,E,H=dct(-g),dct(error),dct(dv)
    require(abs(norm(U)/norm(g)-1)<1e-10,'DCT Parseval')
    for k in ['gt400','gt800']:
        m=LONG[k]
        r['cos_'+k]=cos(U[m],E[m])
        r['dRMSE_'+k]=(norm((E-H)[m])-norm(E[m]))/math.sqrt(E.size)
    return r

def cascade(g):
    """八级主链和两条密度对照。E0 为共用参考，E4b 无独立频带缓存，不推算分量。"""
    rows=[]
    deltas=[]
    for s in SCALES:
        sm={(a,b):smooth(v,s) for (a,b),v in g.items() if a in NAMES}
        metrics={}
        for a in [*LEVELS,'E3bd','E4d']:
            for hz in BAND:
                if (a,hz) not in sm:
                    continue
                r=measure(V[M0],sm[a,hz])
                metrics[a,hz]=r
                rows.append(dict(stage=a,objective=NAMES[a],band=hz,smoothing=s,**r))
        for a,b in [*zip(LEVELS,LEVELS[1:]),('E3','E3bd'),('E3bd','E4d')]:
            for hz in BAND:
                src='both' if a=='E0' else hz
                if (a,src) not in sm or (b,hz) not in sm:
                    continue
                x,y=sm[a,src],sm[b,hz]
                r1,r2=metrics[a,src],metrics[b,hz]
                row=dict(before=a,after=b,band=hz,smoothing=s,
                         deep_left_update_factor=div(r2['SD_rms_deep_left'],r1['SD_rms_deep_left']))
                for k in r1:
                    if k.startswith(('cos_','dRMSE_','SD_rms_','shallow_deep')):
                        row['delta_'+k]=None if r1[k] is None or r2[k] is None else r2[k]-r1[k]
                for k,m in REGIONS.items():
                    row['gradient_cos_'+k]=cos(x[m],y[m])
                xx,yy=dct(x),dct(y)
                for k in ['gt400','gt800']:
                    row['gradient_cos_'+k]=cos(xx[LONG[k]],yy[LONG[k]])
                deltas.append(row)
    return rows,deltas

def flips(rr,area):
    """按相邻采样异号定位区间，线性插值仅作粗估。精确零单列。"""
    values=[r['cos_'+area] for r in rr]
    changes=np.diff(values)
    monotone='flat' if np.all(changes==0) else 'nondecreasing' if np.all(changes>=0) else 'nonincreasing' if np.all(changes<=0) else 'nonmonotonic'
    events=[]
    for i,y in enumerate(values):
        if y==0:
            j=i
            zero=BETAS[i]
        elif i+1<len(values) and y*values[i+1]<0:
            j=i+1
            zero=BETAS[i]-y*(BETAS[j]-BETAS[i])/(values[j]-y)
        else:
            continue
        events.append(dict(beta=[BETAS[i],BETAS[j]],linear_zero=zero,cosine=[y,values[j]],
             left_overburden_rmse=[rr[k]['initial_rmse_left_overburden'] for k in (i,j)],
             left_overburden_bias=[rr[k]['bias_left_overburden'] for k in (i,j)]))
    return dict(monotonicity=monotone,events=events)

def oracle(g):
    """Oracle 扫描及 β=1 的联合梯度分解。归一前做四项差，投影到同一局部恢复方向。"""
    old=read_json(PREV/'results/stage_d_summary.json')['d2']
    ref={(r['model'],r['loss'],r['smoothing']):r for r in old if r['offset']=='6'}
    rows=[]
    coupling=[]
    thresholds=[]
    for s in SCALES:
        for k in OBJECTIVES:
            rr=[]
            for beta in BETAS:
                name=beta_key(beta)
                r=dict(model=name,oracle=True,loss=k,smoothing=s,beta=beta,**measure(V[name],smooth(g[name,k],s)))
                if beta in (0.,1.):
                    prev=ref[L if beta==0 else J,k,s]
                    for field in ['cos_deep_left','cos_left_salt2','dRMSE_deep_left','dRMSE_left_salt2','SD_rms_deep_left']:
                        require(abs(prev[field]-r[field])<1e-8,'D 端点 '+field)
                rr.append(r)
            rows.extend(rr)
            go,gd,gj,gt=[smooth(g[m,k],s) for m in [O,L,J,'true']]
            for area in LOCAL:
                event=flips(rr,area)
                thresholds.append(dict(loss=k,smoothing=s,area=area,**event))
                for r in rr:
                    r['monotonicity_'+area]=event['monotonicity']
                    r['flips_'+area]=json.dumps(event['events'])
                m=REG[area]
                o,l,j,t=[x[m] for x in [go,gd,gj,gt]]
                e=(TRUE-V[beta_key(1)])[m]
                c3=j-o-l
                c4=c3+t
                def proj(x):
                    """相对联合负梯度的有符号余弦贡献。"""
                    return div(np.vdot(-x,e),norm(j)*norm(e))
                parts=[proj(x) for x in [t,o-t,l-t,c4]]
                prev=ref[J,k,s]
                require(abs(sum(parts)-cos(-j,e))<1e-10 and
                        abs(prev['coupling_contribution_'+area]-proj(c3))<1e-9 and
                        abs(prev['coupling_over_joint_'+area]-norm(c3)/norm(j))<1e-9,'耦合未闭合')
                coupling.append(dict(oracle=True,beta=1.,loss=k,smoothing=s,area=area,
                    rms_true=rms(t),rms_joint=rms(j),rms_c3=rms(c3),rms_c4=rms(c4),
                    true_over_joint=norm(t)/norm(j),c3_over_joint=norm(c3)/norm(j),c4_over_joint=norm(c4)/norm(j),
                    joint_cos=cos(-j,e),c3_projection=proj(c3),true_projection=parts[0],
                    ovb_increment_projection=parts[1],dl_increment_projection=parts[2],c4_projection=parts[3],
                    delta_projection=proj(c4)-proj(c3),cos_c3_c4=cos(c3,c4)))
    return rows,coupling,thresholds

def main():
    """检查完整性后生成表格、图及报告，最后原子发布汇总。"""
    import present_e as p
    cfg=read_json(R/'inputs.json')
    status=read_json(R/'status.json')
    require(status['exit_codes']==[0,0],'GPU 队列未完成')
    g,tasks,traces=load_tasks(cfg)
    masses,stats=mass_stats(traces,tasks)
    rows,deltas=cascade(g)
    scan,coupling,thresholds=oracle(g)
    require([len(r) for r in [rows,deltas,scan,coupling,stats]]==[52,46,30,12,14],'输出数量')
    files={'e1_feature_cascade.csv':rows,'e1_step_deltas.csv':deltas,'e1_obs_mass_stats.csv':stats,
           'e2_beta_threshold.csv':scan,'e2_coupling_4term.csv':coupling}
    for name,items in files.items():
        table(name,items)
    save_json(R/'e1_obs_mass_stats.json',masses)
    result=dict(inputs=cfg,tasks=tasks,gpu=status,cascade=rows,step_deltas=deltas,mass=masses,
             beta=scan,thresholds=thresholds,coupling=coupling,missing_single_band=['E4b'],
             passes=sum(r['gradient_passes'] for r in tasks.values()))
    p.figures(result,traces,g)
    p.report(result)
    result['outputs']={k:sha256(R/k) for k in [*files,*p.FIGS,'e1_obs_mass_stats.json','report_stage_e_zh.md']}
    result['finished']=now()
    save_json(R/'stage_e_summary.json',result)
    print(now(),'OK',result['outputs'])
if __name__=='__main__':
    main()
