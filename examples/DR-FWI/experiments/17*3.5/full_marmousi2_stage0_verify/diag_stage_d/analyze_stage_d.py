"""只读物理梯度。复用 C 的 SD、DCT-II 及平滑，无额外正演。"""
from common_d import *
import csv
import math
WEIGHTS=[0.,.1,.2,.35,.5,.65,.8,.9,1.]
TYPES=['raw','smoothed']
MIXES=[('D3a_6',M0,'6','6'),('D3a_11',M0,'11','11')]+[('D3b',m,'shell','6') for m in [M0,M1,M2]]

def write_csv(name,rows):
    """按记录字段并集保存 UTF-8 CSV，未定义项留空。"""
    path=R/name
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as out:
        wr=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(path)

def measure(model,loss,off,s,g):
    """g 为指定尺度梯度。方向参照各模型自己的剩余误差，SD 限幅后以沉积层 RMS 10 m/s 标定。"""
    v=V[model].astype(float)
    e=TRUE-v
    u=-g
    dv,scale=sd(v,u)
    r=dict(model=model,oracle=model!=M0,loss=loss,offset=off,smoothing=s,
           sigma_z_m=25*SCALES[s][0],sigma_x_m=25*SCALES[s][1],step_rms=rms(dv[SED]),scale=scale,
           clip_fraction=float(np.mean(((v+scale*u<900)|(v+scale*u>4800))[SED])))
    for k,mask in REGIONS.items():
        r['cos_'+k]=cos(u[mask],e[mask])
        r['rms_'+k]=rms(g[mask])
        r['SD_rms_'+k]=rms(dv[mask])
        r['initial_rmse_'+k]=rms(e[mask])
        r['dRMSE_'+k]=rms((e-dv)[mask])-rms(e[mask])
    U,E,DV=dct(u),dct(e),dct(dv)
    require(abs(norm(U)/norm(u)-1)<1e-10,'DCT Parseval')
    for k in ['gt400','gt800']:
        mask=LONG[k]
        r['cos_'+k]=cos(U[mask],E[mask])
        r['dRMSE_'+k]=(norm((E-DV)[mask])-norm(E[mask]))/math.sqrt(E.size)
    return r

def sweep(grads):
    """λ 为 WS 份额。各分量按沉积层 S0 或当前尺度范数归一，应用同一线性平滑。"""
    rows=[]
    groups=[]
    for name,m,ow,ol in MIXES:
        raw=[grads[m,S,ow],grads[m,L2,ol]]
        for s in SCALES:
            sm=[smooth(g,s) for g in raw]
            for method in TYPES:
                nw,nl=[norm(g[SED]) for g in (raw if method=='raw' else sm)]
                hits=[]
                for lam in WEIGHTS:
                    mix=lam*sm[0]/nw+(1-lam)*sm[1]/nl
                    r=measure(m,name,ow+'+'+ol,s,mix)
                    bad=[k for k in CHECKS if not (r['cos_'+k]>0 and r['dRMSE_'+k]<0)]
                    r.update(normalization=method,lambda_ws=lam,norm_ws=nw,norm_l2=nl,
                             passes=not bad,failed=','.join(bad))
                    rows.append(r)
                    if not bad:
                        hits.append(lam)
                groups.append(dict(mix=name,model=m,smoothing=s,normalization=method,hits=hits))
    require(len(rows)==360,'混合数量')
    return rows,groups

def offline():
    """预先完成 D3，锁定全部权重和 C 数据。后续只读。"""
    require(not (R/'hybrid.json').exists(),'D3 已封存')
    g,hashes,_=stage_c()
    rows,groups=sweep(g)
    # 端点与 C 的方向及首步应完全可比。
    old=read_json(C/'results/stage_c_summary.json')['metrics']
    reference={(r['model'],r['loss'],r['offset'],r['smoothing']):r for r in old}
    delta=[]
    for r in rows:
        if r['lambda_ws'] in (0,1):
            ws=r['lambda_ws']==1
            off=r['offset'].split('+')[0 if ws else 1]
            ref=reference[r['model'],'drop18' if ws else 'l2_peak',off,r['smoothing']]
            delta.extend(abs(r[k+a]-ref[k+a]) for k in ['cos_','dRMSE_'] for a in CHECKS)
    require(max(delta)<1e-7,'端点与 C 不一致')
    write_csv('d3_hybrid_sweep.csv',rows)
    save_json(R/'hybrid.json',dict(groups=groups,hashes=hashes,endpoint_max_abs=max(delta),
        csv_sha256=sha256(R/'d3_hybrid_sweep.csv'),rows=len(rows),lambda_ws=WEIGHTS,regions=CHECKS))
    print('D3',len(rows),max(delta),[g for g in groups if g['hits']])

def load_new():
    """读取 17 份单步和 1 份在线核验，检查元数据、指纹和两种 WS-L2 单带加权。"""
    cfg=read_json(R/'inputs.json')
    g,hashes,_=stage_c()
    require(hashes==cfg['stage_c_sha256'] and sha256(R/'hybrid.json')==cfg['hybrid_sha256']
            and sha256(R/'p1_shot2_transport.json')==cfg['p1_sha256'],'输入已变')
    for k,h in cfg['source_sha256'].items():
        require(sha256(k)==h,k)
    meta={}
    bands=[]
    for i,queue in enumerate(QUEUES):
        for key,m,loss,off,band in queue:
            rec=read_json(G/(key+'.json'))
            require([rec[k] for k in ['key','model','objective','offset','band']]==[key,m,loss,off,band]
                and rec['uuid']==cfg['cards'][str(i)]['uuid'] and rec['valid_traces']=={'6':14368,'11':21568}[off],key)
            grad=read_grad(G/(key+'.npz'),rec)
            meta[key]=rec
            if band is not None:
                bands.append(grad)
                g[m,W+' '+str(FREQ[band]),off]=grad
            else:
                g[m,loss,off]=grad
    mean=(bands[0]+bands[1])/2
    require(norm(mean-g[M0,W,'6'])/norm(g[M0,W,'6'])<1e-6,'在线校验')
    g[M0,W,'6']=mean
    g[M0,W+' density','6']=.5*(bands[0]/BIN[0]+bands[1]/BIN[1])
    for loss in [W,T]:
        g[M0,loss,'shell']=g[M0,loss,'11']-g[M0,loss,'6']
    return cfg,meta,g

def components(g):
    """量化组成效应及非线性耦合。禁止用真实零误差作方向分母。"""
    d1=[]
    d2=[]
    for s in SCALES:
        sm={k:smooth(a,s) for k,a in g.items() if k[0] not in [M1,M2]}
        for (m,loss,off),grad in sm.items():
            r=measure(m,loss,off,s,grad)
            if m==M0:
                if loss in LOSSES:
                    for area in LOCAL:
                        mask=REG[area]
                        target=(TRUE-V[M0])[mask]
                        r['projection_recovery_'+area]=float(np.vdot(-grad[mask],target))/norm(target)
                        r['cos_vs_T_'+area]=cos(grad[mask],sm[m,T,off][mask])
                        r['debias_projection_'+area]=float(np.vdot((sm[m,T,off]-sm[m,S,off])[mask],target))/norm(target)
                d1.append(r)
                continue
            for area in LOCAL:
                mask=REG[area]
                ref=(TRUE-V[M0])[mask]
                r['cos_vs_M0_'+area]=cos(-grad[mask],ref)
                r['projection_delta_v0_'+area]=float(np.vdot(-grad[mask],-ref))/norm(ref)
                if m==O:
                    require(r['cos_'+area] is None and r['initial_rmse_'+area]==0,'纯串扰区误差不为零')
                    r['crosstalk_ratio_'+area]=div(rms(grad[mask]),rms(sm[L,loss,'6'][mask]))
                    r['injected_rmse_'+area]=r['dRMSE_'+area]
                if off=='6':
                    go,gl,gj=[sm[v,loss,'6'][mask] for v in [O,L,J]]
                    residual=gj-go-gl
                    local=(TRUE-V[L])[mask]
                    r['coupling_over_joint_'+area]=div(norm(residual),norm(gj))
                    r['cos_leak_vs_local_'+area]=cos(go,gl)
                    # 同一局部恢复方向的点积，按 joint 范数统一缩放，可以有符号相加。
                    parts=[div(np.vdot(-a,local),norm(gj)*norm(local)) for a in [go,gl,residual]]
                    require(abs(sum(parts)-cos(-gj,local))<1e-10,'串扰分解不闭合')
                    for key,value in zip(['leak','local','coupling'],parts):
                        r[key+'_contribution_'+area]=value
            d2.append(r)
    require(len(d1)==60 and len(d2)==48,'D1 / D2 行数')
    return d1,d2

def main():
    """双卡成功后汇总。打印归档验收状态，不调用传播。"""
    import present_d
    status=read_json(R/'status.json')
    require(status['exit_codes']==[0,0],'队列不完整')
    cfg,meta,g=load_new()
    d1,d2=components(g)
    write_csv('d1_components.csv',d1)
    write_csv('d2_crosstalk.csv',d2)
    p1=read_json(R/'p1_shot2_transport.json')
    hybrid=read_json(R/'hybrid.json')
    require(sha256(R/'d3_hybrid_sweep.csv')==hybrid['csv_sha256'] and
            sha256(R/'p1_shot2_arrays.npz')==p1['arrays_sha256'],'预计算文件校验')
    qc=read_json(R/'online_check.json')
    summary=dict(inputs=cfg,tasks=meta,online_check=qc,identity=p1['identity'],gpu_exit=status['exit_codes'],
                 d1=d1,d2=d2,d3=hybrid,p1=p1,bin_dt_s=BIN,smoothing_sigma_cells=SCALES,
                 ws_l2_6km_loss=dict(native=.5*sum(meta[x[0]]['loss'] for x in CASES[:2]),
                     density=.5*sum(meta[x[0]]['loss']/dt for x,dt in zip(CASES[:2],BIN))))
    present_d.figure1(d1)
    present_d.figure2(d2,g)
    present_d.report(summary)
    files=['d1_components.csv','d2_crosstalk.csv','d3_hybrid_sweep.csv','p1_shot2_transport.json',
           'p1_shot2_arrays.npz','report_stage_d_zh.md',*present_d.FIGS]
    summary.update(outputs={f:sha256(R/f) for f in files},finished=now())
    save_json(R/'stage_d_summary.json',summary)
    print(now(),'Stage D complete',files)
if __name__=='__main__':
    offline() if sys.argv[1:]==['offline'] else main()
