"""只读梯度和事件窗进行 C1–C3 诊断，无传播或反演调用。"""
from common_c import *
import csv
import math
from scipy.fft import dctn,idctn
from scipy.optimize import brentq
from scipy.signal import correlate
from itertools import product

truth,vs=models()
TRUE=truth.astype(float)
Z,X=np.indices(TRUE.shape)*25
SED=Z>450
DEEP=Z>=2500
REG=dict(sediment=SED,core=SED&(Z<=2500)&(X>=2000)&(X<=15000),
         left_overburden=SED&(Z<2000)&(X<=8000),left_mid=(Z>=2000)&(Z<2500)&(X<=8000),
         deep=DEEP,deep_left=DEEP&(X<3000),deep_center=DEEP&(X>=3000)&(X<=14000),
         deep_right=DEEP&(X>14000),left_salt2=(Z>=2850)&(Z<3250)&(X<3000),
         high=SED&(TRUE>=4000),shallow=SED&(Z<2000))
SCALES={'S0_none':[0,0],'S1_weak':[1,2],'S2_med':[2,4],'S3_wide':[3,6]}
OFF=['6','11','shell']
nz,nx=TRUE[19:].shape
K=np.hypot(np.arange(nz)[:,None]/(2*nz*25),np.arange(nx)/(2*nx*25))
LONG={'gt800':K<1/800,'400_800':(K>=1/800)&(K<1/400),'gt400':K<1/400}
SPLIT={'gt400':K<1/400,'200_400':(K>=1/400)&(K<1/200),'lt200':K>=1/200}
S3='S3_wide'
S0='S0_none'
QC_KEYS=[(0,k,o) for k,o in product(LOSSES,['6','11'])]+[(0,'A0_ws','6')]

def write_csv(name,rows):
    """按记录字段并集原子写入 UTF-8 表。"""
    path=RESULTS/name
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)

def norm(v):
    """实数数组的 L2 范数。"""
    return float(np.linalg.norm(v.ravel()))

def rms(v):
    """非空区域均方根，保留输入单位。"""
    return norm(v)/math.sqrt(v.size)

def div(a,b):
    """零分母指示未定义。"""
    return float(a/b) if b else None

def cos(a,b):
    """同形数组的方向余弦。"""
    return div(np.vdot(a,b),norm(a)*norm(b))

def smooth(g,label):
    """在沉积层沿 x、z 依次反射高斯卷积，水层无更新。"""
    if label==S0:
        return g
    return smooth_sediment_gradient(torch.from_numpy(g),19,SCALES[label]).numpy()

def dct(g):
    """完整矩形沉积层正交 DCT-II，含直流。"""
    return dctn(g[19:],type=2,norm='ortho')

def initial():
    """统计各初模在固定真模区域掩码的误差，bias 为初模减真模，单位 m/s。"""
    out={}
    for i,v in enumerate(vs):
        e=v.astype(float)-TRUE
        out[MODELS[i]]=dict(oracle=i!=0,sigma_m=[0,600,250][i],sha256=hashlib.sha256(v.tobytes()).hexdigest(),
            regions={k:dict(n=int(m.sum()),rmse=rms(e[m]),bias=float(e[m].mean())) for k,m in REG.items()})
    return out

def sd(v,u):
    """仅标定沿 u 的一个标量，速度限幅后沉积层实际 RMS 为 10 m/s。"""
    scale=10./rms(u[SED])
    def delta(a):
        """返回限幅后的网格速度差，单位 m/s。"""
        return np.clip(v+a*u,900,4800)-v
    if abs(rms(delta(scale)[SED])-10)>1e-9:
        scale=brentq(lambda a:rms(delta(a)[SED])-10,0,scale*1024)
    dv=delta(scale)
    require(abs(rms(dv[SED])-10)<1e-7 and not dv[:19].any(),'SD 标定失败')
    return dv,scale

def load_grads():
    """校验训练索引与缓存，使用 FP64 作 11 km 减 6 km，不重算模型梯度。"""
    records={}
    grads={}
    for m,k,o in QUEUES[0]+QUEUES[1]:
        key=task(m,k,o)
        meta=read_json(CACHE/(key+'.json'))
        path=CACHE/(key+'.npz')
        require(sha256(path)==meta['sha256'],'缓存 SHA 错误')
        with np.load(path) as arr:
            np.testing.assert_array_equal(arr['train_indices'],TRAIN)
            require(arr['g_raw'].dtype==np.float32 and arr['g_raw'].shape==(141,681),'梯度格式')
            grads[m,k,o]=arr['g_raw'].astype(float)
        records[key]=meta
    online=grads[0,'drop18','shell']
    for m,k in product(range(3),LOSSES):
        grads[m,k,'shell']=grads[m,k,'11']-grads[m,k,'6']
        save_npz(CACHE/(task(m,k,'shell')+'_difference.npz'),g_raw=grads[m,k,'shell'])
    qc={'shell_additivity':norm(grads[0,'drop18','shell']-online)/norm(grads[0,'drop18','11'])}
    for kind,name in [('drop18','drop18'),('l2_peak','A0_l2'),('A0_ws','A0_ws')]:
        with np.load(a_path(name)) as ar:
            g=ar['g_raw'].astype(float)
            if kind=='A0_ws':
                grads[0,kind,'6']=g
            else:
                qc[name]=norm(grads[0,kind,'6']-g)/norm(g)
    qc['passed']=all(err<1e-6 for err in qc.values())
    for name,r in records.items():
        if r['band_loss_unweighted']:
            mean=sum(r['band_loss_unweighted'].values())/2.
            require(abs(mean/r['loss']-1)<1e-6,'分带等权和不闭合 '+name)
    return records,grads,qc

def measure(grads):
    """用各初模自己的剩余误差比较负梯度和实际 SD；同时量化两个目标的夹角。"""
    sm={(m,k,o,s):smooth(g,s) for (m,k,o),g in grads.items() for s in SCALES}
    rows={}
    for (m,k,o,s),g in sm.items():
        v=vs[m].astype(float)
        err=TRUE-v
        u=-g
        dv,scale=sd(v,u)
        den=sm[m,k,'6',s]
        full=k!='A0_ws'
        row=dict(model=MODELS[m],oracle=m!=0,loss=k,offset=o,smoothing=s,sigma_z_m=SCALES[s][0]*25,
            sigma_x_m=SCALES[s][1]*25,sd_scale=scale,step_rms=rms(dv[SED]),
            clip_fraction=float(np.mean(((v+scale*u<900)|(v+scale*u>4800))[SED])),
            raw_dot_step=float(np.vdot(grads[m,k,o],dv)),shallow_deep=rms(g[REG['shallow']])/rms(g[DEEP]))
        for key,mask in REG.items():
            row['cos_'+key]=cos(u[mask],err[mask])
            row['rms_'+key]=rms(g[mask])
            row['SD_rms_'+key]=rms(dv[mask])
            row['dRMSE_'+key]=rms((err-dv)[mask])-rms(err[mask])
            if full:
                row['shell_over_6_'+key]=div(rms(sm[m,k,'shell',s][mask]),rms(den[mask]))
                row['ws_l2_cos_'+key]=cos(sm[m,'drop18',o,s][mask],sm[m,'l2_peak',o,s][mask])
        U,E,DV=dct(u),dct(err),dct(dv)
        require(abs(norm(U)/norm(u)-1)<1e-10,'DCT Parseval')
        for key,mask in LONG.items():
            row['cos_'+key]=cos(U[mask],E[mask])
            row['dRMSE_'+key]=(norm((E-DV)[mask])-norm(E[mask]))/math.sqrt(E.size)
        rows[m,k,o,s]=row
    return rows

def decompose(grads):
    """先投影再截区。子区能量不满足正交可加，另给点积贡献和带间交叉项。"""
    out=[]
    edge=np.zeros_like(SED)
    edge[-1]=True
    edge[19:,0]=edge[19:,-1]=True
    e=TRUE-vs[0]
    for m,k,o in QC_KEYS:
        u=-grads[m,k,o]
        U=dct(u)
        E=dct(e)
        modes={key:idctn(U*mask,type=2,norm='ortho') for key,mask in SPLIT.items()}
        require(norm(sum(modes.values())-u[19:])/norm(u)<1e-12,'DCT 重构')
        # 线性归因：将 S3 对原始外圈的贡献分出。没有替换、修剪或改变反演梯度。
        wide=smooth(u,S3)
        ring=smooth(u*edge,S3)
        for region in ['deep_left','left_salt2']:
            mask=REG[region]
            inside=mask[19:]
            base=norm(u[mask])**2
            target=e[mask]
            local=sum(norm(x[inside])**2 for x in modes.values())
            den=norm(wide[mask])*norm(target)
            for key,x in modes.items():
                part=x[inside]
                epart=idctn(E*SPLIT[key],type=2,norm='ortho')[inside]
                out.append(dict(loss=k,offset=o,region=region,band=key,
                    cos_vs_remaining=cos(part,target),cos_same_band=cos(part,epart),
                    energy_over_raw=norm(part)**2/base,energy_share_local_bands=norm(part)**2/local,
                    cross_fraction=(base-local)/base,global_energy_share=norm(x)**2/norm(u)**2,
                    raw_cos_contribution=float(np.vdot(part,target))/(math.sqrt(base)*norm(target)),
                    wide_cos=cos(wide[mask],target),edge_cos_contribution=float(np.vdot(ring[mask],target))/den,
                    interior_cos_contribution=float(np.vdot((wide-ring)[mask],target))/den,
                    edge_rms_over_wide=norm(ring[mask])/norm(wide[mask])))
    for m,k,o in QC_KEYS:
        for region in ['deep_left','left_salt2']:
            group=[r for r in out if r['loss']==k and r['offset']==o and r['region']==region]
            mask=REG[region]
            raw=cos(-grads[m,k,o][mask],e[mask])
            require(abs(sum(r['raw_cos_contribution'] for r in group)-raw)<1e-10,'局部方向分解不闭合')
            require(abs(sum(r['energy_share_local_bands'] for r in group)-1)<1e-10,'局部能量不闭合')
            r=group[0]
            require(abs(r['edge_cos_contribution']+r['interior_cos_contribution']-r['wide_cos'])<1e-10,
                    '边缘方向分解不闭合')
    return out

def lag_risk():
    """最强事件时差筛查，取局部相关最佳滞后和观测窗中值频率；不作同相轴身份假定。"""
    with np.load(CACHE/'event_windows.npz') as ar:
        ref,syn,center,off,shot,rx=[ar[k] for k in ['obs','syn','center','offset_m','shot','receiver']]
    stats={}
    label=[]
    # 保留全部有效道作分母，仅在完整窗且峰值不压边的高相关道上判断半周期。
    for lo,hi in [(0,6000),(6000,11000)]:
        ids=np.flatnonzero((off<=hi)&((off>lo) if lo else (off>=0)))
        risk=matched=0
        for ix in ids:
            a=ref[ix].astype(float)
            b=syn[ix].astype(float)
            row=dict(shot=int(shot[ix]),receiver=int(rx[ix]),offset_m=float(off[ix]),
                     center_s=float(center[ix]*DT),matched=False,risk=None)
            label.append(row)
            if not 225<=center[ix]<NT-225 or norm(a)==0:
                continue
            ss=np.r_[0.,np.cumsum(b*b)]
            den=norm(a)*np.sqrt(np.maximum(ss[len(a):]-ss[:-len(a)],0))
            score=np.divide(correlate(b,a,'valid',method='direct'),den,out=np.zeros_like(den),where=den>0)
            j=int(score.argmax())
            lag=(j-125)*DT
            row.update(lag_s=lag,correlation=float(score[j]))
            if j in [0,len(score)-1] or score[j]<.7:
                continue
            power=abs(np.fft.rfft(a*np.hanning(len(a)),4096))**2
            f=float(np.searchsorted(power.cumsum(),power.sum()/2)/(4096*DT))
            if f<=0:
                continue
            chi=2*f*abs(lag)
            row.update(matched=True,risk=chi>=1,chi=chi,f_median_hz=f)
            risk+=int(chi>=1)
            matched+=1
        stats[str(hi)]=dict(total=len(ids),matched=matched,unmatched=len(ids)-matched,risk=risk,
                            risk_over_all=risk/len(ids),risk_over_matched=div(risk,matched))
    write_csv('event_lag_qc.csv',label)
    return stats

def main():
    """按 13 份完整缓存生成 76 行离线结果、方向分解及报告。"""
    import present_c
    status=read_json(RESULTS/'gpu_status.json')
    require(status['status']=='completed','GPU 缓存不完整')
    meta,grads,qc=load_grads()
    rows=measure(grads)
    split=decompose(grads)
    models_qc=initial()
    for (m,k,o,s),r in rows.items():
        for key in REG:
            base=models_qc[MODELS[m]]['regions'][key]
            r['initial_rmse_'+key]=base['rmse']
            r['initial_bias_'+key]=base['bias']
    c1=[r for (m,k,o,s),r in rows.items() if m==0 and k in LOSSES]
    c2=[r for (m,k,o,s),r in rows.items() if k in LOSSES and o!='shell']
    require(len(rows)==76 and len(split)==30,'离线组合不全')
    for name,table in [('c1_offset_decouple',c1),('c2_init_basin',c2),('c3_smoothing_ablation',list(rows.values())),
                       ('c3_deep_left_dct_decomp',split)]:
        write_csv(name+'.csv',table)
    shell_stats={}
    for m,k in product(range(3),LOSSES):
        a,b=[meta[task(m,k,o)] for o in ['6','11']]
        shell_stats[task(m,k,'shell')]=dict(valid_traces=b['valid_traces']-a['valid_traces'],
              loss=b['loss']-a['loss'],band_loss_unweighted={freq:v-a['band_loss_unweighted'][freq]
              for freq,v in b['band_loss_unweighted'].items()})
    summary=dict(shell_difference=shell_stats,initial=models_qc,qc=qc,tasks=meta,lag=lag_risk(),dct_decomp=split,metrics=list(rows.values()),
                 gpu_status=status,inputs=read_json(RESULTS/'inputs.json'),
                 offline_code={f.name:sha256(f) for f in [Path(__file__),D/'present_c.py']})
    print('QC',qc,'lag',summary['lag'])
    save_json(RESULTS/'stage_c_summary.json',summary)
    present_c.figures(rows,split)
    present_c.report(rows,summary)

if __name__=='__main__':
    main()
