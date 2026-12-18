"""GPU 1 单炮先验检查。只提取 2 条预处理压力记录的伴随源，不反传模型。"""
from common_d import *
from scipy.optimize import brentq
from itertools import combinations
from scipy.special import kl_div

def identity(obs):
    """单条训练道构造移时且振幅不等的测试对，核验分带完整 T、S 和原生 WS-L2。"""
    syn=.71*obs.roll(40,1)
    checks=[]
    for p in misfit().bands:
        a,b,_,cost=features(p,syn,obs)
        ab,aa,bb=[full_cost(p,x,y,cost) for x,y in [(a,b),(a,a),(b,b)]]
        correction=.5*p.epsilon*(a.sum(1)-b.sum(1)).square()
        s=p.divergence(a,b,cost)
        err=float(abs(ab-.5*(aa+bb)+correction-s).max())
        require(err<1e-5 and float(correction)>1e-5,'Séjourné 恒等式')
        torch.testing.assert_close(.5*(a-b).square().sum(),p.trace_l2_losses(syn,obs).sum(),rtol=1e-6,atol=0)
        checks.append(dict(hz=p.frequencies[0],T_ab=float(ab),T_aa=float(aa),T_bb=float(bb),
                           S=float(s),mass_correction=float(correction),abs_error=err))
    return checks

def centers(v,xs,xr,z0,t0):
    """中点水平分层近似。按 Snell 定律求 2200、2850 m 界面双程走时，含子波峰时，单位 s。"""
    times=[]
    for depth in [2200,2850]:
        speed=v[z0//25:depth//25,(xs+xr)//50].astype(float)
        def horizontal(p):
            """给定水平慢度 s/m，计算上下两支射线总水平距离 m。"""
            return 50*np.sum(p*speed/np.sqrt(1-(p*speed)**2))
        p=brentq(lambda q:horizontal(q)-abs(xr-xs),0,(1-1e-10)/speed.max(),xtol=1e-15)
        times.append(float(t0+50*np.sum(1/(speed*np.sqrt(1-(p*speed)**2)))))
    require(times[1]>times[0],'理论窗顺序')
    return times

def plan(p,a,b,cost):
    """由完整交叉 T 对逐道代价的导数取 π[道,合成箱,观测箱]，以 KL 原始目标独立复核。"""
    costs=cost.expand(len(a),-1,-1).clone().requires_grad_()
    # 内核固定已收敛的势。dT/dC_ij = exp(log_plan_ij)，质量乘积项对代价导数为零。
    val=full_cost(p,a,b,costs)
    pi=torch.autograd.grad(val.sum(),costs)[0].double().cpu().numpy()
    x,y,cc=[z.double().cpu().numpy() for z in [a,b,cost]]
    primal=(pi*cc).sum((1,2))+p.epsilon*kl_div(pi,x[:,:,None]*y[:,None,:]).sum((1,2))
    primal+=p.rho*(kl_div(pi.sum(2),x).sum(1)+kl_div(pi.sum(1),y).sum(1))
    gap=np.abs(primal-val.detach().cpu().numpy())
    require(np.all(pi>=0) and np.all(pi.sum((1,2))>0) and gap.max()<1e-5,'π 原始对偶不一致')
    return pi,gap

def stats(t,a,b,pi,windows):
    """分母为整道 π 总质量。区分对角邻域、远距和两个理论窗之间的传输。"""
    lag=abs(t[:,None]-t[None,:])
    total=pi.sum()
    left,right=[np.abs(t-u)<=windows['half_width_s'] for u in windows['syn_s']]
    first,second=[np.abs(t-u)<=windows['half_width_s'] for u in windows['obs_s']]
    cross=(left[:,None]&second[None,:])|(right[:,None]&first[None,:])
    def share(mask):
        """返回指定箱对占全部传输质量的比例。"""
        return float(pi[mask].sum()/total)
    return dict(mass_pi=float(total),mass_a=float(a.sum()),mass_b=float(b.sum()),
        pi_over_a=float(total/a.sum()),pi_over_b=float(total/b.sum()),
        near=share(lag<=.15),far=share(lag>=.30),cross=share(cross),cross_far=share(cross&(lag>=.30)),
        same=share((left[:,None]&first[None,:])|(right[:,None]&second[None,:])),
        salt1_to_2=share(left[:,None]&second[None,:]),salt2_to_1=share(right[:,None]&first[None,:]))

def correlations(traces,win):
    """按观测窗算零时差去均值相关和 ±0.16 s 内的有符号最大绝对相关，正延迟指合成晚。"""
    out={}
    for name,u in zip(['salt1','salt2'],win['obs_s']):
        ix=np.flatnonzero(abs(np.arange(NT)*DT-u)<=win['half_width_s'])
        def corr(a,b):
            """非恒定窗内的 Pearson 系数，常数窗返回空。"""
            return cos(a-a.mean(),b-b.mean())
        keys=['syn','obs',*LOSSES]
        pairs={a+'|'+b:corr(traces[a][ix],traces[b][ix]) for a,b in combinations(keys,2)}
        candidates=[(corr(traces['syn'][ix+k],traces['obs'][ix]),k) for k in range(-80,81)]
        value,lag=max(candidates,key=lambda x:abs(x[0] or 0))
        out[name]=dict(zero_lag=pairs,peak_signed=value,lag_s=lag*DT,endpoint=abs(lag)==80)
    return out

def extract(data,masks,model,idx,rx,info):
    """对指定模型只正演 Shot 2，保存预处理波形、四目标伴随、两带散射质量及 π。"""
    case=data['case']
    with torch.no_grad():
        prop,_=operator(case,V[model],data['pulse'],32,'cuda:0',cfg=CFG,stage=ST,bounds=data['bounds'])
        pred=prop.forward(shot_index=np.array([idx]),checkpoint_segments=1)['p']
        require(prop.last_run_info.step_ratio==1,'CFL')
        np.testing.assert_array_equal(prop.model.rho.cpu().numpy(),data['data']['rho'])
        taper=torch.as_tensor(data['taper'],device='cuda')
        syn=((pred-torch.as_tensor(data['direct'][idx:idx+1],device='cuda'))*taper)[:,:,rx]
        obs=torch.as_tensor(data['obs'][idx:idx+1],device='cuda')[:,:,rx]
    syn.requires_grad_(True)
    mask=torch.ones((1,len(rx)),dtype=torch.bool,device='cuda')
    ws=misfit(mask)
    traces={'syn':syn.detach(),'obs':obs}
    for kind in LOSSES:
        value,_=objective(kind,ws,syn,obs,mask,np.array([0]))
        traces[kind]=torch.autograd.grad(value,syn)[0]*taper
    record=[]
    for j,r in enumerate(rx):
        xs,xr,z0=[int(25*v) for v in [case['source_x'][idx],case['receiver_x'][r],case['source_z'][idx]]]
        require(xs==600 and masks['6'][idx,r] and case['receiver_z'][r]*25==z0,'P1 几何')
        prefix=f'{model}_{xr-xs}m_'
        window=dict(syn_s=centers(V[model],xs,xr,z0,info['pulse_peak_s']),
                    obs_s=centers(TRUE,xs,xr,z0,info['pulse_peak_s']))
        window['half_width_s']=min(.15,.45*np.diff(window['syn_s']).item(),.45*np.diff(window['obs_s']).item())
        signals={k:x[0,:,j].detach().double().cpu().numpy() for k,x in traces.items()}
        require(all(np.isfinite(x).all() and norm(x)>0 for x in signals.values()),'波形或伴随源非有限')
        record.append(dict(model=model,receiver=int(r),xr_m=xr,offset_m=xr-xs,prefix=prefix,windows=window,
                           correlations=correlations(signals,window),bands={}))
        ARR.update({prefix+k:x for k,x in signals.items()})
    for p in ws.bands:
        a,b,t,cost=features(p,syn.detach(),obs)
        pi,gap=plan(p,a,b,cost)
        a,b,t=[x.double().cpu().numpy() for x in [a,b,t]]
        hz=str(p.frequencies[0])
        for j,row in enumerate(record):
            row['bands'][hz]=dict(**stats(t,a[j],b[j],pi[j],row['windows']),
                primal_dual_gap=float(gap[j]),max_relative_residual=float(p.last_relative_residual))
            ARR.update({row['prefix']+hz+k:v for k,v in dict(a=a[j],b=b[j],t=t,pi=pi[j]).items()})
    return record

ARR={}
def preflight():
    """一次性小规模 GPU 1 验证。检查冻结指纹、单道恒等式、两个模型的 P1，并封存结果。"""
    require(not (R/'p1_shot2_transport.json').exists(),'P1 已存在')
    _,hashes,ci=stage_c()
    for path,h in {**ci['source_sha256'],**ci['frozen_sha256']}.items():
        if Path(path).is_relative_to(FROZEN) or path in ci['source_sha256']:
            require(sha256(path)==h,path)
    cards=c.hardware()
    c.bind(cards[1]['uuid'])
    data,masks=load_inputs()
    idx=TRAIN.index(2)
    rx=[int(np.flatnonzero((data['case']['receiver_x']*25)==x)[0]) for x in [1600,4600]]
    check=identity(torch.tensor(data['obs'][idx:idx+1,:,rx[0]:rx[0]+1],device='cuda'))
    print('identity',check)
    info=dict(start=now(),shot_zero_based=2,source_m=600,uuid=cards[1]['uuid'],seed=1234,dt_s=DT,
              pulse_peak_s=int(np.argmax(abs(data['pulse'])))*DT,identity=check,records=[],
              windows='CMP horizontally layered Snell, 2200/2850 m, half width min(0.15s,0.45*spacing)',
              plan='dT/dC, rows syn, columns obs. near <=0.15s, far >=0.30s, cross=salt1 <-> salt2',
              adjoint='dJ/dp before direct subtraction and taper, no time reversal',
              code={p.name:sha256(p) for p in [D/'common_d.py',Path(__file__)]})
    for m in [M0,L]:
        info['records']+=extract(data,masks,m,idx,rx,info)
        c.clean()
    save_npz(R/'p1_shot2_arrays.npz',**ARR)
    info.update(finished=now(),arrays_sha256=sha256(R/'p1_shot2_arrays.npz'))
    save_json(R/'p1_shot2_transport.json',info)
    print('P1 OK',len(ARR),len(hashes),MASK_QC)
if __name__=='__main__':
    preflight()
