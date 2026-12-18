"""Stage D 只读复用 Stage C 的物理、采集、WS 标定及评价。所有输出均在本目录。"""
import os, sys, subprocess, time, hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
C=D.parent/'diag_stage_c'
R=D/'results'
G=D/'cache_grads'
sys.path.insert(0,str(C))
sys.dont_write_bytecode=True
os.environ.update(MPLCONFIGDIR=str(D/'.mpl'),MPLBACKEND='Agg',NVIDIA_TF32_OVERRIDE='0',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',CUDA_DEVICE_ORDER='PCI_BUS_ID')
import matplotlib
matplotlib.get_cachedir()
import common_c as c
os.environ['MPLCONFIGDIR']=str(D/'.mpl')
from common_c import (np,torch,require,read_json,save_json,save_npz,sha256,now,DT,NT,TRAIN,HOLD,
                      CFG,ST,FROZEN,operator,make_network,peak_normalized_l2,Misfit_WS_dUOT_PerBand)
from run_stage_c import load_inputs
from analyze_stage_c import (REG,SCALES,S0,S3,LONG,SED,Z,X,TRUE,vs,smooth,sd,dct,norm,rms,cos,div)
M0,M1,M2=c.MODELS
O,L,J='P_ovb_only','P_dl_only','P_joint'
L2,W,S,T='L2','WS-L2','WS-dUOT','WS-UOT'
LOSSES=[L2,W,S,T]
FREQ=[2.8,4.2]
BANDS=c.params(FREQ)
BIN=[p['time_bin']*DT for p in BANDS]
CHECKS=['left_overburden','deep','deep_left','left_salt2','high','gt400','gt800']
LOCAL=['deep_left','left_salt2']
REGIONS={k:v for k,v in REG.items() if k!='shallow'}
CASES=[('D1_wsl2_6km_f2p8',M0,W,'6',0),('D1_wsl2_6km_f4p2',M0,W,'6',1),
       ('D1_wsl2_6km_online',M0,W,'6',None),('D1_wsl2_11km',M0,W,'11',None),
       ('D3_wsuot_6km',M0,T,'6',None),('D3_wsuot_11km',M0,T,'11',None)]
def local_tasks(model,off,kinds):
    """按 Oracle 模型、孔径 km 与目标列出双带任务。"""
    return [(f'{model}_{kind}_{off}km',model,kind,off,None) for kind in kinds]
QUEUES=[CASES+local_tasks(O,'6',LOSSES[:3])+local_tasks(L,'11',[L2]),
        local_tasks(L,'6',LOSSES[:3])+local_tasks(J,'6',LOSSES[:3])+local_tasks(L,'11',[W,S])]

def build_models():
    """生成 [z,x] FP32 速度 m/s 与无量纲权重。仅允许指定的水底锁定界面跳变。"""
    def tail(x,a,b):
        """物理坐标 m 从 a 至 b 半余弦下降，区间外为 1 或 0。"""
        return .5*(1+np.cos(np.pi*np.clip((x-a)/(b-a),0,1)))
    wo=SED*tail(Z,1850,2150)*tail(X,7500,8500)
    wl=SED*(1-tail(Z,2350,2600))*tail(X,2800,3600)
    require((wo*wl).max()==0 and not (wo+wl)[:19].any(),'掩码重叠或水层未锁定')
    qc={'overlap':float((wo*wl).max())}
    v=dict(zip(c.MODELS,vs))
    for name,w in [(O,wo),(L,wl),(J,wo+wl)]:
        jumps=[float(abs(np.diff(w[19:],axis=i)).max()) for i in [0,1]]
        require(max(jumps)<.16 and w.min()==0 and w.max()==1,'沉积层过渡异常')
        vp=np.clip(TRUE+w*(vs[0]-TRUE),900,4800).astype(np.float32)
        vp[:19]=1500
        np.testing.assert_array_equal(vp[w==0],TRUE[w==0])
        np.testing.assert_array_equal(vp[w==1],vs[0][w==1])
        v[name]=vp
        qc[name]=dict(max_dz_dx=jumps,sha256=hashlib.sha256(vp.tobytes()).hexdigest())
    for name,area in [(O,'deep_left'),(O,'left_salt2'),(L,'left_overburden')]:
        np.testing.assert_array_equal(v[name][REG[area]],TRUE[REG[area]])
    np.testing.assert_array_equal(v[J]-TRUE,(v[O]-TRUE)+(v[L]-TRUE))
    return v,wo,wl,qc
V,WO,WL,MASK_QC=build_models()

def read_grad(path,meta):
    """校验训练炮、文件 SHA-256、梯度维度和水层，返回 FP64 分析副本。"""
    require(sha256(path)==meta['sha256'],'SHA-256 '+str(path))
    with np.load(path) as f:
        np.testing.assert_array_equal(f['train_indices'],TRAIN)
        g=f['g_raw']
        require(g.shape==TRUE.shape and g.dtype==np.float32 and np.isfinite(g).all()
                and not g[:19].any() and norm(g)>0 and float(f['loss'])==meta['loss'],str(path))
        return g.astype(float)

def stage_c():
    """只读核对 C 记录与缓存。壳层采用 11 减 6 km 的 FP64 差分。"""
    old=read_json(C/'results/stage_c_summary.json')
    require(old['qc']['passed'] and old['gpu_status']['status']=='completed','Stage C 未通过')
    ci=old['inputs']
    require(ci['ws']==[dict(p,frequencies=list(p['frequencies'])) for p in BANDS] and ST['ws_config']['per_band_matched'] and ci['train']==TRAIN
            and ci['holdout']==HOLD and ci['pml']==CFG['pml'],'Stage C 参数')
    grads={}
    hashes={}
    for i,m in enumerate(c.MODELS):
        require(hashlib.sha256(V[m].tobytes()).hexdigest()==old['initial'][m]['sha256'],'C 初模变化')
        for loss,kind in [(S,'drop18'),(L2,'l2_peak')]:
            for off in ['6','11']+(['shell'] if i==0 and loss==S else []):
                key=c.task(i,kind,off)
                rec=old['tasks'][key]
                require(read_json(C/'cache_grads'/(key+'.json'))==rec and rec['key']==key,key)
                p=C/'cache_grads'/(key+'.npz')
                grads[m,loss,off]=read_grad(p,rec)
                hashes[str(p)]=rec['sha256']
            shell=grads[m,loss,'11']-grads[m,loss,'6']
            if (m,loss,'shell') in grads:
                require(norm(grads[m,loss,'shell']-shell)/norm(grads[m,loss,'11'])<1e-6,'C 壳层')
            grads[m,loss,'shell']=shell
    return grads,hashes,ci

def misfit(mask=None,band=None):
    """按完整双带标定取单带或双带，mask 为 [训练炮,道]。"""
    selected=BANDS if band is None else [BANDS[band]]
    return Misfit_WS_dUOT_PerBand([dict(dt=DT,trace_mask=mask,**p) for p in selected])

def features(band,syn,obs):
    """非零观测道 [1,nt,道] 共享峰值及观测分带质量，返回 a,b [道,箱]、箱中心 s 和代价 s²。"""
    state=band._prepare_observed(obs)
    require(bool(state['active'].all()) and state['obs_mass'] is not None,'非活跃道或缺失 obs_mass')
    a,t=band.scattering_weights(syn/state['safe_peak'],amplitude_floor=state['floor_tensor'])
    a=(a/state['obs_mass']).clamp_min(1e-12).flatten(0,1)
    return a,state['weights'],t,.5*(t[:,None]-t[None,:]).square()

def full_cost(band,a,b,cost):
    """当前源码 _transport_cost 的 label 为必填参数，内部固定 include_mass_product=True，输出完整 T，s²。"""
    return band._transport_cost(a,b,cost,'Stage D full KL-UOT')

def objective(kind,ws,syn,obs,mask,ix):
    """输入全窗预处理压力 [炮,时间,道]，返回活动道目标和与未加权分带和。"""
    if kind==L2:
        return peak_normalized_l2(syn,obs,dt=DT,mask=mask[ix]),None
    if kind==T:
        valid=mask[ix] & (obs.abs().amax(1)>0)
        x,y=[p.transpose(1,2)[valid].T.unsqueeze(0) for p in (syn,obs)]
        vals=[]
        for band in ws.bands:
            a,b,_,cost=features(band,x,y)
            # 回退时块大小仍与原生交叉项一致，保持同一收敛准则。
            val=torch.cat([full_cost(band,aa,bb,cost) for aa,bb in
                           zip(a.split(band.chunk_size),b.split(band.chunk_size))])
            vals.append(syn.new_zeros(valid.shape).masked_scatter(valid,val))
    else:
        require(kind in [W,S],'未知目标')
        vals=[(p.trace_l2_losses if kind==W else p.trace_losses)(syn,obs,shot_index=ix) for p in ws.bands]
    a=torch.stack(vals)
    return a.mean(0).sum(),a.detach().double().sum((1,2)).cpu().numpy()
