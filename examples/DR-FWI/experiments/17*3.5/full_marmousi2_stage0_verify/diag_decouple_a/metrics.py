"""25 m 沉积层上的正交投影与首步更新。全部在 CPU 上计算，无波动方程调用。"""
from diagnostic import *
from scipy.fft import dctn,idctn

with np.load(FROZEN/'models_and_geometry.npz') as m:
    V=m['vp_start'].astype(float)
    TARGET=m['vp_true'].astype(float)-V
    np.testing.assert_array_equal(m['source_x'][CHECK]*25,[800,2200,13400])
Z,X=np.indices(V.shape)*25
SED=Z>450
DEEP=Z>=2500
LEFT=X<3000
REG=dict(sediment=SED,core=SED&(Z<=2500)&(X>=2000)&(X<=15000),
         left_overburden=SED&(Z<2000)&(X<=8000),left_mid=(Z>=2000)&(Z<2500)&(X<=8000),
         left_salt2=LEFT&(Z>=2850)&(Z<3250),deep_left=DEEP&LEFT,
         deep_center=DEEP&(X>=3000)&(X<=14000),deep_right=DEEP&(X>14000),
         deep=DEEP,shallow=SED&(Z<2000))
FINE=dict(sh=LEFT&SED&(Z<1000),ovb=LEFT&(Z>=1000)&(Z<2000),s1=LEFT&(Z>=2000)&(Z<2400),
          lv=LEFT&(Z>=2400)&(Z<2850),s2=REG['left_salt2'],dl=REG['deep_left'])
RISK=['deep','deep_left','deep_center','deep_right']
CORE=['left_overburden','gt400','gt800']
LOCAL=['sediment','left_overburden','deep_left','deep_right']
NZ,NX=V[WATER:].shape
K=np.hypot(np.arange(NZ)[:,None]/(2*NZ*25),np.arange(NX)/(2*NX*25))
BAND={'gt800':K<1/800,'400_800':(K>=1/800)&(K<1/400),'gt400':K<1/400}
OPT={'Adam':None,'damp0.1':.1,'damp0.3':.3,'damp1.0':1.,'SD':0.}

def norm(x):
    """返回任意实数组的欧氏范数。"""
    return float(np.linalg.norm(x.ravel()))

def rms(x):
    """对非空区域返回原量纲均方根。"""
    return norm(x)/np.sqrt(x.size).item()

def ratio(a,b):
    """零分母表示未定义，禁止把无方向的向量判为通过。"""
    return float(a/b) if b else None

def cos(a,b):
    """同形实数数组的无量纲方向余弦。"""
    return ratio(np.vdot(a,b),norm(a)*norm(b))

def dct(x):
    """沉积层矩形区域的正交 DCT-II 系数，保留 DC。"""
    return dctn(x[WATER:],type=2,norm='ortho')

T=dct(TARGET)
require(abs(norm(T)-norm(TARGET))<1e-8,'Parseval')
BASE={k:idctn(T*m,type=2,norm='ortho') for k,m in BAND.items()}

def conditioned(g,bc):
    """给定水层冻结的原梯度，返回边界处理后、反射平滑后的两个梯度。"""
    c=g.copy()
    if bc:
        c[-1]=c[-2]
        c[:,0]=c[:,1]
        c[:,-1]=c[:,-2]
    sm=smooth_sediment_gradient(torch.from_numpy(c),WATER,[3.,6.]).numpy()
    require(not sm[:WATER].any(),'水层泄漏')
    return c,sm

def direction(u,fine=False):
    """计算更新方向 u 对真模减初模的区域与波长投影余弦和能量占比。"""
    spec=dct(u)
    out={key:cos(u[m],TARGET[m]) for key,m in (REG|FINE if fine else REG).items()}
    out.update({key:cos(spec[m],T[m]) for key,m in BAND.items()})
    out['power_gt400']=ratio(norm(spec[BAND['gt400']])**2,norm(spec)**2)
    return out

def spikes(g):
    """输出三对相邻边界的绝对 RMS、峰值和比值，零分母留空。"""
    out={}
    for key,a,b in [('iz140_139',g[-1],g[-2]),('ix0_1',g[WATER:,0],g[WATER:,1]),
                    ('ix680_679',g[WATER:,-1],g[WATER:,-2])]:
        out[key]=dict(outer=rms(a),inner=rms(b),ratio=ratio(rms(a),rms(b)),
                      outer_max=float(abs(a).max()),inner_max=float(abs(b).max()))
    return out

def error_change(target,u):
    """返回误差能量变化 ΔE=Δ均方误差 (m²/s²) 及 ΔRMSE (m/s)，负为改善。"""
    before=rms(target)
    after=rms(target-u)
    return after**2-before**2,after-before

def update(g,sm,kind,target):
    """离线首步，偏差修正后的 Adam 或 SD，限幅后以沉积层 RMS(m/s) 标定。"""
    eps=1e-8 if kind=='Adam' else OPT[kind]*rms(sm[SED])
    vec=-sm if kind=='SD' else -sm/(abs(sm)+eps)
    scale=target/rms(vec[SED])
    # 到达速度界限时单调求解标量，不重算损失，不迭代模型。
    u=np.clip(V+scale*vec,900,4800)-V
    if rms(u[SED])<target-1.e-10:
        from scipy.optimize import brentq
        def residual(a):
            """限幅后 RMS(m/s) 与目标之差。"""
            return rms((np.clip(V+a*vec,900,4800)-V)[SED])-target
        scale=brentq(residual,0,scale*1024,xtol=1.e-20)
        u=np.clip(V+scale*vec,900,4800)-V
    require(abs(rms(u[SED])-target)<1.e-7 and not u[:WATER].any(),'RMS 或冻结检查失败')
    dot=float(np.vdot(g,u))
    out=dict(optimizer=kind,target=target,eps=eps,scale=scale,dot=dot,descent=dot<0,
             clip_fraction=float(np.mean(((V+scale*vec<900)|(V+scale*vec>4800))[SED])))
    out.update({'cos_'+k:v for k,v in direction(u).items()})
    for key,m in REG.items():
        out['rms_'+key]=rms(u[m])
        out['dE_'+key],out['dRMSE_'+key]=error_change(TARGET[m],u[m])
    out['shallow_deep']=ratio(out['rms_shallow'],out['rms_deep'])
    spec=dct(u)
    for band,m in BAND.items():
        # 先在整个沉积矩形正交投影，再在真实空间分区计量。
        part=idctn(spec*m,type=2,norm='ortho')
        for key in LOCAL:
            mask=REG[key][WATER:]
            label=band if key=='sediment' else band+'_'+key
            out['dE_'+label],out['dRMSE_'+label]=error_change(BASE[band][mask],part[mask])
    return out
