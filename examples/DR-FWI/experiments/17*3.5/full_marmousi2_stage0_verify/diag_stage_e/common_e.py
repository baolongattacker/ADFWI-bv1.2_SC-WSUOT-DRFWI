"""Stage E 单步诊断。模块搜索路径适配已移动的 17*3.5 目录，只读访问 A/C/D 和冻结数据。"""
import os,sys,time,hashlib,subprocess,json,math
from pathlib import Path
D=Path(__file__).resolve().parent
BASE=D.parent
A,C,PREV=[BASE/k for k in ('diag_decouple_a','diag_stage_c','diag_stage_d')]
DR=BASE.parents[2]
ROOT=DR.parents[1]
R,G=D/'results',D/'cache_grads'
sys.dont_write_bytecode=True
sys.path[:0]=list(map(str,[ROOT,DR,PREV,C]))
os.environ.update(MPLCONFIGDIR=str(D/'.mpl'),MPLBACKEND='Agg',NVIDIA_TF32_OVERRIDE='0',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',CUDA_DEVICE_ORDER='PCI_BUS_ID')
import matplotlib
matplotlib.get_cachedir()
import common_d as d
os.environ['MPLCONFIGDIR']=str(D/'.mpl')
from common_d import (c,np,torch,require,read_json,save_json,save_npz,sha256,now,DT,NT,TRAIN,HOLD,
                      ST,FROZEN,operator,make_network,REG,REGIONS,SED,S0,S3,LONG,smooth,sd,dct,norm,
                      rms,cos,div,TRUE,M0,O,L,J,L2,W,S,T,BANDS,BIN,FREQ,LOCAL)
from workflow.data_io import load_custom_bundle
from workflow.model_loss import observation_peak
CFG=dict(c.CFG,observations=str(FROZEN))
BETAS=[0.,.25,.5,.75,1.]
OBJECTIVES=[L2,W,S]
BAND=['2.8','4.2','both']
SCALES=[S0,S3]
LEVELS=['E0','E1','E2','E3','E3b','E4','E4b','E5']
NAMES=dict(zip(LEVELS,[L2,'CW-L2','MW-L2','SMW-L2','BM-L2',W,T,S]))
NAMES.update(E3bd='BM-L2 density',E4d='WS-L2 density')
ORACLE=PREV/'cache_grads/oracle_models.npz'
PROBE=read_json(A/'results/probe_a10_report.json')
DI=read_json(PREV/'results/inputs.json')
def beta_key(beta):
    """β 无量纲，返回模型名称。"""
    return f'beta_{round(100*beta):03d}'
def build():
    """读取 D 的无交叠权重，构造 FP32 速度 [z,x] m/s。按字节校验两个端点。"""
    require(sha256(ORACLE)==DI['oracle_sha256'],'D 掩码归档')
    v={M0:d.V[M0],'true':TRUE.astype(np.float32)}
    with np.load(ORACLE) as ar:
        wo,wl=ar['w_ovb'],ar['w_dl']
        require((wo*wl).max()==0 and not (wo+wl)[:19].any(),'掩码')
        np.testing.assert_array_equal(wo,d.WO)
        np.testing.assert_array_equal(wl,d.WL)
        for beta in BETAS:
            vp=np.clip(TRUE+(wl+beta*wo)*(v[M0]-TRUE),900,4800).astype(np.float32)
            vp[:19]=1500
            np.testing.assert_array_equal(vp[REG['deep_left']],ar[L][REG['deep_left']])
            v[beta_key(beta)]=vp
        for beta,key in [(0,L),(1,J)]:
            require(v[beta_key(beta)].tobytes()==ar[key].tobytes(),'D 端点 '+key)
    return v
V=build()

def feature_jobs(level,short):
    """每个特征级返回两项独立频带任务。"""
    return [(level+'_'+short+'_f'+band.replace('.','p'),M0,level,i) for i,band in enumerate(BAND[:2])]
def scan(beta):
    """每档 β 一组三目标。"""
    m=beta_key(beta)
    return [(m+'_'+k,m,k,None) for k in OBJECTIVES]
QUEUES=[feature_jobs('E1','cw')+feature_jobs('E2','mw')+feature_jobs('E3','smw')+scan(.25)+[('true_wsl2','true',W,None)],
        feature_jobs('E3b','bm')+scan(.5)+scan(.75)+[('true_duot','true',S,None)]]

def training():
    """只加载 6 km 数据包，返回训练记录，验证完整预处理、采集及真实密度。"""
    b=load_custom_bundle(FROZEN,CFG,stage=ST)
    np.testing.assert_array_equal(b['ids']-1,TRAIN)
    np.testing.assert_array_equal(b['holdout_ids']-1,HOLD)
    np.testing.assert_array_equal(b['mask'],b['offsets']<=6000)
    require(b['obs_preprocessed'] and b['taper'].shape==(1,NT,1) and b['bounds']==(900,4800)
            and b['mask'].sum()==14368 and b['dt_s']==DT and b['water_rows']==19 and
            b['obs'].shape==(72,NT,341) and len(set(TRAIN)&set(HOLD))==0,'冻结 6 km')
    np.testing.assert_array_equal(b['data']['truth'],TRUE)
    np.testing.assert_array_equal(b['data']['start'],V[M0])
    with np.load(FROZEN/'models_and_geometry.npz') as ar:
        np.testing.assert_array_equal(b['case']['rho'],ar['rho'])
    return {k:v for k,v in b.items() if not k.startswith('holdout')}

def audit():
    """解析旧归档路径并校验现有源码和冻结指纹，避免改动历史配置或读取 11 km 文件。"""
    locked={}
    for path,h in {**PROBE['source_sha256'],**DI['source_sha256']}.items():
        p=Path(path.replace('/experiments/full_marmousi2_stage0_verify/',f'/experiments/{BASE.parent.name}/{BASE.name}/'))
        require(sha256(p)==h,'源码变化 '+str(p))
        locked[str(p)]=h
    for key,h in PROBE['fingerprints'].items():
        p=FROZEN/('qc_report.json' if key=='qc' else key)
        require(sha256(p)==h and h in DI['frozen_sha256'].values(),'冻结归档 '+str(p))
        locked[str(p)]=h
    require(PROBE['passed'] and PROBE['train']==TRAIN==DI['train'] and PROBE['mask_count']==14368
            and PROBE['holdout']==HOLD==DI['holdout'] and CFG['pml']==DI['pml'] and ST['file']=='band_4p5_off6km'
            and CFG['preprocessing']==DI['preprocessing'] and ST['ws_config']['per_band_matched']
            and json.loads(json.dumps(BANDS))==DI['ws'] and DI['rho_ref']==.035,'配置或炮序')
    return locked

def reuse():
    """读取原始 FP32 速度梯度，核对任务记录与 SHA 后返回 FP64 数组及校验结果。"""
    refs={}
    hashes={}
    old=read_json(C/'results/stage_c_summary.json')
    last=read_json(PREV/'results/stage_d_summary.json')
    recipes=read_json(A/'results/gate0_and_stage_a.json')['recipes']
    require(old['qc']['passed'] and last['inputs']==DI and read_json(PREV/'results/status.json')['status']=='completed','历史状态')
    def take(base,key):
        """单份原始梯度，水层零，训练炮有序且和元数据一致。"""
        folder=base/'cache_grads'
        p=folder/(key+'.npz')
        rec=read_json(folder/(key+'.json'))
        hashes[str(p)]=rec['sha256']
        require(rec['pair']==[2,1] and sha256(p)==rec['sha256'],key)
        if base==A:
            require(rec==recipes[key] and rec['indices']==TRAIN and not rec['early'] and rec['density']=='true'
                    and rec['mode']=='equal' and rec['task_id']==key,key)
            with np.load(p) as ar:
                a=ar['g_raw']
                require(float(ar['loss'])==rec['loss'] and a.dtype==np.float32 and a.shape==TRUE.shape
                        and not a[:19].any() and abs(norm(a.astype(float))/rec['g_raw_l2']-1)<1e-10,key)
            return a.astype(float)
        require(rec==(old if base==C else last)['tasks'][key] and rec['valid_traces']==14368,key)
        return d.read_grad(p,rec)
    refs['E0','both']=take(C,'M0_l2_peak_6')
    refs['E5','both']=take(C,'M0_drop18_6')
    refs['E4b','both']=take(PREV,'D3_wsuot_6km')
    for i,hz in enumerate(BAND[:2]):
        key=f'band_035_{hz}_001'
        require(recipes[key]['bands']==[DI['ws'][i]] and recipes[key]['replay'] is None,key)
        refs['E5',hz]=take(A,key)
        refs['E4',hz]=take(PREV,'D1_wsl2_6km_f'+hz.replace('.','p'))
    checks={}
    for key,online in [('E4',take(PREV,'D1_wsl2_6km_online')),('E5',refs['E5','both'])]:
        mean=(refs[key,'2.8']+refs[key,'4.2'])/2
        checks[key]=norm(mean-online)/norm(online)
        require(checks[key]<1e-6,key+' 双带加性')
        if key=='E4':
            refs[key,'both']=mean
    for name in [O,L,J]:
        for kind in OBJECTIVES:
            refs[name,kind]=take(PREV,name+'_'+kind+'_6km')
    r=recipes['gate_frozen_l2']
    require(r['replay']=='frozen' and not r['bands'] and r['d_true_32_sha256']==recipes['gate_frozen_ws']['d_true_32_sha256'],'A 真模')
    refs['true',L2]=take(A,'gate_frozen_l2')
    with np.load(A/'results/gradients/gate_frozen_l2.npz') as ar:
        np.testing.assert_array_equal(refs['true',L2],ar['g_raw'])
    checks.update(A_frozen_l2_loss=r['loss'],true_pressure_sha256=r['d_true_32_sha256'],oracle_sha256=DI['oracle_sha256'])
    return refs,hashes,checks
