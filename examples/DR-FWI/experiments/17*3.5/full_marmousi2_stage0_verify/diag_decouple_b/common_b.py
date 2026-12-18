"""titan 上 72 炮 Stage B 共享计算路径。只在本目录写入文件。"""
from pathlib import Path
from datetime import datetime
from importlib.metadata import version
from copy import deepcopy
import sys, os, subprocess, socket, math, time, json, gc
D=Path(__file__).resolve().parent
S=D.parent
A=S/'diag_decouple_a'
DR=S.parents[1]
ROOT=DR.parents[1]
F25=S/'frozen_stage0_25m'
F12=S.parent/'full_marmousi2_17km_overnight/frozen_full_12p5m'
R=D/'results'
RUNS=D/'runs'
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT),str(DR),str(S)]
os.environ.update(MPLCONFIGDIR=str(D/'.mpl'),MPLBACKEND='Agg',CUDA_DEVICE_ORDER='PCI_BUS_ID',
                  NVIDIA_TF32_OVERRIDE='0',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
import torch
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
import numpy as np
from workflow.data_io import read_json,save_json,sha256,require,load_data,atomic_checkpoint,save_npz
from workflow.model_loss import build_stage,objective,resolve_ws_params,_apply_grid_gradient_smoothing
from workflow import engine
from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot, release_cuda_cache

ARMS=['B0_orig_adam','B1_orig_sd','B2_isqrt_adam','B3_isqrt_sd','B4_drop18_sd','B5_l2_sd']
QUEUES=[[0,3,5],[1,2,4]]
REF=['A0_ws','A0_ws','G2a_inv_sqrt_rho','G2a_inv_sqrt_rho','drop18','A0_l2']
HOLD=list(range(3,84,7))
TRAIN=[i for i in range(84) if i not in HOLD]
CFGFILE=S/'configs/s0_ws_v2_strip.yaml'
BASE=read_json(CFGFILE)
DEV='cuda:0'
PROBE=R/'probe_stage_b_report.json'

def now():
    """返回 titan 本地 ISO 时间。"""
    return datetime.now().astimezone().isoformat(timespec='seconds')

def cards():
    """读取物理卡 UUID、驱动及空闲 MiB，要求在 titan 两张空闲 A10 上启动。"""
    require(socket.gethostname().split('.')[0]=='titan','仅限 titan')
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,memory.free,driver_version',
                                   '--format=csv,noheader,nounits'],text=True)
    devices=[]
    for line in lines.strip().splitlines():
        i,name,uid,total,free,driver=map(str.strip,line.split(','))
        devices.append(dict(index=int(i),name=name,uuid=uid,total=int(total),free=int(free),driver=driver))
    require(len(devices)==2 and len({c['uuid'] for c in devices})==2 and
            all(c['index']==i and c['name']=='NVIDIA A10' and c['total']==23028 and c['free']>20480
                for i,c in enumerate(devices)),str(devices))
    return devices

def bind(uid):
    """用实际 UUID 隔离单卡，设置并核实精度和种子。"""
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    require(version('deepwave')=='0.1.0' and torch.cuda.device_count()==1,'CUDA 或 Deepwave 不匹配')
    props=torch.cuda.get_device_properties(0)
    require(props.name=='NVIDIA A10' and 'GPU-'+str(props.uuid).removeprefix('GPU-')==uid,'物理卡不匹配')
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'TF32')
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

def verify():
    """用 Stage 0 控制表和两套 manifest 验证全部冻结文件，记录阶段 A 参照摘要。"""
    controls=read_json(S/'controls.json')
    require(sha256(CFGFILE)==controls['configs'][CFGFILE.name],'配置变化')
    out={}
    for root in [F25,F12]:
        locks=controls['bundles'][root.name]
        qc=read_json(root/'qc_report.json')
        require(qc['passed'] and qc['manifest_sha256']==locks['manifest_sha256'],'冻结 QC')
        expected=dict(read_json(root/'manifest.json')['files'])
        expected.update({'manifest.json':locks['manifest_sha256'],'qc_report.json':locks['qc_sha256']})
        for name,digest in expected.items():
            p=root/name
            require(sha256(p)==digest,'SHA-256 '+str(p))
            out[str(p)]=digest
    require(read_json(A/'results/status.json')['status']=='completed','阶段 A 未完成')
    for name in set(REF):
        p=A/'results/gradients'/(name+'.npz')
        with np.load(p) as ar:
            require(ar['g_smooth_plain'].shape==(141,681),'阶段 A 网格')
        out[str(p)]=sha256(p)
    return out

def data25():
    """载入 6 km 数据，校验有效道、炮集和物理网格。"""
    b=load_data(BASE,stage=BASE['stages'][0])
    np.testing.assert_array_equal(b['ids']-1,TRAIN)
    np.testing.assert_array_equal(b['holdout_ids']-1,HOLD)
    np.testing.assert_array_equal(b['mask'],b['offsets']<=6000)
    require(b['dt_s']==.002 and len(b['pulse'])==4501 and b['water_rows']==19 and b['bounds']==(900.,4800.)
            and b['data']['truth'].shape==(141,681) and int(b['mask'].sum())==14368 and b['obs_preprocessed']
            and b['band_key']=='band_4p5_off6km','冻结口径不符')
    return b

def config(i,pair):
    """返回仅一个 20 步阶段的配置，按组切换目标函数和优化器。"""
    cfg=deepcopy(BASE)
    st=cfg['stages'][0]
    cfg['stages']=[st]
    tr=cfg['training']
    tr.update(updates=20,batch_size=pair[0],checkpoint_segments=pair[1],memory_soft_limit_fraction=.8,
              loss_type='l2_peak' if i==5 else 'ws_duot')
    st.update(name=ARMS[i],hybrid_weight=None,updates=20,loss_type=tr['loss_type'],lr=tr['lr'],adam_eps=tr['adam_eps'],
              scheduler_type='cosine')
    if i==5:
        st['ws_config']=None
    elif i==4:
        st['ws_config']['frequencies']=[2.8,4.2]
    cfg['optimizer']='Adam' if i in [0,2] else 'SGD(momentum=0)'
    cfg['weight_mode']='inv_sqrt_rho' if i in [2,3] else 'equal' if i!=5 else None
    require(72%pair[0]==0 and 72//pair[0]<=32 and st['grad_sigma_zx']==[3.,6.] and
            st['eta_min_fraction']==.3 and tr['guard_config']==dict(max_rms=35,max_p99=100,max_clip=.05,
            max_retries=5,backoff=.5,max_loss_multiple=1.25),'控制变量异常')
    return cfg

class WeightedPerBandWS(torch.nn.Module):
    """复用工作流的单带求解器。输入压力 [炮,时间,道]，输出加权逐道散度 (s²)。"""
    def __init__(self,perband):
        """提取实际传输 rho(s²)，以 FP64 算出归一化权重。"""
        super().__init__()
        self.bands=perband.bands
        w=np.array([b.rho for b in self.bands],np.float64)**(-.5)
        self.weights=(w/w.sum()).tolist()

    def trace_losses(self,syn,obs,shot_index=None):
        """各带独立变换并使用同一批全局索引，保留梯度和缓存。"""
        values=[b.trace_losses(syn,obs,shot_index=shot_index) for b in self.bands]
        return sum(w*v for w,v in zip(self.weights,values))

    @property
    def last_iterations(self):
        """最近一批最大迭代次数。"""
        return max(b.last_iterations for b in self.bands)

    @property
    def last_residual(self):
        """最近一批最大势残差，单位 s²。"""
        return max(b.last_residual for b in self.bands)

def relative(g,h):
    """沉积层相对 L2，分母为参照梯度的二范数。"""
    a,b=g[19:].astype(float),h[19:].astype(float)
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def parity(i,smooth):
    """与 Stage A 无边界替换的平滑梯度比较，返回相对误差。"""
    with np.load(A/'results/gradients'/(REF[i]+'.npz')) as ar:
        return relative(smooth,ar['g_smooth_plain'])

class Experiment:
    """一个固定炮集和优化器的训练状态，探测、预检、正式步骤共用。"""
    def __init__(self,i,pair,b):
        """由组号、批量分段和冻结数据构造 grid 参数化与同一护栏。"""
        self.i=i
        self.cfg=cfg=config(i,pair)
        self.st=st=cfg['stages'][0]
        self.tr=tr=cfg['training']
        self.prop,self.net,self.loss=build_stage(cfg,b,b['data']['start'],DEV,stage=st)
        self.obs=torch.as_tensor(b['obs'],device=DEV)
        self.mask=torch.as_tensor(b['sediment'],device=DEV)
        self.previous=self.velocity()
        np.testing.assert_array_equal(self.previous.cpu().numpy(),b['data']['start'])
        np.testing.assert_array_equal(self.prop.model.rho.detach().cpu().numpy(),b['data']['rho'])
        self.guard=engine._make_guard(cfg,b,DEV)
        if i in [0,2]:
            self.opt,self.sch=engine._make_optimizer_and_scheduler(self.net,st,tr)
        else:
            self.opt=torch.optim.SGD(self.net.parameters(),lr=st['lr'],momentum=0.)
            self.sch=torch.optim.lr_scheduler.LambdaLR(self.opt,lambda n:.3+.7*(1+math.cos(math.pi*min(n,20)/20))/2)
        if i!=5:
            if i in [2,3]:
                self.loss.ws=WeightedPerBandWS(self.loss.ws)
            ws=self.loss.ws
            require(all(band.cache_observed and band.cache_max_entries==32 and band.relative_tolerance
                        and band.tolerance==1e-5 and band.chunk_size==1024 and band.symmetric_self and
                        band.amplitude_floor==.001 and band.mass_floor==1e-6 for band in ws.bands),'WS 设置')
            cfg['actual_bands']=resolve_ws_params(.002,4501,st['band_hz'],st['ws_config'])['bands']
            cfg['weights']=ws.weights if i in [2,3] else [1/len(ws.bands)]*len(ws.bands)
        self.pixel=next(self.net.parameters())

    def velocity(self):
        """读取当前速度 [z,x]，m/s。"""
        return engine._velocity(self.prop)

    def cache(self):
        """每带缓存从未清空，累计逐出次数等于未命中次数减现存条目。"""
        bands=[] if self.i==5 else self.loss.ws.bands
        misses=sum(b.observation_cache_misses for b in bands)
        counts=[len(b._observation_cache) for b in bands]
        return dict(cache_hits=sum(b.observation_cache_hits for b in bands),cache_misses=misses,
                    cache_entries=counts,cache_evictions=misses-sum(counts))

    def cost(self,backward=False):
        """全 72 炮按原序求和，无梯度调用用于护栏。"""
        result=objective(self.prop,self.loss,self.obs,self.tr,backward=backward)
        require(self.prop.last_run_info.step_ratio==1 and result>0,'传播子步或目标值异常')
        return result

    def backward(self):
        """只平滑一次，返回损失、原始梯度、平滑梯度，水层始终清零。"""
        self.opt.zero_grad(set_to_none=True)
        before=self.cost(True)
        raw=self.pixel.grad.detach().cpu().numpy().copy()
        _apply_grid_gradient_smoothing(self.net,19,self.st['grad_sigma_zx'])
        smooth=self.pixel.grad.detach().cpu().numpy().copy()
        require(np.isfinite(smooth).all() and not smooth[:19].any() and not raw[:19].any(),'梯度无效')
        return before,raw,smooth

    def first(self,before,out):
        """工作流首步标定，SGD 同样从空状态试探实际限幅后的 RMS(m/s)。"""
        return engine._first_step(self.net,self.opt,self.sch,self.velocity,self.cost,self.mask,
             self.previous,before,self.st['first_step_rms_targets_m_s'],out,guard=self.guard)

def reset_peak():
    """重置峰值并返回非分配器占用字节数。"""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return cuda_memory_snapshot()['nonallocator_bytes']

def peak(outside):
    """用采样到的最大外部占用加 reserved 峰值，返回总字节数及占比。"""
    torch.cuda.synchronize()
    snap=cuda_memory_snapshot()
    external=max(outside,snap['nonallocator_bytes'])
    size=external+snap['peak_reserved_bytes']
    return dict(peak_mem=size,peak_fraction=size/snap['total_bytes'],nonallocator=external,
                peak_reserved=snap['peak_reserved_bytes'],total_bytes=snap['total_bytes'])
