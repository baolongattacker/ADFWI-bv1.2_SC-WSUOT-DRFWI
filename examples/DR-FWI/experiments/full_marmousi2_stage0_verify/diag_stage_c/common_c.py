"""Stage C 单步诊断，硬件和物理检查沿用阶段 A。模型 [z,x]，压力 [炮,时间,道]，炮号从 0 开始。"""
from pathlib import Path
import os, sys, socket, subprocess, time, gc, hashlib
from importlib.metadata import version
from datetime import datetime

D = Path(__file__).resolve().parent
DR = D.parents[2]
ROOT = DR.parents[1]
FROZEN = D.parent/'frozen_stage0_25m'
RESULTS, CACHE = D/'results', D/'cache_grads'
sys.path[:0] = [str(ROOT), str(DR)]
sys.dont_write_bytecode = True
os.environ.update(NVIDIA_TF32_OVERRIDE='0', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                  MPLCONFIGDIR=str(D/'.mpl'), MPLBACKEND='Agg', CUDA_DEVICE_ORDER='PCI_BUS_ID')
import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
from scipy.ndimage import gaussian_filter
from workflow.data_io import load_data, read_json, save_json, save_npz, sha256, require
from workflow.model_loss import (operator, make_network, resolve_ws_params, Misfit_WS_dUOT_PerBand,
                                 peak_normalized_l2, smooth_sediment_gradient)
from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot

CFG_PATH = D.parent/'configs/s0_ws_v2_strip.yaml'
CFG = read_json(CFG_PATH)
ST = CFG['stages'][0]
DT, NT, WATER = .002, 4501, 19
OLD, NEW = (1.8,2.8,4.2), (2.5,3.2,4.2)
HOLD = list(range(3,84,7))
TRAIN = [i for i in range(84) if i not in HOLD]
CHECK = [3,10,66]
WINDOWS = [0,2,4,6,8,9]

def now():
    """返回带时区的本机时间。"""
    return datetime.now().astimezone().isoformat(timespec='seconds')

def hardware():
    """读取 titan 物理卡，按索引返回 UUID 和 MiB，启动时检查两卡。"""
    require(socket.gethostname().split('.')[0]=='titan','仅允许 titan')
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,memory.free,driver_version',
                                    '--format=csv,noheader,nounits'],text=True)
    cards = {}
    for line in rows.splitlines():
        i,name,uid,total,free,driver = map(str.strip,line.split(','))
        cards[int(i)] = dict(index=int(i),name=name,uuid=uid,total=int(total),free=int(free),driver=driver)
    for i in (0,1):
        c = cards[i]
        require(c['name']=='NVIDIA A10' and c['total']==23028 and c['free']>20480,str(c))
    require(cards[0]['uuid']!=cards[1]['uuid'],'重复 UUID')
    return cards

def bind(uid):
    """使用已查询的单卡 UUID，核实设备、种子与浮点开关。"""
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    require(version('deepwave')=='0.1.0' and torch.cuda.device_count()==1,'版本或可见 GPU 异常')
    p=torch.cuda.get_device_properties(0)
    require('GPU-'+str(p.uuid).removeprefix('GPU-')==uid and p.name=='NVIDIA A10','设备错配')
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'TF32')
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

def bundle():
    """按 Stage 0a 冻结配置校验 SHA、有效道及 72/12 炮，返回只读用途的数据包。"""
    control=read_json(D.parent/'controls.json')['bundles'][FROZEN.name]
    qc=read_json(FROZEN/'qc_report.json')
    require(sha256(FROZEN/'qc_report.json')==control['qc_sha256'] and qc['passed']
            and sha256(FROZEN/'manifest.json')==qc['manifest_sha256']==control['manifest_sha256'],'冻结 QC')
    require(ST['file']=='band_4p5_off6km' and ST['grad_sigma_zx']==[3.,6.] and CFG['pml']['cells']==32
            and CFG['preprocessing']==dict(subtract_direct=True,record_taper_s=.5)
            and (ROOT/CFG['observations']).resolve()==FROZEN.resolve(),'Stage 0a 配置变化')
    b=load_data(CFG,stage=ST)
    np.testing.assert_array_equal(b['ids']-1,TRAIN)
    np.testing.assert_array_equal(b['holdout_ids']-1,HOLD)
    np.testing.assert_array_equal(b['mask'], b['offsets']<=6000.)
    h=b['holdout']
    np.testing.assert_array_equal(b['holdout_mask'],abs(h['source_x'][:,None]-h['receiver_x'])*25<=6000)
    require(b['obs_preprocessed'] and b['water_rows']==WATER and b['dt_s']==DT and len(b['pulse'])==NT
            and b['data']['truth'].shape==(141,681) and b['bounds']==(900,4800),'网格或时间错误')
    np.testing.assert_array_equal(b['data']['start'][:WATER],b['data']['truth'][:WATER])
    return b

def params(freq=OLD, ref=.035, floor=.001, rho=None):
    """返回逐带标定参数，频率 Hz，epsilon 和 rho 单位 s²。A6 仅覆盖传输 rho。"""
    opt=dict(ST['ws_config'],frequencies=list(freq),rho_ref=ref,amplitude_floor=floor,cache_observed=False)
    bands=resolve_ws_params(DT,NT,ST['band_hz'],opt)['bands']
    for p in bands:
        require(p['relative_tolerance'] and p['tolerance']==1e-5 and p['symmetric_self']
                and p['chunk_size']==1024 and p['mass_floor']==1e-6 and p['pre_trace_normalize']
                and not p['trace_normalize'] and not p['cache_observed'],'WS 选项变化')
        p.setdefault('normalize_mass',False)
        if rho is not None:
            require(tuple(freq)==(1.8,) and rho==.667 and ref==.035,'只能锁定 A6')
            p['rho']=rho
    return bands

A=D.parent/'diag_decouple_a'
MODELS=['M0_linear','M1_smooth_600m','M2_smooth_250m']
LOSSES=['drop18','l2_peak']
QUEUES=[[(0,'drop18','6'),(0,'drop18','11'),(0,'l2_peak','6'),(0,'l2_peak','11'),
         (0,'drop18','shell'),(1,'l2_peak','6'),(1,'l2_peak','11')],
        [(1,'drop18','6'),(1,'drop18','11'),(2,'drop18','6'),(2,'drop18','11'),
         (2,'l2_peak','6'),(2,'l2_peak','11')]]

def task(m,kind,off):
    """根据模型序号、目标和孔径生成唯一标识。"""
    return f'M{m}_{kind}_{off}'

def models():
    """构造 FP32 速度 [z,x]，m/s。M1/M2 仅为使用真值的 Oracle 机理试验。"""
    with np.load(FROZEN/'models_and_geometry.npz') as ar:
        truth=ar['vp_true']
        v=ar['vp_start']
        require(v.dtype==np.float32 and (v[:19]==1500).all() and (truth[:19]==1500).all(),'水层异常')
        require(v.tobytes()==ar['vp_start'].tobytes(),'M0 指纹')
    vs=[v]
    for cells in [24,10]:
        vp=truth.copy()
        vp[19:]=gaussian_filter(truth[19:].astype(float),sigma=cells,mode='reflect',truncate=4.)
        vp[:19]=1500.
        vs.append(np.clip(vp,900,4800).astype(np.float32))
    return truth,vs

def a_path(name):
    """返回阶段 A 只读梯度文件绝对路径。"""
    return A/'results/gradients'/(name+'.npz')

def clean():
    """已释放独立反传的局部变量后，回收无引用计算图及 CUDA 空闲块。"""
    gc.collect()
    torch.cuda.empty_cache()
