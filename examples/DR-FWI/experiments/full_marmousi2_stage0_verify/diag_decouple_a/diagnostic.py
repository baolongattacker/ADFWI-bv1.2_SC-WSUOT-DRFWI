"""Stage 0a 独立单步诊断。模型 [z,x]，压力 [炮,时间,道]，炮号从 0 开始。"""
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

def weights(bands, mode):
    """从实际逐带 rho(s²) 计算和为 1 的无量纲权重。"""
    power={'equal':0.,'inv_sqrt_rho':-.5,'inv_rho':-1.}[mode]
    w=np.array([p['rho'] for p in bands])**power
    return w/w.sum()

def clean():
    """单次独立求导结束后清除无引用的图及空闲 CUDA 块。"""
    gc.collect()
    torch.cuda.empty_cache()

def step(b,pair,task_id,*,freq=OLD,ref=.035,floor=.001,rho=None,mode='equal',
         early=False,replay=None,density=False,shot=None,warmup=False):
    """固定初模或真模，按 pair=(批量,分段) 求一次总梯度。返回统计与原始网格梯度，无更新。"""
    bs,seg=pair
    h=shot is not None
    if h:
        require(shot in CHECK,'留出炮越界')
    case=dict(b['holdout' if h else 'case'])
    prefix='holdout_' if h else ''
    if density:
        r=case['rho'].copy()
        r[WATER:]=gaussian_filter(r[WATER:],sigma=100./25.,mode='reflect')
        case['rho']=r
    vp=b['data']['truth' if replay else 'start']
    net=make_network('grid','cuda:0',shape=vp.shape,water_rows=WATER,center_sediment=False)
    prop,_=operator(case,vp,b['pulse'],32,'cuda:0',network=net,cfg=CFG,stage=ST,bounds=b['bounds'])
    mask=torch.as_tensor(b[prefix+'mask'],device='cuda')
    taper=torch.as_tensor(b[prefix+'taper'],device='cuda')
    bands=params(freq,ref,floor,rho) if freq else []
    w=weights(bands,mode) if bands else np.empty(0)
    ws=Misfit_WS_dUOT_PerBand([dict(dt=DT,trace_mask=mask,**p) for p in bands]) if bands else None
    t=np.arange(NT)*DT
    window=torch.as_tensor(.5+.5*np.cos(np.pi*np.clip((t-4.5)/.5,0,1)),dtype=torch.float32,
                           device='cuda')[None,:,None] if early else None
    batches=([np.array([HOLD.index(shot)])] if h else np.arange(72).reshape(-1,bs))
    if warmup:
        batches=batches[:1]
    energy=np.zeros(NT)
    total=num=den=0.
    extra={}
    stats=[]
    digest=hashlib.sha256()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    outside=cuda_memory_snapshot()['nonallocator_bytes']
    start=time.perf_counter()
    for k,ix in enumerate(batches):
        pred=prop.forward(shot_index=ix,checkpoint_segments=seg)['p']
        require(prop.last_run_info.step_ratio==1,'CFL 子步')
        if k==0:
            np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(),vp)
            np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(),case['rho'])
        pred.retain_grad()
        direct=torch.as_tensor(b[prefix+'direct'][ix],device='cuda')
        obs=torch.as_tensor(b[prefix+'obs'][ix],device='cuda')
        syn=(pred-direct)*(taper if len(taper)==1 else taper[ix])
        active=mask[ix]
        if replay:
            # 同一临时合成记录的无梯度副本作为 0a 观测。0b 用冻结观测，逐批核对合成 SHA。
            with torch.no_grad():
                valid=syn.detach().transpose(1,2)[active]
                target=obs.transpose(1,2)[active]
                digest.update(valid.cpu().numpy().tobytes())
                num+=float((valid-target).double().square().sum())
                den+=float(target.double().square().sum())
                del valid,target
            if replay=='self':
                obs=syn.detach().clone()
        if early:
            syn,obs=syn*window,obs*window
        if ws is None:
            loss=peak_normalized_l2(syn,obs,dt=DT,mask=active)
        elif mode=='equal':
            loss=ws.trace_losses(syn,obs,shot_index=ix).sum()
        else:
            loss=sum(float(a)*band.trace_losses(syn,obs,shot_index=ix).sum() for a,band in zip(w,ws.bands))
        loss.backward()
        total+=float(loss.detach())
        if ws is not None:
            stats.append([ws.last_iterations,ws.last_relative_residual])
        # 伴随源是对未扣直达波、未加窗的原始压力的导数，包含窗的链式法则。
        adj=pred.grad.detach()
        energy+=adj.double().square().sum((0,2)).cpu().numpy()
        if h:
            extra['adjoint']=adj[0].cpu().numpy()
        snap=cuda_memory_snapshot()
        outside=max(outside,snap['nonallocator_bytes'])
        del adj,pred,syn,obs,loss,direct,active
        if k==0 or k+1==len(batches):
            print(now(),task_id,pair,k+1,'/',len(batches),'loss',total,'peak',snap['peak_reserved_fraction'])
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    g=next(net.parameters()).grad.detach().cpu().numpy().copy()
    require(np.isfinite(g).all() and not g[:WATER].any() and np.isfinite(energy).all() and np.isfinite(total),
            '梯度、伴随源或损失异常')
    if not replay:
        require(np.linalg.norm(g)>0 and total>0,'零梯度或损失')
    peak=outside+snap['peak_reserved_bytes']
    win=[float(energy[(t>=lo)&((t<hi) if hi<9 else (t<=hi))].sum()) for lo,hi in zip(WINDOWS,WINDOWS[1:])]
    rec=dict(task_id=task_id,uuid=os.environ['CUDA_VISIBLE_DEVICES'],pair=pair,seconds=elapsed,
             indices=[shot] if h else TRAIN[:bs] if warmup else TRAIN,loss=total,bands=bands,
             sigma_f_hz=[f/4 for f in freq],weights=w.tolist(),mode=mode,early=early,replay=replay,
             density='smooth_sediment_100m' if density else 'true',sinkhorn_iter_relative=stats,
             g_raw_l2=float(np.linalg.norm(g.astype(float))),adjoint_windows_s=WINDOWS,energy=win,
             fractions=(np.array(win)/energy.sum()).tolist() if energy.sum() else None,
             peak_reserved_bytes=snap['peak_reserved_bytes'],peak_allocated_bytes=snap['peak_allocated_bytes'],
             nonallocator_bytes=outside,total_bytes=snap['total_bytes'],peak_bytes=peak,peak_fraction=peak/snap['total_bytes'])
    if replay:
        rec.update(d_true_32_sha256=digest.hexdigest(),relative_waveform_l2=float(np.sqrt(num/den)))
    del prop,net,ws,mask,taper,window
    return rec,dict(g_raw=g,loss=np.array(total),adjoint_energy_t=energy,**extra)

def publish(rec,arrays):
    """以任务名分别原子写入 NPZ 和含校验和的 JSON，后者标志完成。"""
    path=CACHE/rec['task_id']
    save_npz(str(path)+'.npz',**arrays)
    save_json(str(path)+'.json',dict(rec,sha256=sha256(str(path)+'.npz')))
