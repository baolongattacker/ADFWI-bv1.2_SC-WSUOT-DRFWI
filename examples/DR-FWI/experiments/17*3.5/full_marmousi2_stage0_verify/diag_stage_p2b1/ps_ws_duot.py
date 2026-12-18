"""P2b-1 局部实现。压力 [炮,时间,道]，质量 [有效道,极性,时间箱]。"""
import os
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
R, G, LOG = D/'results', D/'cache_grads', D/'logs'
sys.dont_write_bytecode = True
sys.path.insert(0, str(D.parent/'diag_stage_f'))
os.environ.update(MPLCONFIGDIR=str(D/'.mpl'), MPLBACKEND='Agg', NVIDIA_TF32_OVERRIDE='0',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', CUDA_DEVICE_ORDER='PCI_BUS_ID')
import matplotlib
matplotlib.get_cachedir()
import common_f as f
os.environ['MPLCONFIGDIR'] = str(D/'.mpl')
import numpy as np
import torch
from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
from workflow.data_io import require, save_json, read_json, sha256, save_npz

FULL, SMALL = 'full', 'small'
BIN = {FULL: [25, 18], SMALL: [55, 33, 22]}
DT = {FULL: .002, SMALL: .001}
NT = {FULL: 4501, SMALL: 5501}
PATHS = {FULL: f.FROZEN_FULL/'bands/band_4p5_off6km.npz',
         SMALL: f.FROZEN_SMALL/'bands/band_8p5.npz'}
L2, WS, PL, P2, P4, SM, QUARTER = ('L2_peak', 'WS-dUOT', 'PS2-WS-L2', 'PS2-WS-dUOT',
                                   'PS4-WS-dUOT', 'PS2_smooth-WS-dUOT', 'PS2-WS-dUOT_eps4')
METHODS = [L2, WS, PL, P2, QUARTER, P4, SM]
DENS = 'PS2-WS-L2_density'


def parameters(size, kind):
    """从 D/F 标定得到各带参数，时间单位 s，只有 PS2 敏感性组改变 ε。"""
    raw = f.BANDS_FULL if size == FULL else f.small_ws_params()
    out = []
    for item, width in zip(raw, BIN[size], strict=True):
        p = dict(item, dt=DT[size], chunk_size=512, cache_observed=False)
        require(p['max_iter']==512 and p['tolerance']==1e-5 and p['relative_tolerance']
                and p['symmetric_self'] and p['mass_floor']==1e-6, str(p))
        if kind != WS:
            p.update(J=0, time_bin=width)
            require(np.sinc(p['frequencies'][0]*width*DT[size])>=.95, '箱宽')
        if kind == QUARTER:
            p['epsilon'] /= 4
        out.append(p)
    return out


def split(z, kind):
    """解析系数 [道,1,时间] 分解为非负通道，硬截断在零取 ReLU 次梯度 0。"""
    r = z.real
    if kind == SM:
        # 等价有理式防止小半波因相消在 FP32 变成 0，保留 δ/2 底座。
        h = (r.square()+1e-6).sqrt()
        large = (h+r.abs())*.5
        small = 2.5e-7/large
        return torch.cat([torch.where(r>=0, (h+r)*.5, small),
                          torch.where(r<=0, (h-r)*.5, small)], 1)
    parts = [r, -r]
    if kind == P4:
        parts += [z.imag, -z.imag]
    return torch.cat(parts, 1).relu()


def bins(p, x, kind):
    """对已归一压力 [1,nt,道] 先分极性，再按秒积分，尾箱零填充。"""
    c = split(f.morlet_feature(p, x, 'CW'), kind)
    nt = x.shape[1]
    padded = torch.nn.functional.pad(c, (0, (-nt) % p.time_bin))
    return padded.unflatten(-1, (-1, p.time_bin)).sum(-1)*p.dt


class Objective:
    """返回每道损失，附带 PS2-L2 密度口径与本批 Sinkhorn 最大残差。"""
    def __init__(self, size, kind):
        require(kind in METHODS, kind)
        self.kind = kind
        self.dt = DT[size]
        self.bands = [Misfit_WS_dUOT(**p) for p in parameters(size, kind)]
        self.residual = self.iterations = 0

    def __call__(self, syn, obs, mask=None):
        """合成与观测压力同形，mask [炮,道]。返回 [炮,道] 主损失和可选密度损失。"""
        active = obs.abs().amax(1)>0
        if mask is not None:
            active = active & mask
        self.residual = self.iterations = 0
        if not active.any():
            zero = syn[:, :0].sum(1)
            return zero, zero if self.kind == PL else None
        x, y, valid = f.pack_active(syn, obs, active)
        if self.kind == L2:
            v = .5*self.dt*(x-y).square().sum(1)
            return syn.new_zeros(valid.shape).masked_scatter(valid, v.flatten()), None
        values, densities = [], []
        for p in self.bands:
            if self.kind == WS:
                # 原始压力交给历史实现，仅在此处打包，避免二次峰值归一。
                a,b = [u.transpose(1,2)[valid].T.unsqueeze(0) for u in (syn,obs)]
                v = p.trace_losses(a,b).flatten()
            else:
                a,b = bins(p,x,self.kind), bins(p,y,self.kind)
                mass = b.sum(-1,keepdim=True).mean(1,keepdim=True).clamp_min(p.mass_floor)
                a,b = a/mass, b/mass
                if self.kind == PL:
                    power = .5*(a-b).square().mean(1)
                    v = power.sum(-1)
                    widths = torch.arange(x.shape[1],0,-p.time_bin,device=x.device).clamp_max(p.time_bin)
                    densities.append((power/(widths.to(x.dtype)*p.dt)).sum(-1))
                else:
                    t = p._bin_times(x.shape[1],x.device,x.dtype)
                    cost = .5*(t[:,None]-t[None,:]).square()
                    # 保留特征中的精确零，仅在进入原生对数求解器时沿用 1e-12 保护。
                    div = p.divergence(a.flatten(0,1).clamp_min(1e-12),
                                       b.flatten(0,1).clamp_min(1e-12),cost)
                    v = div.reshape(a.shape[:2]).mean(1)
            values.append(v)
            self.residual = max(self.residual,p.last_relative_residual or 0.)
            self.iterations = max(self.iterations,p.last_iterations or 0)
        loss = syn.new_zeros(valid.shape).masked_scatter(valid,torch.stack(values).mean(0))
        density = (syn.new_zeros(valid.shape).masked_scatter(valid,torch.stack(densities).mean(0))
                   if densities else None)
        return loss,density
