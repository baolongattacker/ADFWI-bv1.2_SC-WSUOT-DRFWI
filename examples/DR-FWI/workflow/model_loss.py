"""复用冻结参数化和失配。Vp 单位 m/s，压力维度 [炮,时间,道]。"""

import numpy as np
import torch

from ADFWI.fwi.misfit.base import Misfit
from marmousi_working_window_common import make_ws_duot, rms_fp64
import run_sc_wsuot_imaging as imaging
from run_sc_wsuot_small import SEED, ZeroInitDeltaNet

from .data_io import BOUNDS, DT, NT, SHAPE, WATER_ROWS, require

GRID_SIGMA = 4  # 网格点，约 50 m
WS_CONFIG = dict(amplitude_floor=1e-3, mass_floor=1e-6, max_iter=512, tolerance=1e-5)


class SedimentDelta(torch.nn.Module):
    """保留网络增量（m/s），在前向与反传中同时冻结指定的水层。"""

    def __init__(self, network, water_rows):
        super().__init__()
        self.network = network
        self.water_rows = water_rows

    def forward(self):
        delta = self.network()[self.water_rows:]
        return torch.nn.functional.pad(delta, (0, 0, self.water_rows, 0))


class GridDelta(torch.nn.Module):
    """逐点学习 [z,x] 网格上的速度增量（m/s）。"""

    def __init__(self, pixels):
        super().__init__()
        self.pixels = pixels

    def forward(self):
        return self.pixels


class SmoothGrid(torch.nn.Module):
    """将沉积层自由像素 [z,x] 以可微高斯卷积映射为 m/s 增量。"""

    def __init__(self, device):
        super().__init__()
        self.pixel = torch.nn.Parameter(torch.zeros((1, 1, SHAPE[0] - WATER_ROWS, SHAPE[1]), device=device))
        self.radius = round(4 * GRID_SIGMA)
        axis = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32, device=device)
        kernel = torch.exp(-.5 * (axis / GRID_SIGMA).square())
        self.register_buffer("kernel", kernel / kernel.sum())

    def forward(self):
        r = self.radius
        x = torch.nn.functional.conv2d(torch.nn.functional.pad(self.pixel, (r, r, 0, 0), mode="replicate"), self.kernel[None, None, None, :])
        x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (0, 0, r, r), mode="replicate"), self.kernel[None, None, :, None])
        return torch.nn.functional.pad(x[0, 0], (0, 0, WATER_ROWS, 0))


class CenterSediment(torch.nn.Module):
    """扣除沉积层增量均值并冻结水层。两种参数化采用同一结构约束。"""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self):
        delta = self.network()[WATER_ROWS:]
        return torch.nn.functional.pad(delta - delta.mean(), (0, 0, WATER_ROWS, 0))


def make_network(method, device):
    """构造零起步的平滑网格或四级上采样 CNN，输入固定且冻结水层。"""
    if method == "smooth_grid":
        return CenterSediment(SmoothGrid(device))
    torch.manual_seed(SEED)
    cnn = imaging.CNN(SHAPE, in_channels=[64, 64, 48, 32, 16], unit=1000., device=device).to(device)
    latent = cnn.random_latent_vector
    del cnn.random_latent_vector
    cnn.register_buffer("random_latent_vector", latent)
    return CenterSediment(ZeroInitDeltaNet(cnn))


def operator(case, velocity, pulse, cells, device, *, trainable=False, network=None):
    """构造同一 [z,x] 物性、炮检和 Split-PML 的 ADFWI 压力算子。"""
    cfg = dict(nx=601, nz=221, dx_m=12.5, dz_m=12.5, nt=len(pulse), dt_s=DT,
               source_f0_hz=10., acquisition_z=2, vp_bound_m_s=BOUNDS, abc_type="split_pml", nabc=cells)
    model = imaging.make_model(velocity, case["rho"], cfg, device, trainable=trainable, network=network)
    survey = imaging.make_survey(case, cfg, pulse)
    prop = imaging.make_propagator(model, survey, device, config=cfg)
    prop.record_velocity = False
    return prop, survey


def pressure(case, velocity, pulse, cells, device):
    """返回三炮压力 [炮, Time, 道]，不保留自动微分图。"""
    prop, _ = operator(case, velocity, pulse, cells, device)
    with torch.no_grad():
        result = prop.forward(checkpoint_segments=0)["p"].cpu().numpy()
    require(np.isfinite(result).all(), f"{cells} 格正演压力出现非有限值")
    return result


class WindowLoss(Misfit):
    """共同冻结窗与道掩码，平方 L2 或 WS-dUOT 逐道求和，不按微批归一化。"""

    _supports_shot_index = True

    def __init__(self, kind, band, taper, mask, device, *, cache=False):
        self.taper = torch.as_tensor(taper.astype(np.float32), device=device)
        self.mask = torch.as_tensor(mask, device=device)
        self.ws = None
        self.sinkhorn = []
        if kind == "ws_duot":
            self.ws, _ = make_ws_duot(DT, NT, band, trace_mask=self.mask,
                                     cache_observed=cache, **WS_CONFIG)

    def forward(self, syn, obs, shot_index):
        syn, obs = syn * self.taper, obs * self.taper
        if self.ws is None:
            values = .5 * DT * (syn - obs).square().sum(dim=1) * self.mask[shot_index]
        else:
            values = self.ws.trace_losses(syn, obs, shot_index=shot_index)
            self.sinkhorn.append((self.ws.last_iterations, self.ws.last_residual))
        objective = values.sum()
        require(bool(torch.isfinite(objective)), "失配出现非有限值")
        return objective


class ScaledLoss(WindowLoss):
    """保留掩码和时间窗，仅对平方 L2 乘冻结的压力 RMS 平方倒数。"""

    def __init__(self, arm, band, taper, mask, device, scale):
        super().__init__(arm, band, taper, mask, device)
        self.scale = scale

    def forward(self, syn, obs, shot_index):
        return self.scale * super().forward(syn, obs, shot_index)


def build_stage(cfg, bundle, initial, device):
    """构造传播器、参数网络与优化失配，保持各数据集已有的数学口径。"""
    tr = cfg["training"]
    kind = "ws_duot" if tr["loss_type"] == "ws_duot" else "l2"
    band = cfg["band_hz"]
    if cfg["dataset"] == "marmousi_25m":
        import run_marmousi_working_inversion as legacy
        recipe = dict(lr=tr["lr"], decay_every=tr["decay_every"], decay=tr["decay"],
                      depth_taper=tr.get("depth_taper"))
        fwi, _, _ = legacy.make_fwi(bundle["case"], band, kind, initial, recipe, 1, device)
        return fwi.propagator, fwi.model.DIP_model_vp, fwi.loss_fn
    method = tr["parameterization"]
    if method == "grid":
        pixels = torch.nn.Parameter(torch.zeros(SHAPE, device=device))
        network = GridDelta(pixels)
        network = (CenterSediment(network) if tr["center_sediment"]
                   else SedimentDelta(network, WATER_ROWS))
    else:
        network = make_network(method, device)
        if not tr["center_sediment"]:
            network = SedimentDelta(network.network, WATER_ROWS)
    scale = 1.
    if kind == "l2":
        # 平方 L2：0.5*dt*sum((窗乘压力差)^2)，仅用冻结观测压力 RMS 缩放。
        pressure = np.transpose(bundle["obs"] * bundle["taper"], (0, 2, 1))[bundle["mask"]]
        rms = rms_fp64(pressure)
        if not np.isfinite(rms) or rms <= 0:
            raise ValueError("冻结压力 RMS 无效")
        scale = rms ** -2
    loss = ScaledLoss(kind, band, bundle["taper"], bundle["mask"], device, scale)
    prop, _ = operator(bundle["case"], initial, bundle["pulse"], cfg["pml"]["cells"], device, network=network)
    return prop, network, loss


def objective(prop, loss, obs, tr, *, backward):
    """按冻结炮顺序累加失配；需要时把梯度累加到同一参数网络。"""
    diagnostics = loss.sinkhorn if hasattr(loss, "sinkhorn") else loss.residuals
    diagnostics.clear()
    total = 0.
    batch = tr["batch_size"]
    with torch.set_grad_enabled(backward):
        for begin in range(0, len(obs), batch):
            indices = np.arange(begin, min(begin + batch, len(obs)))
            pred = prop.forward(shot_index=indices, checkpoint_segments=tr["checkpoint_segments"] if backward else 0)["p"]
            value = loss.forward(pred, obs[indices], indices)
            if backward:
                value.backward()
            total += float(value.detach())
    if not np.isfinite(total):
        raise ValueError("目标函数非有限")
    return total
