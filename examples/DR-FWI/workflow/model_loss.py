"""双后端声学传播算子、共享参数化（grid/smooth_grid/deep_cnn）与阶段失配。

Vp 单位 m/s，压力维度 [炮,时间,道]，零 SciPy/Matplotlib/skimage 顶层依赖。
"""

import math
import numpy as np
import torch
import torch.nn.functional as F

from ADFWI.dip import DIP_AcousticModel
from ADFWI.dip.model.CNN import CNN
from ADFWI.fwi.misfit import Misfit_WS_dUOT
from ADFWI.fwi.misfit.base import Misfit
from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT_PerBand
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator
from ADFWI.survey import Receiver, Source, Survey
from marmousi_working_window_common import make_ws_duot, rms_fp64, ws_duot_params

from .config import VALIDATED_LOSSES, WS_REFERENCE_KEYS, WS_SCALE_KEYS, resolve_backend
from .data_io import BOUNDS, DT, NT, SHAPE, WATER_ROWS, require

SEED = 1234
GRID_SIGMA = 4  # 网格点，约 50 m
WS_CONFIG = dict(amplitude_floor=1e-3, mass_floor=1e-6, max_iter=512, tolerance=1e-5)


class ZeroInitDeltaNet(torch.nn.Module):
    """从无随机前向的骨干输出中减去固定初值，返回 m/s 速度增量。"""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        with torch.no_grad():
            self.register_buffer("initial_output", backbone().detach().clone())

    def forward(self):
        return self.backbone() - self.initial_output


class SedimentDelta(torch.nn.Module):
    """保留网络增量（m/s），在前向与反传中同时冻结指定的水层。"""

    def __init__(self, network, water_rows):
        super().__init__()
        self.network = network
        self.water_rows = int(water_rows)

    def forward(self):
        if self.water_rows <= 0:
            return self.network()
        delta = self.network()[self.water_rows:]
        return F.pad(delta, (0, 0, self.water_rows, 0))


class GridDelta(torch.nn.Module):
    """逐点学习 [z,x] 网格上的速度增量（m/s）。"""

    def __init__(self, pixels):
        super().__init__()
        self.pixels = pixels

    def forward(self):
        return self.pixels


class PhysicalGrid(torch.nn.Module):
    """V4-DW 的原位 FP32 Adam 速度参数 [z,x] (m/s)。"""

    def __init__(self, vp):
        super().__init__()
        self.vp = vp


class SmoothGrid(torch.nn.Module):
    """将沉积层自由像素 [z,x] 以可微高斯卷积映射为 m/s 增量。"""

    def __init__(self, device, *, shape=SHAPE, water_rows=WATER_ROWS, sigma=GRID_SIGMA):
        super().__init__()
        self.water_rows = int(water_rows)
        self.sigma = float(sigma)
        nz, nx = int(shape[0]), int(shape[1])
        self.pixel = torch.nn.Parameter(
            torch.zeros((1, 1, nz - self.water_rows, nx), device=device)
        )
        self.radius = max(1, round(4 * self.sigma))
        axis = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32, device=device)
        kernel = torch.exp(-0.5 * (axis / self.sigma).square())
        self.register_buffer("kernel", kernel / kernel.sum())

    def forward(self):
        r = self.radius
        x = F.conv2d(F.pad(self.pixel, (r, r, 0, 0), mode="replicate"), self.kernel[None, None, None, :])
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), self.kernel[None, None, :, None])
        if self.water_rows <= 0:
            return x[0, 0]
        return F.pad(x[0, 0], (0, 0, self.water_rows, 0))


class CenterSediment(torch.nn.Module):
    """扣除沉积层增量均值并冻结水层。"""

    def __init__(self, network, water_rows=WATER_ROWS):
        super().__init__()
        self.network = network
        self.water_rows = int(water_rows)

    def forward(self):
        if self.water_rows <= 0:
            delta = self.network()
            return delta - delta.mean()
        delta = self.network()[self.water_rows:]
        return F.pad(delta - delta.mean(), (0, 0, self.water_rows, 0))


def make_network(
    method,
    device,
    *,
    shape=SHAPE,
    water_rows=WATER_ROWS,
    center_sediment=True,
    grid_sigma=GRID_SIGMA,
    cnn_channels=(64, 64, 48, 32, 16),
    cnn_canvas_shape=None,
    cnn_freeze_conv=False,
    cnn_unit=1000.0,
    cnn_random_state_num=100,
):
    """构造零起步的 grid / smooth_grid / deep_cnn，输入固定且冻结水层。"""
    nz, nx = int(shape[0]), int(shape[1])
    if method == "grid":
        pixels = torch.nn.Parameter(torch.zeros((nz, nx), device=device))
        base = GridDelta(pixels)
    elif method == "smooth_grid":
        base = SmoothGrid(device, shape=(nz, nx), water_rows=water_rows, sigma=grid_sigma)
    elif method == "deep_cnn":
        canvas = (nz, nx) if cnn_canvas_shape is None else tuple(cnn_canvas_shape)
        if canvas[0] < nz or canvas[1] < nx:
            raise ValueError("CNN 画布不能小于物理网格 [nz, nx]")
        torch.manual_seed(SEED)
        cnn = CNN(
            canvas,
            in_channels=list(cnn_channels),
            unit=float(cnn_unit),
            dropout_prob=0.0,
            random_state_num=int(cnn_random_state_num),
            device=device,
        ).to(device)
        # 画布决定粗特征网格，原生中心裁切恢复物理尺寸，再记录零增量参考输出。
        cnn.h_v0, cnn.w_v0 = nz, nx
        if cnn_freeze_conv:
            cnn.CNN_Blocks.requires_grad_(False)
            cnn.CNN_out.requires_grad_(False)
        base = ZeroInitDeltaNet(cnn)
    else:
        raise ValueError(f"未知参数化类型：{method!r}")
    if center_sediment:
        return CenterSediment(base, water_rows=water_rows)
    return SedimentDelta(base, water_rows=water_rows)


def smooth_sediment_gradient(grad, water_rows, sigma_zx):
    """与 V4-DW 完全一致的沉积层反射高斯平滑，水层梯度严格置零。"""
    rows = int(water_rows)
    field = grad[None, None, rows:, :]
    for axis, sigma in ((-1, float(sigma_zx[1])), (-2, float(sigma_zx[0]))):
        if sigma <= 0:
            continue
        radius = math.ceil(4.0 * sigma)
        offsets = torch.arange(-radius, radius + 1, device=grad.device, dtype=grad.dtype)
        weight = torch.exp(-0.5 * (offsets / sigma).square())
        weight = weight / weight.sum()
        if axis == -1:
            field = F.conv2d(F.pad(field, (radius, radius, 0, 0), mode="reflect"), weight.view(1, 1, 1, -1))
        else:
            field = F.conv2d(F.pad(field, (0, 0, radius, radius), mode="reflect"), weight.view(1, 1, -1, 1))
    if rows <= 0:
        return field[0, 0]
    return F.pad(field[0, 0], (0, 0, rows, 0))


def observation_peak(obs):
    """与 V2/V4-DW 完全一致的逐道峰值归一化分母：仅零峰值置 1.0。"""
    peak = obs.abs().amax(dim=1, keepdim=True)
    return torch.where(peak > 0, peak, torch.ones_like(peak))


def peak_normalized_l2(syn, obs, *, dt=DT, peak=None, mask=None):
    """V2/V4-DW 逐道峰值归一化 L2：0.5 * dt * sum(((syn - obs) / safe_peak)^2)。"""
    safe_peak = observation_peak(obs) if peak is None else peak
    per_trace = 0.5 * float(dt) * ((syn - obs) / safe_peak).square().sum(dim=1)
    if mask is not None:
        per_trace = per_trace * mask
    return per_trace.sum()


def _make_survey(case, pulse, *, dt_s, source_f0_hz):
    nt = int(len(pulse))
    source_x = np.asarray(case["source_x"], dtype=np.int64)
    if "source_z" in case:
        source_z = np.asarray(case["source_z"], dtype=np.int64)
    else:
        source_z = np.full(source_x.size, int(case.get("acquisition_z", 2)), dtype=np.int64)
    receiver_x = np.asarray(case["receiver_x"], dtype=np.int64)
    if "receiver_z" in case:
        receiver_z = np.asarray(case["receiver_z"], dtype=np.int64)
    else:
        receiver_z = np.full(receiver_x.size, int(case.get("acquisition_z", 2)), dtype=np.int64)

    source = Source(nt, float(dt_s), float(source_f0_hz))
    for ix, iz in zip(source_x, source_z):
        source.add_source(int(ix), int(iz), pulse, "mt", np.eye(3))
    receiver = Receiver(nt, float(dt_s))
    receiver.add_receivers(receiver_x, receiver_z, "pr")
    return Survey(source, receiver)


def operator(
    case,
    velocity,
    pulse,
    cells,
    device,
    *,
    trainable=False,
    network=None,
    cfg=None,
    stage=None,
    bounds=None,
):
    """构造 ADFWI 或 Deepwave 统一声学压力算子，返回 (propagator, survey)。"""
    vp_arr = np.asarray(velocity, dtype=np.float32)
    rho_arr = np.asarray(case["rho"], dtype=np.float32)
    nz, nx = vp_arr.shape
    dx_m = float(case.get("dx_m", 12.5))
    dz_m = float(case.get("dz_m", 12.5))
    dt_s = float(case.get("dt_s", DT))
    vp_bounds = tuple(bounds) if bounds is not None else BOUNDS

    backend = resolve_backend(cfg) if cfg is not None else "adfwi"
    pml_cfg = cfg["pml"] if cfg is not None else {"type": "split_pml", "cells": int(cells)}
    free_surface = bool(pml_cfg.get("free_surface", False))
    nabc = int(cells)

    if backend == "deepwave":
        pml_freq = float(
            (stage.get("pml_freq_hz") if stage is not None and stage.get("pml_freq_hz") is not None
             else pml_cfg["pml_freq_hz"])
        )
        max_vel = float(pml_cfg["max_vel_m_s"])
        accuracy = int(pml_cfg["accuracy"])
        strict_step_ratio_one = bool(pml_cfg["strict_step_ratio_one"])
        source_f0 = pml_freq
        abc_type = "PML"
    else:
        source_f0 = 10.0
        abc_type = "split_pml"

    survey = _make_survey(case, pulse, dt_s=dt_s, source_f0_hz=source_f0)
    common_model = dict(
        vp_bound=vp_bounds,
        auto_update_rho=False,
        auto_update_vp=False,
        free_surface=free_surface,
        abc_type=abc_type,
        nabc=nabc,
        device=device,
    )
    if network is None:
        model = AcousticModel(0, 0, nx, nz, dx_m, dz_m, vp_arr, rho_arr, vp_grad=trainable, **common_model)
    else:
        model = DIP_AcousticModel(
            0, 0, nx, nz, dx_m, dz_m,
            DIP_model_vp=network,
            reparameterization_strategy="vel_diff",
            reparameterization_inputs="random",
            vp_init=vp_arr,
            rho_init=rho_arr,
            **common_model,
        )

    if backend == "deepwave":
        prop = AcousticPropagator(
            model,
            survey,
            device=device,
            backend="deepwave",
            pml_freq=pml_freq,
            max_vel=max_vel,
            accuracy=accuracy,
            strict_step_ratio_one=strict_step_ratio_one,
            record_velocity=False,
            record_illumination=False,
        )
    else:
        prop = AcousticPropagator(model, survey, device=device, backend="adfwi", record_velocity=False)
        prop.boundary_condition(vmax=vp_bounds[1])
    return prop, survey


def pressure(case, velocity, pulse, cells, device, *, cfg=None, stage=None, bounds=None):
    """返回压力 [炮, 时间, 道]，不保留自动微分图。"""
    prop, _ = operator(case, velocity, pulse, cells, device, cfg=cfg, stage=stage, bounds=bounds)
    with torch.no_grad():
        result = prop.forward(checkpoint_segments=0)["p"].cpu().numpy()
    require(np.isfinite(result).all(), f"{cells} 格正演压力出现非有限值")
    return result


class WindowLoss(Misfit):
    """共同冻结窗与道掩码，平方 L2 或 WS-dUOT 逐道求和，不按微批归一化。"""

    _supports_shot_index = True

    def __init__(self, kind, band, taper, mask, device, *, cache=False):
        super().__init__()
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


def resolve_ws_params(dt_s, nt, band, ws_config=None):
    """按采样间隔(s)、记录点数和频带(Hz)标定，返回含 ε、ρ (s²) 的实际 WS 参数。"""
    options = dict(ws_config or {})
    per_band = options.pop("per_band_matched", False)
    reference = {key: options.pop(key) for key in WS_REFERENCE_KEYS if key in options}
    if per_band and any(key in options for key in WS_SCALE_KEYS):
        raise ValueError("ws_config.per_band_matched=True 与 J、epsilon、rho、time_bin 标量覆盖互斥")
    params = None
    if "frequencies" in options:
        frequencies = options.pop("frequencies")
    else:
        # 保留现有基准的整数 Hz 标定规则，显式中心频率不取整。
        high = band[1] if isinstance(band, (list, tuple)) else band
        params = ws_duot_params(dt_s, nt, int(round(high)))
        frequencies = params["frequencies"]

    defaults = dict(WS_CONFIG, chunk_size=128, cache_observed=False,
                    pre_trace_normalize=True, trace_normalize=False)
    defaults.update(options)
    if per_band:
        # 先统一校验频点，再按各频带标定分箱与传输尺度。
        if params is None:
            frequencies = Misfit_WS_dUOT.calibrate_time_params(dt_s, nt, frequencies)["frequencies"]
        reference.setdefault("bin_dt_ref", 0.025)
        bands = [
            {**Misfit_WS_dUOT.calibrate_time_params(dt_s, nt, (freq,), max_bins=256, **reference), **defaults}
            for freq in frequencies
        ]
        return dict(per_band_matched=True, frequencies=list(frequencies), bands=bands)
    if params is None or reference:
        params = Misfit_WS_dUOT.calibrate_time_params(dt_s, nt, frequencies, **reference)
    params.update(defaults)
    return params


def _build_ws_misfit(dt_s, nt, band, mask, ws_config=None):
    """用最终参数和 [炮,道] 有效掩码构造当前阶段的 WS-dUOT。"""
    params = resolve_ws_params(dt_s, nt, band, ws_config)
    if params.get("per_band_matched"):
        return Misfit_WS_dUOT_PerBand([
            dict(dt=dt_s, trace_mask=mask, **band_params) for band_params in params["bands"]
        ])
    return Misfit_WS_dUOT(dt_s, trace_mask=mask, **params)


def effective_observation(obs, direct, taper, preprocessed):
    """返回同口径压力 [炮,时间,道]。已处理观测不重复扣直达波或加窗。"""
    if preprocessed:
        return obs
    return (obs if direct is None else obs - direct) * taper


class StageLoss(Misfit):
    """对阶段失配统一应用直达波扣除、末端窗与采集掩码。"""

    _supports_shot_index = True

    def __init__(
        self,
        loss_type,
        *,
        dt_s,
        nt,
        band,
        taper,
        mask,
        device,
        obs_all=None,
        direct_all=None,
        subtract_direct=False,
        obs_preprocessed=False,
        l2_scale=1.0,
        hybrid_weight=None,
        ws_config=None,
        v4_peak_reduction=False,
    ):
        super().__init__()
        if loss_type not in VALIDATED_LOSSES:
            raise ValueError(f"不支持的失配类型：{loss_type!r}")
        if loss_type == "hybrid" and (
                hybrid_weight is None or not math.isfinite(hybrid_weight) or hybrid_weight < 0):
            raise ValueError("hybrid 失配要求有限非负的 hybrid_weight")
        self.loss_type = loss_type
        self.dt_s = float(dt_s)
        self.obs_preprocessed = bool(obs_preprocessed)
        self.subtract_direct = bool(subtract_direct)
        self.l2_scale = float(l2_scale)
        self.hybrid_weight = float(hybrid_weight) if hybrid_weight is not None else 0.0
        self.v4_peak_reduction = v4_peak_reduction
        taper_arr = np.asarray(taper, dtype=np.float32)
        if taper_arr.ndim == 1:
            taper_arr = taper_arr[None, :, None]
        self.taper = torch.as_tensor(taper_arr, device=device)
        self.mask = torch.as_tensor(np.asarray(mask, dtype=bool), device=device)
        if self.subtract_direct:
            if direct_all is None:
                raise ValueError("开启直达波扣除时必须提供 direct 场")
            self.direct = torch.as_tensor(np.asarray(direct_all, dtype=np.float32), device=device)
        else:
            self.direct = None

        self.obs_peak = None
        if loss_type in ("l2_peak", "hybrid") and obs_all is not None:
            obs_t = torch.as_tensor(np.asarray(obs_all, dtype=np.float32), device=device)
            obs_eff = effective_observation(obs_t, self.direct, self.taper, self.obs_preprocessed)
            self.obs_peak = observation_peak(obs_eff)

        self.ws = None
        if loss_type in ("ws_duot", "ws_l2", "hybrid"):
            self.ws = _build_ws_misfit(self.dt_s, int(nt), band, self.mask, ws_config=ws_config)

        self.sinkhorn = []
        self.components = []

    def _select_indices(self, shot_index, device):
        return torch.as_tensor(shot_index, device=device, dtype=torch.long)

    def _preprocess(self, syn, obs, shot_index):
        idx = self._select_indices(shot_index, syn.device)
        direct = self.direct.index_select(0, idx) if self.direct is not None else None
        taper = self.taper.index_select(0, idx) if self.taper.shape[0] > 1 else self.taper
        syn_eff = effective_observation(syn, direct, taper, False)
        obs_eff = effective_observation(obs, direct, taper, self.obs_preprocessed)
        return syn_eff, obs_eff, idx

    def _peak_l2(self, syn, obs, idx, active_mask):
        peak = self.obs_peak.index_select(0, idx) if self.obs_peak is not None else observation_peak(obs)
        if self.v4_peak_reduction:
            # V4-DW 在全有效炮道上直接归约，保留 FP32 求和顺序以便逐比特复核。
            return .5 * self.dt_s * ((syn - obs) / peak).square().sum()
        return peak_normalized_l2(syn, obs, dt=self.dt_s, peak=peak, mask=active_mask)

    def forward(self, syn, obs, shot_index, *, component=None):
        syn_eff, obs_eff, idx = self._preprocess(syn, obs, shot_index)
        active_mask = self.mask.index_select(0, idx)
        kind = self.loss_type if component is None else component
        j_ws = None
        j_l2 = None

        if kind == "l2_squared":
            per_trace = 0.5 * self.dt_s * (syn_eff - obs_eff).square().sum(dim=1) * active_mask
            j_l2 = self.l2_scale * per_trace.sum()
            total = j_l2
        elif kind == "l2_peak":
            j_l2 = self._peak_l2(syn_eff, obs_eff, idx, active_mask)
            total = j_l2
        elif kind == "ws_duot":
            values = self.ws.trace_losses(syn_eff, obs_eff, shot_index=shot_index)
            self.sinkhorn.append((self.ws.last_iterations, self.ws.last_residual))
            j_ws = values.sum()
            total = j_ws
        elif kind == "ws_l2":
            j_ws = self.ws.trace_l2_losses(syn_eff, obs_eff, shot_index=shot_index).sum()
            total = j_ws
        else:  # hybrid
            values = self.ws.trace_losses(syn_eff, obs_eff, shot_index=shot_index)
            self.sinkhorn.append((self.ws.last_iterations, self.ws.last_residual))
            j_ws = values.sum()
            j_l2 = self._peak_l2(syn_eff, obs_eff, idx, active_mask)
            total = j_ws + self.hybrid_weight * j_l2

        require(bool(torch.isfinite(total)), "失配出现非有限值")
        self.components.append(dict(
            j_ws=float(j_ws.detach()) if j_ws is not None else None,
            j_l2=float(j_l2.detach()) if j_l2 is not None else None,
            total=float(total.detach()),
        ))
        return total


def build_stage(cfg, bundle, initial, device, *, stage=None):
    """构造双后端传播器、共享参数化网络与已验证失配。"""
    tr = cfg["training"]
    backend = resolve_backend(cfg)
    loss_type = stage["loss_type"] if stage is not None else tr["loss_type"]
    band = stage["band_hz"] if stage is not None else cfg["band_hz"]
    if cfg["dataset"] == "marmousi_25m" and backend == "adfwi":
        from ._marmousi_25m import make_fwi
        kind = "ws_duot" if loss_type == "ws_duot" else "l2"
        recipe = dict(lr=tr["lr"], decay_every=tr["decay_every"], decay=tr["decay"],
                      depth_taper=tr.get("depth_taper"))
        fwi, _, _ = make_fwi(bundle["case"], band, kind, initial, recipe, 1, device)
        return fwi.propagator, fwi.model.DIP_model_vp, fwi.loss_fn

    shape = tuple(initial.shape)
    water_rows = int(bundle.get("water_rows", WATER_ROWS))
    method = tr["parameterization"]
    v4_dw = bool(bundle.get("manifest", {}).get("v4_dw"))
    physical_grid = v4_dw and method == "grid" and not tr["center_sediment"]
    network = None if physical_grid else make_network(
        method,
        device,
        shape=shape,
        water_rows=water_rows,
        center_sediment=bool(tr["center_sediment"]),
        grid_sigma=tr.get("grid_sigma", GRID_SIGMA),
        cnn_channels=tr.get("cnn_channels", (64, 64, 48, 32, 16)),
        cnn_canvas_shape=tr.get("cnn_canvas_shape"),
        cnn_freeze_conv=tr.get("cnn_freeze_conv", False),
        cnn_unit=tr.get("cnn_unit", 1000.0),
        cnn_random_state_num=tr.get("cnn_random_state_num", 100),
    )

    dt_s = float(bundle.get("dt_s", DT))
    nt = int(len(bundle["pulse"]))
    prep = cfg.get("preprocessing", {})
    subtract_direct = bool(prep.get("subtract_direct", False))
    obs_preprocessed = bool(bundle.get("obs_preprocessed", False))

    # 保持历史 221×601 Split-PML 路径与 ScaledLoss 的数值等价性
    if (backend == "adfwi" and cfg["dataset"] == "marmousi_221x601"
            and loss_type in ("l2_squared", "ws_duot") and not subtract_direct
            and not obs_preprocessed and (stage or tr).get("ws_config") is None):
        kind = "ws_duot" if loss_type == "ws_duot" else "l2"
        scale = 1.0
        if kind == "l2":
            obs_tapered = np.transpose(bundle["obs"] * bundle["taper"], (0, 2, 1))[bundle["mask"]]
            rms = rms_fp64(obs_tapered)
            if not np.isfinite(rms) or rms <= 0:
                raise ValueError("冻结压力 RMS 无效")
            scale = rms ** -2
        loss = ScaledLoss(kind, band, bundle["taper"], bundle["mask"], device, scale)
    else:
        l2_scale = 1.0
        if loss_type == "l2_squared":
            obs_for_rms = effective_observation(
                bundle["obs"], bundle.get("direct") if subtract_direct else None, bundle["taper"], obs_preprocessed)
            active_obs = np.transpose(obs_for_rms, (0, 2, 1))[bundle["mask"]]
            rms = rms_fp64(active_obs)
            if not np.isfinite(rms) or rms <= 0:
                raise ValueError("冻结压力 RMS 无效")
            l2_scale = rms ** -2
        hybrid_weight = stage["hybrid_weight"] if stage is not None else tr.get("hybrid_weight")
        calibration = (stage if stage is not None else tr).get("hybrid_calibration")
        ws_cfg = stage["ws_config"] if stage is not None else tr.get("ws_config")
        loss = StageLoss(
            loss_type,
            dt_s=dt_s,
            nt=nt,
            band=band,
            taper=bundle["taper"],
            mask=bundle["mask"],
            device=device,
            obs_all=bundle["obs"],
            direct_all=bundle.get("direct"),
            subtract_direct=subtract_direct,
            obs_preprocessed=obs_preprocessed,
            l2_scale=l2_scale,
            hybrid_weight=1.0 if calibration is not None else hybrid_weight,
            ws_config=ws_cfg,
            v4_peak_reduction=bool(v4_dw and bundle["mask"].all()),
        )

    prop, _ = operator(
        bundle["case"],
        initial,
        bundle["pulse"],
        cfg["pml"]["cells"],
        device,
        network=network,
        cfg=cfg,
        stage=stage,
        bounds=bundle["bounds"],
        trainable=physical_grid,
    )
    if physical_grid:
        network = PhysicalGrid(prop.model.vp)
    return prop, network, loss


def _apply_grid_gradient_smoothing(network, water_rows, sigma_zx):
    """对 grid 参数化的沉积层像素梯度执行 V4-DW 反射高斯平滑。"""
    if isinstance(network, PhysicalGrid) and network.vp.grad is not None:
        with torch.no_grad():
            if sigma_zx is not None:
                network.vp.grad.copy_(smooth_sediment_gradient(network.vp.grad, water_rows, sigma_zx))
            network.vp.grad[:water_rows].zero_()
        return
    if sigma_zx is None:
        return
    base = getattr(network, "network", network)
    if isinstance(base, GridDelta) and base.pixels.grad is not None:
        with torch.no_grad():
            base.pixels.grad.copy_(smooth_sediment_gradient(base.pixels.grad, water_rows, sigma_zx))


def objective(
    prop,
    loss,
    obs,
    tr,
    *,
    backward,
    checkpoint_segments=None,
    grad_sigma_zx=None,
    water_rows=0,
    network=None,
    component=None,
    gradient_vp=None,
):
    """按冻结炮顺序累加失配；需要时把梯度累加到同一参数网络。"""
    if hasattr(loss, "sinkhorn"):
        loss.sinkhorn.clear()
    elif hasattr(loss, "residuals"):
        loss.residuals.clear()
    if hasattr(loss, "components"):
        loss.components.clear()

    total = 0.0
    batch = int(tr["batch_size"])
    segs = int(tr["checkpoint_segments"] if checkpoint_segments is None else checkpoint_segments)
    with torch.set_grad_enabled(backward):
        for begin in range(0, len(obs), batch):
            indices = np.arange(begin, min(begin + batch, len(obs)))
            pred = prop.forward(
                shot_index=indices,
                checkpoint_segments=segs if backward else 0,
            )["p"]
            value = (loss.forward(pred, obs[indices], indices) if component is None
                     else loss.forward(pred, obs[indices], indices, component=component))
            if backward:
                # 在参数化 Jacobian 和优化前平滑之前累积 dJ/dVp，微批结束立即移除钩子。
                if gradient_vp is None:
                    value.backward()
                else:
                    def collect_vp(grad):
                        """累加当前微批对物理速度 [z,x] 的梯度，不改变反传。"""
                        gradient_vp.add_(grad.detach())
                    with prop.model.vp.register_hook(collect_vp):
                        value.backward()
            total += float(value.detach())
    if backward and network is not None:
        _apply_grid_gradient_smoothing(network, water_rows, grad_sigma_zx)
    if not np.isfinite(total):
        raise ValueError("目标函数非有限")
    return total


def hybrid_physical_gradients(cfg, bundle, stage, vp, loss, obs, device, segments):
    """在物理 Vp (m/s, [z,x]) 上累加全训练炮的两项独立梯度，不做平滑或参数化变换。"""
    prop, _ = operator(
        bundle["case"], vp.detach().cpu().numpy(), bundle["pulse"], cfg["pml"]["cells"],
        device, trainable=True, cfg=cfg, stage=stage, bounds=bundle["bounds"],
    )
    terms, gradients, component_rows = [], [], []
    sinkhorn = []
    for component in ("ws_duot", "l2_peak"):
        prop.model.vp.grad = None
        terms.append(objective(prop, loss, obs, cfg["training"], backward=True,
                               checkpoint_segments=segments, component=component))
        gradients.append(prop.model.vp.grad.detach())
        component_rows.append(list(loss.components))
        sinkhorn.extend(loss.sinkhorn)
    loss.components[:] = [dict(j_ws=ws["j_ws"], j_l2=l2["j_l2"])
                          for ws, l2 in zip(*component_rows)]
    loss.sinkhorn[:] = sinkhorn
    return terms, gradients


def hybrid_gradient_metrics(gradients, sediment, weight):
    """以相同沉积掩码计算 V2 原始梯度范数、比例和夹角（FP64 规约）。"""
    ws, l2 = (gradient[sediment].double() for gradient in gradients)
    a, b = float(ws.norm()), float(l2.norm())
    if not (math.isfinite(a) and math.isfinite(b)):
        raise FloatingPointError("Hybrid 沉积层物理梯度非有限")
    return dict(gradient_norm_ws=a, gradient_norm_l2=b,
                gradient_norm_ratio_ws_over_l2=a / b if b else None,
                weighted_gradient_ratio_l2_over_ws=weight * b / a if a else None,
                gradient_cosine=float(torch.dot(ws, l2) / (a * b)) if a and b else None)


def hybrid_multiplier(stage, step):
    """阶段内 1 到 N 步线性插值；单步阶段取首端乘子。"""
    calibration = stage.get("hybrid_calibration") or {}
    first, last = calibration.get("schedule", (1., 1.))
    return first + (last - first) * (step - 1) / max(1, stage["updates"] - 1)


def calibrate_hybrid(cfg, bundle, stage, vp, loss, obs, sediment, device, segments):
    terms, gradients = hybrid_physical_gradients(cfg, bundle, stage, vp, loss, obs, device, segments)
    stats = hybrid_gradient_metrics(gradients, sediment, 1.)
    ratio = stats["gradient_norm_ratio_ws_over_l2"]
    if not ratio:
        raise FloatingPointError("标定 lambda_0 需要两项非零的沉积层物理梯度")
    base = stage["hybrid_calibration"]["target_ratio"] * ratio
    if not math.isfinite(base) or base <= 0:
        raise FloatingPointError("标定的 lambda_0 须为有限正数")
    return base, terms, gradients


def backward_hybrid_start(prop, loss, stage, network, water_rows, base, terms, gradients):
    """用锁定权重合成物理梯度，经 Vp Jacobian 一次回传至当前参数网络。"""
    loss.hybrid_weight = base * hybrid_multiplier(stage, 1)
    for row in loss.components:
        row["total"] = row["j_ws"] + loss.hybrid_weight * row["j_l2"]
    prop.model.forward()
    prop.model.vp.backward(gradients[0] + loss.hybrid_weight * gradients[1])
    _apply_grid_gradient_smoothing(network, water_rows, stage.get("grad_sigma_zx"))
    value = terms[0] + loss.hybrid_weight * terms[1]
    if not math.isfinite(value):
        raise FloatingPointError("Hybrid 标定后的目标函数非有限")
    return value
