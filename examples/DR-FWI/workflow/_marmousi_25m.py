"""25 m Marmousi-2 冻结工作流所需的数据读取、参数化、损失与留出评估辅助。

从历史实验脚本中迁入最小等价实现，避免 workflow/ 依赖外层旧脚本。
"""

import numpy as np
import torch
import torch.distributed as dist

from ADFWI.dip import DIP_AcousticFWI, DIP_AcousticModel
from ADFWI.dip.model.CNN import CNN
from ADFWI.fwi import AcousticFWI
from ADFWI.fwi.misfit.base import Misfit
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator, GradProcessor
from ADFWI.propagator.gradient_process import smooth2d
from ADFWI.survey import Receiver, SeismicData, Source, Survey
from marmousi_working_window_common import (
    align_time_support,
    build_stage_window,
    make_taper_10s,
    make_ws_duot,
    rms_fp64,
)

from .data_io import save_json, save_npz, sha256


CELLS = {3: 96, 5: 112, 8: 64, 11: 64}
HOLDOUT_25M = (8, 19, 32, 44, 57, 71, 80)
LOW_BAND = 3
DEFAULT_VP_BOUND = (1300.0, 3300.0)
ACQUISITION_Z = 2
TV_DELTA_M_S = 15.0
TV_WEIGHT = 0.01


def validate_depth_taper(depth_taper):
    """校验深度增量衰减配置，返回标准化字典；None 表示不启用衰减。"""
    if depth_taper is None:
        return None
    if not isinstance(depth_taper, dict) or set(depth_taper) != {"start_m", "end_m", "minimum_multiplier"}:
        raise ValueError(f"深度衰减配置键无效：{depth_taper}")
    start_m = float(depth_taper["start_m"])
    end_m = float(depth_taper["end_m"])
    minimum = float(depth_taper["minimum_multiplier"])
    if not (np.isfinite(start_m) and np.isfinite(end_m) and np.isfinite(minimum)):
        raise ValueError("深度衰减参数必须为有限实数")
    if not (start_m < end_m and 0.0 < minimum <= 1.0):
        raise ValueError(f"深度衰减参数越界：start_m={start_m}, end_m={end_m}, minimum_multiplier={minimum}")
    return dict(start_m=start_m, end_m=end_m, minimum_multiplier=minimum)


class DepthTaperedCNN(torch.nn.Module):
    """将同一 [z,x] CNN 输出增量（m/s）按物理深度平滑衰减。"""

    def __init__(self, network, depth_m, device, *, start_m=2000.0, end_m=3000.0, minimum_multiplier=0.10):
        super().__init__()
        cfg = validate_depth_taper(dict(start_m=start_m, end_m=end_m, minimum_multiplier=minimum_multiplier))
        self.network = network
        fraction = np.clip((depth_m - cfg["start_m"]) / (cfg["end_m"] - cfg["start_m"]), 0.0, 1.0)
        floor = cfg["minimum_multiplier"]
        taper = floor + 0.5 * (1.0 - floor) * (1.0 + np.cos(np.pi * fraction))
        self.register_buffer("weight", torch.as_tensor(taper[:, None], dtype=torch.float32, device=device))

    def forward(self):
        return self.weight * self.network()


class ScaledGrid(AcousticModel):
    """逐格优化 u，按给定深度尺度映射到物理速度 vp（m/s）。"""

    def __init__(self, vp, rho, cfg, scale, device):
        nz, nx = vp.shape
        vp_bound = cfg.get("vp_bound_m_s", DEFAULT_VP_BOUND)
        super().__init__(
            0, 0, nx, nz, cfg["dx_m"], cfg["dz_m"], vp, rho,
            vp_bound=vp_bound, vp_grad=True, auto_update_vp=False, auto_update_rho=False,
            free_surface=False, abc_type=cfg.get("abc_type", "PML"), nabc=cfg["nabc"], device=device,
        )
        self.register_buffer("vp_start", self.vp.detach().clone())
        self.register_buffer("scale", torch.as_tensor(scale, device=device))
        del self.vp
        self.u = torch.nn.Parameter(torch.zeros_like(self.vp_start))
        self.pending_grad = None
        self.forward()

    def forward(self):
        self.vp = self.vp_start + self.scale * self.u
        if self.vp.requires_grad:
            self.vp.retain_grad()
        if self.pending_grad is not None:
            self.vp.grad = self.pending_grad
            self.pending_grad = None

    def after_update(self, optimizer, args, kwargs):
        """投影物理速度范围，再把最后一次反传的物理梯度交给原有快照。"""
        with torch.no_grad():
            lo, hi = self.lower_bound["vp"], self.upper_bound["vp"]
            denom = torch.where(self.scale > 0, self.scale, 1.0)
            self.u.clamp_((lo - self.vp_start) / denom, (hi - self.vp_start) / denom)
            self.pending_grad = self.vp.grad.detach()


class DistributedScaledFWI(AcousticFWI):
    """多卡按炮拆分时，先对物理 Vp 梯度和前向照明求和，再执行预条件与参数链式法则。"""

    def process_gradient(self, parameter, forw, idx=None):
        if dist.is_initialized() and idx == 0:
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            if forw is not None:
                forw_t = torch.as_tensor(forw, device=self.device, dtype=torch.float32)
                dist.all_reduce(forw_t, op=dist.ReduceOp.SUM)
                forw = forw_t.cpu().numpy()
        super().process_gradient(parameter, forw, idx)
        if idx == 0:
            self.model.u.grad = self.model.scale * parameter.grad


class DepthTaperTV(torch.nn.Module):
    """输入物理 Vp（m/s）；返回原生光滑 TV 标量，2800–3500 m 惩罚权重平滑降至 1/4。"""

    def __init__(self, config, coefficient, spatial_weights=None):
        super().__init__()
        self.coefficient = coefficient
        self.spatial_weights = spatial_weights
        cell_depth = config["z_start_m"] + (np.arange(config["nz"] - 1) + 0.5) * config["dz_m"]
        fraction = np.clip((cell_depth - 2800.0) / 700.0, 0.0, 1.0)
        self.depth_weight = 1.0 - 0.75 * fraction ** 2 * (3.0 - 2.0 * fraction)
        self.alphax, self.alphaz = 0.25, 0.25

    def forward(self, vp):
        delta_x = vp[:-1, 1:] - vp[:-1, :-1]
        delta_z = vp[1:, :-1] - vp[:-1, :-1]
        penalty = torch.sqrt(self.alphax * delta_x ** 2 + self.alphaz * delta_z ** 2 + TV_DELTA_M_S ** 2) - TV_DELTA_M_S
        weight = torch.as_tensor(self.depth_weight[:, None], dtype=vp.dtype, device=vp.device)
        if self.spatial_weights is not None:
            local_weight = torch.as_tensor(self.spatial_weights, dtype=vp.dtype, device=vp.device)
            if local_weight.shape != penalty.shape:
                raise ValueError("TV spatial weights must have shape [nz-1, nx-1]")
            if not torch.isfinite(local_weight).all() or torch.any(local_weight < 0):
                raise ValueError("TV spatial weights must be finite and nonnegative")
            weight = weight * local_weight
        return self.coefficient * TV_WEIGHT * torch.sum(weight * penalty) / 1000.0


class PhysicalIllumination(GradProcessor):
    """输入物理 Vp 梯度和照明；输出照明预条件梯度，平滑支持半径 1600 m。"""

    def __init__(self, config):
        super().__init__(grad_smooth=0, norm_grad=False, forw_illumination=True)
        self.span = round(1600.0 / config["dx_m"])

    def forward(self, nx, nz, vmax, grad, forw=None):
        if forw is not None:
            illumination = smooth2d(forw, self.span)
            preconditioner = illumination / np.max(illumination + 1.0e-5)
            preconditioner[preconditioner < 1.0e-4] = 1.0e-4
            grad = grad / preconditioner ** 2
        return super().forward(nx, nz, vmax, grad, forw=None)


class WindowedMisfit(Misfit):
    """对 [炮,时间,道] 压力施加冻结振幅窗、逐道目标和后置边炮权重。"""

    _supports_shot_index = True

    def __init__(self, case, band, kind, device):
        self.dt = case["config"]["dt_s"]
        self.taper = torch.as_tensor(case["taper"], device=device)
        self.mask = torch.as_tensor(case["mask"], device=device)
        self.weight = torch.as_tensor(case["weight"], device=device)
        self.support_nt = case["support_nt"]
        self.ws = None
        if kind == "ws_duot":
            self.ws, _ = make_ws_duot(
                self.dt, self.support_nt, band, trace_mask=self.mask,
                amplitude_floor=1.0e-3, mass_floor=1.0e-6,
            )
        self.residuals = []

    def forward(self, syn, obs, shot_index):
        """返回微批逐道目标加权和。L2 道内积分使用 dt（s）。"""
        syn, obs = syn * self.taper, obs * self.taper
        if self.ws is None:
            energy = (syn - obs).square().sum(dim=1) * self.dt
            active = self.mask[shot_index] & (energy > 0.0)
            values = torch.where(active, torch.where(active, energy, 1.0).sqrt(), 0.0)
        else:
            values = self.ws.trace_losses(
                align_time_support(syn, self.support_nt),
                align_time_support(obs, self.support_nt),
                shot_index=shot_index,
            )
            self.residuals.append(float(self.ws.last_residual))
        objective = (values * self.weight[shot_index]).sum()
        if not torch.isfinite(objective):
            raise RuntimeError("窗内数据目标含非有限值")
        return objective


def depth_scale(config):
    """输入网格配置；输出 [nz,1] 无量纲速度参数倍率，2600 m 以下连续达到 3.5。"""
    normalized_depth = np.linspace(0.0, 1.0, config["nz"])
    scale = np.interp(normalized_depth, [0.0, 0.05, 0.25, 0.60, 0.70, 1.0], [0.5, 0.5, 1.0, 2.0, 3.5, 3.5])
    return scale[:, None].astype(np.float32)


def make_survey(data, config, wavelet):
    """用炮检网格索引及等间隔时间采样建立压力记录观测系统。"""
    source = Source(config["nt"], config["dt_s"], config["source_f0_hz"])
    acquisition_z = config.get("acquisition_z", ACQUISITION_Z)
    for ix in data["source_x"]:
        source.add_source(int(ix), acquisition_z, wavelet, "mt", np.eye(3))
    receiver = Receiver(config["nt"], config["dt_s"])
    receiver.add_receivers(data["receiver_x"], np.full(len(data["receiver_x"]), acquisition_z), "pr")
    return Survey(source, receiver)


def make_model(vp, rho, config, device, *, network=None, trainable=False):
    """输入 [深度, 距离] 的 Vp（m/s）与密度（kg/m³），构造声学正演网格。"""
    nz, nx = vp.shape
    geometry = (0, 0, nx, nz, config["dx_m"], config["dz_m"])
    bounds = dict(
        vp_bound=config.get("vp_bound_m_s", DEFAULT_VP_BOUND),
        auto_update_rho=False,
        auto_update_vp=False,
        free_surface=False,
        abc_type=config.get("abc_type", "PML"),
        nabc=config["nabc"],
        device=device,
    )
    if network is None:
        return AcousticModel(*geometry, vp, rho, vp_grad=trainable, **bounds)
    return DIP_AcousticModel(
        *geometry,
        DIP_model_vp=network,
        reparameterization_strategy="vel_diff",
        reparameterization_inputs="random",
        vp_init=vp,
        rho_init=rho,
        **bounds,
    )


def make_fast_propagator(model, survey, device, cfg):
    """仅记录压力分量以减少每时间步对未用速度分量的冗余显存读写。"""
    propagator = AcousticPropagator(model, survey, device=device)
    vp_bound = DEFAULT_VP_BOUND if cfg is None else cfg.get("vp_bound_m_s", DEFAULT_VP_BOUND)
    propagator.boundary_condition(vmax=vp_bound[1])
    propagator.record_velocity = False
    return propagator


def _broadcast_model_state(model):
    if not dist.is_initialized():
        return
    with torch.no_grad():
        for tensor in model.parameters():
            dist.broadcast(tensor.data, src=0)
        for tensor in model.buffers():
            dist.broadcast(tensor.data, src=0)


def _register_grad_allreduce_hook(optimizer):
    if not dist.is_initialized():
        return

    def _sync(opt, args, kwargs):
        for group in opt.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)

    optimizer.register_step_pre_hook(_sync)


def select_shots(manifest, count):
    """在固定训练炮内取等索引间距子集，留出炮始终独立。"""
    train = np.asarray(manifest["train_shot_indices"])
    if count > len(train):
        raise ValueError("请求的训练炮数超过 78")
    return train[np.linspace(0, len(train) - 1, count).round().astype(int)]


def load_band(root, manifest, band, indices, *, benchmark=False):
    """读取指定炮的窗口和压力 [炮,时间,道]，材料使用 SI 单位。"""
    label = "coarse" if band <= 5 else "fine"
    paths = [root / f"{label}.npz", root / f"{label}_{band}hz.npy"]
    for path in paths[:1] if benchmark else paths:
        if sha256(path) != manifest["files"][path.name]:
            raise RuntimeError(f"炮集或模型指纹不符：{path}")
    with np.load(paths[0]) as archive:
        case = {name: archive[name] for name in ("vp", "rho", "start", "x", "z", "t", "receiver_x")}
        case.update({name: archive[name][indices] for name in ("shot_m", "source_x", "offset")})
        dx = manifest["profiles"][label]["dx_m"]
        dt = manifest["profiles"][label]["dt_s"]
        support = len(case["t"])
        nt = int(np.searchsorted(case["t"], 10.0, side="right"))
        case["pulse"] = archive[f"pulse_{band}"][:nt]
    case.update(
        t=case["t"][:nt],
        support_nt=support,
        shot_indices=indices,
        peak_hz=manifest["profiles"][label]["profiles"][str(band)]["peak_hz"],
    )
    upper = 12000.0 if band <= 5 else 10000.0
    if benchmark:
        obs = np.zeros((len(indices), nt, len(case["receiver_x"])), dtype=np.float32)
        taper = make_taper_10s(case["t"], case["offset"][:1, :1])
        mask = case["offset"] < upper
        weight = np.broadcast_to(
            np.where((case["shot_m"] < 400.0) | (case["shot_m"] > 16600.0), 0.5, 1.0).astype(np.float32)[:, None],
            mask.shape,
        ).copy()
    else:
        archive = np.load(paths[1], mmap_mode="r")
        obs = np.ascontiguousarray(archive[indices, :nt])
        masks, weights = [], []
        for i in range(len(indices)):
            taper, active, weight = build_stage_window(
                case["t"], case["offset"][i:i + 1], case["shot_m"][i:i + 1],
                obs[i:i + 1], max_offset_m=upper,
            )
            masks.append(active)
            weights.append(weight)
        mask, weight = np.concatenate(masks), np.concatenate(weights)
    if band <= 5:
        mask &= case["offset"] >= 500.0
    if not mask.any(axis=1).all() or not np.isfinite(obs).all():
        raise ValueError(f"{band} Hz 存在无有效道炮或非有限观测")
    case.update(
        obs=obs,
        taper=taper[:1, :, :1].copy(),
        mask=mask,
        weight=weight,
        config=dict(
            nx=len(case["x"]),
            nz=len(case["z"]),
            dx_m=dx,
            dz_m=dx,
            dt_s=dt,
            nt=nt,
            acquisition_z=round(75.0 / dx),
            x_start_m=float(case["x"][0]),
            z_start_m=float(case["z"][0]),
            source_f0_hz=6.0,
            free_surface=False,
            abc_type="split_pml",
            nabc=CELLS[band],
            vp_bound_m_s=[1000.0, 4800.0],
        ),
    )
    return case


def make_fwi(case, band, kind, velocity, recipe, world, device):
    """构造现有 CNN 或 ScaledGrid 入口，按炮累加全局目标并更新物理速度。"""
    from .model_loss import SEED, ZeroInitDeltaNet

    cfg = case["config"]
    if band <= 5:
        torch.manual_seed(SEED)
        backbone = CNN(velocity.shape, in_channels=[64, 64, 32], unit=1000, device=device).to(device)
        network = ZeroInitDeltaNet(backbone)
        latent = network.backbone.random_latent_vector
        del network.backbone.random_latent_vector
        network.backbone.register_buffer("random_latent_vector", latent)
        taper = validate_depth_taper(recipe.get("depth_taper"))
        if taper is not None:
            network = DepthTaperedCNN(network, case["z"], device, **taper)
        model = make_model(velocity, case["rho"], cfg, device, network=network)
        processor, regularizer = None, None
        fwi_type = DIP_AcousticFWI
    else:
        model = ScaledGrid(velocity, case["rho"], cfg, depth_scale(cfg), device)
        processor = PhysicalIllumination(cfg)
        processor.span = round(recipe["illumination_smoothing_m"] / cfg["dx_m"])
        regularizer = DepthTaperTV(cfg, recipe["tv_coefficient"] / world)
        fwi_type = DistributedScaledFWI
    _broadcast_model_state(model)
    model.forward()
    np.testing.assert_array_equal(model.get_model("vp"), velocity)
    survey = make_survey(case, cfg, case["pulse"])
    observation = SeismicData(survey)
    observation.data = {"p": case["obs"]}
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe["lr"])
    if band <= 5:
        _register_grad_allreduce_hook(optimizer)
    else:
        optimizer.register_step_post_hook(model.after_update)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=recipe["decay_every"], gamma=recipe["decay"])
    loss = WindowedMisfit(case, band, kind, device)
    fwi = fwi_type(
        propagator=make_fast_propagator(model, survey, device, cfg),
        model=model,
        loss_fn=loss,
        obs_data=observation,
        optimizer=optimizer,
        scheduler=scheduler,
        gradient_processor=processor,
        regularization_fn=regularizer,
        regularization_weights_x=[0.25, 0.0],
        regularization_weights_z=[0.25, 0.0],
        waveform_normalize=False,
        cache_result=True,
        cache_result_epoch=1,
    )
    return fwi, optimizer, scheduler


def regional_errors(vp, case):
    """在统一物理域输出 Vp RMSE 与有符号偏差，单位 m/s。"""
    err = vp - case["vp"]
    left, right = case["x"] < 5000.0, case["x"] >= 12000.0
    deep = case["z"] >= 3000.0
    regions = dict(
        full=err,
        bottom500=err[deep],
        left=err[:, left],
        right=err[:, right],
        bottom500_left=err[np.ix_(deep, left)],
        bottom500_right=err[np.ix_(deep, right)],
    )
    return {
        name: dict(rmse_m_s=rms_fp64(values), bias_m_s=float(values.mean(dtype=np.float64)))
        for name, values in regions.items()
    }


def arrival_qc(p_obs, p_syn, data, cfg):
    """从归一化压力拾取长偏移首波代理，返回匹配时移（ms）与相关系数。"""
    from scipy.signal import correlate

    dt = cfg["dt_s"]
    half_cycle = 0.5 / cfg["bands"][str(LOW_BAND)]["source_peak_hz"]
    half_samples = round(half_cycle / dt)
    mask = data["stage1_mask"]
    lags = np.full(mask.shape, np.nan)
    scores = np.full(mask.shape, np.nan)
    for shot, receiver in np.argwhere(mask):
        obs = p_obs[shot, :, receiver].astype(np.float64)
        syn = p_syn[shot, :, receiver].astype(np.float64)
        obs_peak, syn_peak = np.max(np.abs(obs)), np.max(np.abs(syn))
        if min(obs_peak, syn_peak) <= 0.0:
            continue
        obs_onset = int(np.argmax(np.abs(obs) >= 0.05 * obs_peak))
        syn_onset = int(np.argmax(np.abs(syn) >= 0.05 * syn_peak))
        before = half_samples // 2
        width = before + 2 * half_samples
        start = obs_onset - before
        search_start = max(0, syn_onset - 2 * before)
        search_stop = min(len(syn), syn_onset + width)
        if start < 0 or start + width > len(obs) or search_stop - search_start < width:
            continue
        ref = obs[start:start + width]
        window = syn[search_start:search_stop]
        norm = np.linalg.norm(ref) * np.sqrt(np.convolve(window ** 2, np.ones(width), mode="valid"))
        corr = correlate(window, ref, mode="valid") / np.maximum(norm, 1.0e-30)
        best = int(corr.argmax())
        scores[shot, receiver] = corr[best]
        if corr[best] >= 0.55:
            lags[shot, receiver] = (search_start + best - start) * dt * 1000.0
    valid = lags[mask & np.isfinite(lags)]
    count = int(mask.sum())
    beyond = int((np.abs(valid) >= half_cycle * 1000.0).sum())
    summary = dict(
        half_cycle_ms=half_cycle * 1000.0,
        traces=count,
        matched_traces=len(valid),
        beyond_half_cycle_traces=beyond,
        beyond_half_cycle_fraction_matched=beyond / len(valid) if len(valid) else None,
        unresolved_fraction=(count - len(valid) + beyond) / count,
        median_lag_ms=float(np.median(valid)) if len(valid) else None,
        median_abs_lag_ms=float(np.median(np.abs(valid))) if len(valid) else None,
    )
    return summary, lags, scores


def evaluate_holdout(case, velocity, output, device):
    """在下一频带对独立 7 炮估计初至时移，弱道和未匹配道计入未达标。"""
    cfg = case["config"]
    survey = make_survey(case, cfg, case["pulse"])
    model = make_model(velocity, case["rho"], cfg, device)
    prop = make_fast_propagator(model, survey, device, cfg)
    pred = np.empty_like(case["obs"])
    with torch.no_grad():
        for i in range(0, len(pred), 2):
            ids = np.arange(i, min(i + 2, len(pred)))
            pred[ids] = prop.forward(shot_index=ids, checkpoint_segments=0)["p"].cpu().numpy()
    if not np.isfinite(pred).all():
        raise RuntimeError("留出炮压力含非有限值")
    obs, syn = case["obs"] * case["taper"], pred * case["taper"]
    report, lag, corr = arrival_qc(
        obs, syn, dict(stage1_mask=case["mask"]),
        dict(dt_s=cfg["dt_s"], bands={str(LOW_BAND): {"source_peak_hz": case["peak_hz"]}}),
    )
    offset = case["offset"]
    passed = np.isfinite(lag) & (np.abs(lag) < report["half_cycle_ms"])
    eligible = offset < (12000.0 if cfg["dx_m"] == 25.0 else 10000.0)
    if cfg["dx_m"] == 25.0:
        eligible &= offset >= 500.0
    bins = {}
    for lo, hi in ((0, 5), (5, 8), (8, 10), (10, 12)):
        selected = eligible & (offset >= lo * 1000.0) & (offset < hi * 1000.0)
        if selected.any():
            bins[f"{lo}_{hi}km"] = dict(
                eligible=int(selected.sum()),
                weak=int((selected & ~case["mask"]).sum()),
                matched=int((selected & np.isfinite(lag)).sum()),
                pass_fraction=float(passed[selected].mean()),
            )
    summary = dict(
        half_period_ms=report["half_cycle_ms"],
        spectrum_peak_hz=case["peak_hz"],
        counts_and_lags_active=report,
        pass_fraction=float(passed[eligible].mean()),
        bins=bins,
        pressure_relative_rms=rms_fp64((syn - obs).transpose(0, 2, 1)[case["mask"]]) /
        rms_fp64(obs.transpose(0, 2, 1)[case["mask"]]),
        model_error=regional_errors(velocity, case),
    )
    save_npz(
        output / "holdout.npz",
        vp=velocity,
        x=case["x"],
        z=case["z"],
        time_s=case["t"],
        shot_indices=case["shot_indices"],
        shot_m=case["shot_m"],
        offset_m=offset,
        active=case["mask"],
        observed=case["obs"],
        synthetic=pred,
        taper=case["taper"],
        lag_ms=lag,
        xcorr=corr,
    )
    save_json(output / "holdout.json", summary)
    return summary
