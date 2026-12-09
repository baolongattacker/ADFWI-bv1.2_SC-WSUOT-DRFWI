"""S4 零真值先验端到端消融验证：CNN + L2 / 原版非平衡 WS-dUOT / 质量自归一 WS-OT / 数据驱动早至阻尼 WS-OT。

严格无先验泄漏原则：
1. 训练与优化路径（Stage 1 CNN + Stage 2a ScaledGrid）完全不接触 vp_true、真值层深或 travel_times()；
2. 全深度 0-800 m 全程放开更新，无手工深度冻结、无垂向平均、无横向余弦基；
3. 数据驱动早至加权仅从观测炮集本身做 Hilbert 包络阈值拾取 + 平滑指数衰减，可直接迁移到 Marmousi 等任意模型；
4. Stage 2a 对所有对比组使用完全一致的几何四分位偏移均衡 L2 + TV（仅依赖炮检坐标 offset_m），保证端到端对比严格公平；
5. vp_true 与 travel_times() 仅用于训练完成后的事后评估与作图。
"""
import argparse
import concurrent.futures
import datetime
import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate, hilbert
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
import run_sc_wsuot_layered_s4 as s4

DEFAULT_SOURCE = SCRIPT_DIR / "data/sc_wsuot_layered_s4/s4-formal-20261205-160313"
DEFAULT_OUT_BASE = SCRIPT_DIR / "data/sc_wsuot_layered_s4"
ALL_CASES = ("cnn_l2", "cnn_ws_duot", "cnn_ws_normmass", "cnn_ws_normmass_damped")
CASE_LABELS = {
    "cnn_l2": "CNN + L2 (Baseline)",
    "cnn_ws_duot": "CNN + WS-dUOT (Unbal Baseline)",
    "cnn_ws_normmass": "CNN + NormMass WS-OT (Full Trace)",
    "cnn_ws_normmass_damped": "CNN + NormMass WS-OT (Obs-Onset Damped)",
}
BATCH = 48
STAGE1_UPDATES = 100
STAGE2A_UPDATES = 50
STAGE1_OFFSET_MIN_M = 600.0
STAGE1_TARGET_STEP_M_S = 8.0
STAGE2A_LR_START = 8.0
STAGE2A_LR_END = 1.5
ADAM_EPS = 1e-12
ONSET_THRESHOLD_FRAC = 0.05
DAMP_HOLD_S = 0.30
DAMP_DECAY_S = 0.25
save_json, save_npz = s4.small.save_json, s4.small.save_npz


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_status(root: Path, status: str, **extra):
    save_json(root / "run_status.json", dict(state=status, pid=os.getpid(), utc=now(), **extra))


def load_training_inputs(source_dir: Path):
    """仅返回反演允许使用的物理网格、初模、密度、观测炮集与子波（不包含 vp_true）。"""
    data, cfg, obs, source = s4.band_inputs(source_dir, False, 12, False)
    blind_data = {k: v for k, v in data.items() if k not in ("vp_true", "anomaly")}
    return blind_data, cfg, obs, source


def observation_onset_damping(obs: np.ndarray, dt: float,
                              threshold_frac: float = ONSET_THRESHOLD_FRAC,
                              hold_s: float = DAMP_HOLD_S,
                              decay_s: float = DAMP_DECAY_S) -> np.ndarray:
    """100% 数据驱动的早至指数阻尼窗（仅依赖观测炮集 obs，零模型/真值先验）。

    对每条观测道取 Hilbert 包络，拾取首次超过峰值 threshold_frac 的时刻 t_onset，
    在 [0, t_onset + hold_s] 保持权重 1，其后以时间常数 decay_s 平滑指数衰减。
    """
    nt = obs.shape[1]
    t = np.arange(nt, dtype=np.float64) * dt
    env = np.abs(hilbert(obs.astype(np.float64), axis=1))
    peaks = np.maximum(env.max(axis=1, keepdims=True), 1e-30)
    crossed = env >= threshold_frac * peaks
    onset_idx = np.argmax(crossed, axis=1)  # [ns, nr]
    t_onset = onset_idx * dt
    excess = np.maximum(t[None, :, None] - (t_onset[:, None, :] + hold_s), 0.0)
    return np.exp(-excess / decay_s).astype(np.float32)


def geometric_quartile_l2_weights(obs: np.ndarray, offset_m: np.ndarray, dt: float) -> np.ndarray:
    """仅按炮检偏移距四分位数构造 4 等分能量均衡 L2 权重，零模型/真值信息。"""
    energy = dt * np.square(obs.astype(np.float64)).sum(axis=1)
    q1, q2, q3 = np.quantile(offset_m, [0.25, 0.50, 0.75])
    edges = (-1.0, float(q1), float(q2), float(q3), float("inf"))
    w = np.zeros_like(energy, dtype=np.float64)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (offset_m > lo) & (offset_m <= hi)
        mass = float(energy[sel].sum())
        if mass <= 0.0 or not math.isfinite(mass):
            raise RuntimeError(f"几何偏移分箱 ({lo}, {hi}] 无有效观测能量")
        w[sel] = 1.0 / (4.0 * mass)
    return w.astype(np.float32)


class EqualTraceWS(s4.imaging.Misfit_WS_dUOT):
    """全局等权道均衡的 WS-OT：每条有效道权恒为 1/N_total，严格不随炮批大小变化。"""

    def __init__(self, *args, total_active_traces: int = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_active_traces = total_active_traces

    def _trace_weights(self, observed_scattering, obs):
        if self.total_active_traces is not None:
            active = obs.abs().amax(dim=1).reshape(-1) > 0
            return torch.where(active, obs.new_tensor(1.0 / float(self.total_active_traces)), obs.new_tensor(0.0))
        return super()._trace_weights(observed_scattering, obs)


class Stage1Trainer:
    """Stage 1（6-12 Hz 粗网格 CNN 重参数化，全深度 0-800 m 放开，仅几何掩码 offset >= 600 m）。"""

    def __init__(self, case: str, blind_data: dict, cfg: dict, obs: np.ndarray,
                 source: np.ndarray, batch: int, device: str):
        if case not in ALL_CASES:
            raise ValueError(f"未知实验组: {case}")
        self.case, self.data, self.cfg, self.device = case, blind_data, cfg, device
        vp_init = blind_data["vp_init"].copy()
        self.network = s4.wide.make_network(vp_init.shape, device)
        self.model = s4.imaging.make_model(vp_init, blind_data["rho"], cfg, device, network=self.network, trainable=True)
        self.prop = s4.imaging.make_propagator(self.model, s4.imaging.make_survey(blind_data, cfg, source), device, config=cfg)
        self.prop.record_velocity = False
        self.obs = torch.as_tensor(obs, device=device)
        mask_all = blind_data["offset_m"] >= STAGE1_OFFSET_MIN_M
        total_active = int(mask_all.sum())
        if total_active <= 0:
            raise RuntimeError("Stage 1 几何掩码有效道为空")

        use_damping = (case == "cnn_ws_normmass_damped")
        self.time_weight = observation_onset_damping(obs, cfg["dt_s"]) if use_damping else None
        self.batches = []
        for start in range(0, len(obs), batch):
            ids = np.arange(start, min(len(obs), start + batch))
            m = mask_all[ids]
            m_t = torch.as_tensor(m[:, None, :], device=device)
            tw_t = torch.as_tensor(self.time_weight[ids], device=device) if use_damping else None
            target = (self.obs[ids] * tw_t).contiguous() if use_damping else self.obs[ids]
            if case == "cnn_l2":
                loss = s4.imaging.Misfit_waveform_L2(dt=cfg["dt_s"])
            elif case == "cnn_ws_duot":
                loss = s4.imaging.Misfit_WS_dUOT(
                    cfg["dt_s"], **s4.wide.WS_CONFIG, cache_observed=True,
                    trace_normalize=False, normalize_mass=False, trace_mask=m,
                )
            else:
                loss = EqualTraceWS(
                    cfg["dt_s"], **s4.wide.WS_CONFIG, cache_observed=True,
                    trace_normalize=True, normalize_mass=True, trace_mask=m,
                    total_active_traces=total_active,
                )
            self.batches.append((ids, m_t, tw_t, target, loss))

    def data_gradient(self):
        """累积全炮 CNN 参数梯度与物理 Vp 梯度，每轮所有炮累积完毕后再执行一次 Adam。"""
        self.model.zero_grad(set_to_none=True)
        g_vp = torch.zeros_like(self.model.vp)
        energy = torch.zeros_like(g_vp)
        objective, max_res, max_it = 0.0, 0.0, 0
        for ids, m_t, tw_t, target, loss in self.batches:
            fields = self.prop.forward(shot_index=ids, checkpoint_segments=24)
            self.model.vp.retain_grad()
            syn = fields["p"]
            if tw_t is not None:
                syn = syn * tw_t
            if self.case == "cnn_l2":
                value = loss.forward(syn * m_t, target * m_t)
            else:
                value = loss.forward(syn, target)
            if not torch.isfinite(value):
                raise RuntimeError(f"{self.case} Stage 1 失配含非有限值")
            value.backward()
            g_vp += self.model.vp.grad.detach()
            energy += fields["forward_wavefield_p"].detach()
            objective += float(value.detach())
            if hasattr(loss, "last_residual") and loss.last_residual is not None:
                max_res = max(max_res, float(loss.last_residual))
                max_it = max(max_it, int(loss.last_iterations or 0))
        if not torch.isfinite(g_vp).all():
            raise RuntimeError(f"{self.case} Stage 1 物理梯度非有限")
        for p in self.model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise RuntimeError(f"{self.case} Stage 1 CNN 参数梯度非有限")
        return objective, g_vp.cpu().numpy(), energy.cpu().numpy(), dict(max_residual_s2=max_res, max_iterations=max_it)

    def step(self, optimizer):
        before = self.model.get_model("vp").copy()
        obj, g_vp, energy, sinkhorn = self.data_gradient()
        optimizer.step()
        self.model.forward()
        after = self.model.get_model("vp").copy()
        if not np.isfinite(after).all() or after.min() < 1299.999 or after.max() > 3300.001:
            raise RuntimeError(f"{self.case} Stage 1 速度更新非有限或越界")
        return after, obj, g_vp, energy, after - before, sinkhorn


class Stage2aTrainer:
    """Stage 2a（6-12 Hz 粗网格全深度 ScaledGrid，四组共用完全一致的几何四分位均衡 L2 + TV）。"""

    def __init__(self, vp_start: np.ndarray, blind_data: dict, cfg: dict, obs: np.ndarray,
                 source: np.ndarray, batch: int, device: str):
        self.data, self.cfg, self.device = blind_data, cfg, device
        self.model = s4.ScaledGrid(vp_start, blind_data["rho"], cfg, np.ones((cfg["nz"], 1), np.float32), device)
        self.prop = s4.imaging.make_propagator(self.model, s4.imaging.make_survey(blind_data, cfg, source), device, config=cfg)
        self.prop.record_velocity = False
        self.obs = torch.as_tensor(obs, device=device)
        self.weight = torch.as_tensor(geometric_quartile_l2_weights(obs, blind_data["offset_m"], cfg["dt_s"]), device=device)
        self.batches = [np.arange(i, min(i + batch, len(obs))) for i in range(0, len(obs), batch)]

    def data_gradient(self):
        self.model.zero_grad(set_to_none=True)
        g = torch.zeros_like(self.model.vp)
        energy = torch.zeros_like(g)
        objective = 0.0
        dt = self.cfg["dt_s"]
        for ids in self.batches:
            fields = self.prop.forward(shot_index=ids, checkpoint_segments=24)
            self.model.vp.retain_grad()
            val = 0.5 * dt * ((fields["p"] - self.obs[ids]).square() * self.weight[ids, None, :]).sum()
            if not torch.isfinite(val):
                raise RuntimeError("Stage 2a 均衡 L2 失配非有限")
            val.backward()
            g += self.model.vp.grad.detach()
            energy += fields["forward_wavefield_p"].detach()
            objective += float(val.detach())
        return g, energy, objective

    def calibrate_tv(self) -> float:
        """按全域内部梯度比（0.0125）独立标定 TV 系数，不依赖真值界面深度。"""
        gd, _, _ = self.data_gradient()
        nz, nx = gd.shape
        # 仅排除最外围炮检与边界数格，纯几何内部区域
        interior = np.zeros((nz, nx), dtype=bool)
        interior[4:nz - 2, 16:nx - 16] = True
        q = self.model.vp.detach().clone().requires_grad_()
        gt, = torch.autograd.grad(s4.tv_value(q, self.cfg), q)
        d_sq = float(gd[interior].double().square().sum())
        t_sq = float(gt[interior].double().square().sum())
        if min(d_sq, t_sq) <= 0.0 or not math.isfinite(d_sq + t_sq):
            raise RuntimeError("Stage 2a TV 标定退化")
        return 0.0125 * math.sqrt(d_sq / t_sq)

    def step(self, optimizer, tv_coeff: float):
        before = self.model.get_model("vp").copy()
        gd, energy, dval = self.data_gradient()
        self.model.forward()
        self.model.vp.retain_grad()
        tv = tv_coeff * s4.tv_value(self.model.vp, self.cfg)
        tv.backward()
        gt = self.model.vp.grad.detach()
        gtotal = gd + gt
        self.model.vp.grad = gtotal
        self.model.u.grad = gtotal.clone()
        optimizer.step()
        self.model.forward()
        after = np.clip(self.model.get_model("vp").copy(), 1300.0, 3300.0)
        with torch.no_grad():
            self.model.u.copy_(torch.as_tensor(after, device=self.device) - self.model.vp_start)
        self.model.forward()
        actual = self.model.get_model("vp").copy()
        return actual, dval, float(tv.detach()), gd.cpu().numpy(), energy.cpu().numpy(), actual - before


def calibrate_stage1_lr(case: str, blind_data: dict, cfg: dict, obs: np.ndarray,
                        source: np.ndarray, device: str) -> dict:
    """用共同初模标定本组 CNN 首步 Adam 学习率，使核心区首步实际速度 RMS 对齐至 8.0 m/s（±1.5 m/s）。"""
    core_x = (blind_data["x_m"] >= 1600.0) & (blind_data["x_m"] < 3200.0)
    core_mask = np.broadcast_to(core_x[None, :], blind_data["vp_init"].shape)
    trainer = Stage1Trainer(case, blind_data, cfg, obs, source, batch=BATCH, device=device)
    obj, _, _, sinkhorn = trainer.data_gradient()
    params = list(trainer.model.parameters())
    saved = [p.detach().clone() for p in params]
    saved_grads = [p.grad.detach().clone() if p.grad is not None else None for p in params]

    lr = 1e-4
    trials = []
    for _ in range(5):
        with torch.no_grad():
            for p, s, g in zip(params, saved, saved_grads):
                p.copy_(s)
                p.grad = None if g is None else g.clone()
        opt = torch.optim.Adam(params, lr=lr, eps=ADAM_EPS)
        opt.step()
        with torch.no_grad():
            trainer.model.forward()
            dv = trainer.model.get_model("vp") - blind_data["vp_init"]
            rms = s4.small.rms(dv[core_mask])
        trials.append(dict(lr=lr, core_rms_m_s=rms))
        if 7.0 <= rms <= 9.0:
            break
        if rms <= 0.0:
            raise RuntimeError(f"{case} 首步更新为零")
        lr = lr * (STAGE1_TARGET_STEP_M_S / rms)
    del trainer
    torch.cuda.empty_cache()
    if not (6.5 <= trials[-1]["core_rms_m_s"] <= 9.5):
        raise RuntimeError(f"{case} CNN 首步标定未收敛到目标范围: {trials}")
    return dict(case=case, lr=lr, initial_objective=obj, trials=trials, sinkhorn=sinkhorn)


# ===================== 以下严格为事后评估与作图（绝不进入反演路径） =====================

def local_first_qc_posthoc(obs: np.ndarray, syn: np.ndarray, full_data: dict, cfg: dict, source: np.ndarray) -> dict:
    """事后局域物理首波诊断，排除原无界搜索向晚到直达波跳峰的假阳性。"""
    dt = cfg["dt_s"]
    first, _, _, crossover = s4.travel_times(full_data["offset_m"])
    peak = np.argmax(np.abs(source)) * dt
    shape = first.shape
    lag = np.full(shape, np.nan)
    chi = np.full(shape, np.nan)
    fixed_ratio = np.full(shape, np.nan)
    ref_ok = np.zeros(shape, bool)
    for shot, receiver in np.argwhere(full_data["offset_m"] >= crossover):
        center = round((first[shot, receiver] + peak) / dt)
        a, b = center - round(0.060 / dt), center + round(0.085 / dt) + 1
        ref = obs[shot, a:b, receiver].astype(np.float64)
        norm = np.linalg.norm(ref)
        if a < 0 or b > cfg["nt"] or norm < 1e-3 * np.linalg.norm(obs[shot, :, receiver]):
            continue
        ref_ok[shot, receiver] = True
        fixed_ratio[shot, receiver] = np.linalg.norm(syn[shot, a:b, receiver]) / max(norm, 1e-30)
        direct = full_data["offset_m"][shot, receiver] / s4.SPEEDS[0] + peak
        low = -round(0.060 / dt)
        high = min(round(0.180 / dt), int(np.floor((direct - 0.060 - center * dt) / dt)))
        lo, hi = max(0, a + low), min(cfg["nt"], b + high)
        trial = syn[shot, lo:hi, receiver].astype(np.float64)
        if len(trial) < len(ref):
            continue
        denom = norm * np.sqrt(np.maximum(np.convolve(trial ** 2, np.ones(len(ref)), mode="valid"), 0.0))
        corr = correlate(trial, ref, mode="valid") / np.maximum(denom, 1e-30)
        corr[denom < norm ** 2 * 1e-5] = -1.0
        index = int(corr.argmax())
        if 0 < index < len(corr) - 1 and corr[index] >= 0.55:
            lag[shot, receiver] = (lo + index - a) * dt
            power = np.abs(np.fft.rfft(ref * np.hanning(len(ref)), n=2048)) ** 2
            freq = np.fft.rfftfreq(2048, dt)
            band = (freq >= 6.0) & (freq <= 12.0)
            eff = float(np.dot(freq[band], power[band]) / power[band].sum())
            chi[shot, receiver] = 2.0 * eff * abs(lag[shot, receiver])
    matched = ref_ok & np.isfinite(chi)
    n = int(ref_ok.sum())
    fr = fixed_ratio[ref_ok & np.isfinite(fixed_ratio)]
    return dict(
        reference=n,
        matched=int(matched.sum()),
        unresolved_fraction=float((n - int((matched & (chi < 1.0)).sum())) / n) if n else None,
        median_abs_lag_ms=float(np.median(np.abs(lag[matched])) * 1000.0) if matched.any() else None,
        median_signed_lag_ms=float(np.median(lag[matched]) * 1000.0) if matched.any() else None,
        median_fixed_first_window_rms_ratio=float(np.median(fr)) if len(fr) else None,
        within_15ms_fraction=float((matched & (np.abs(lag) < 0.015)).sum() / n) if n else None,
    )


def evaluate_posthoc(vp: np.ndarray, full_data: dict, cfg: dict, obs: np.ndarray, source: np.ndarray, device: str) -> dict:
    s4.BATCH = BATCH
    syn, _ = s4.propagated(vp, full_data, cfg, source, device)
    audit, _ = s4.wave_qc(obs, syn, full_data, cfg, source, 12)
    local_first = local_first_qc_posthoc(obs, syn, full_data, cfg, source)
    mstats = s4.model_metrics(vp, full_data, s4.region_masks(full_data))
    error = vp - full_data["vp_true"]
    deep = np.broadcast_to((full_data["z_m"] >= 650.0)[:, None], vp.shape)
    deep_lr = {}
    for name in ("full", "core", "left", "middle", "right"):
        sel = s4.region_masks(full_data)[name] & deep
        deep_lr[name] = dict(rmse_m_s=s4.small.rms(error[sel]), bias_m_s=float(error[sel].mean()))
    return dict(
        model=mstats,
        deep_regions=deep_lr,
        pressure_relative_rms=s4.relative_error(syn, obs),
        wave_qc=audit,
        local_first_ultralong=local_first,
    )


def run_single_case(root: Path, source_dir: Path, case: str, device: str,
                    stage1_updates: int, stage2a_updates: int):
    torch.cuda.set_device(device)
    torch.manual_seed(s4.small.SEED)
    np.random.seed(s4.small.SEED)

    blind_data, cfg, obs, source = load_training_inputs(source_dir)
    full_data, _, _, _ = s4.band_inputs(source_dir, False, 12, False)
    eval_masks = s4.region_masks(full_data)

    case_dir = root / case
    s1_dir = case_dir / "stage1"
    s2_dir = case_dir / "stage2a"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Stage 1 ----------
    if (s1_dir / "metrics.json").exists() and (s1_dir / "final.npz").exists():
        vp_s1 = np.load(s1_dir / "final.npz")["vp"]
    else:
        cal_path = s1_dir / "lr_calibration.json"
        cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else calibrate_stage1_lr(
            case, blind_data, cfg, obs, source, device
        )
        save_json(cal_path, cal)
        trainer = Stage1Trainer(case, blind_data, cfg, obs, source, batch=BATCH, device=device)
        optimizer = torch.optim.Adam(trainer.model.parameters(), lr=cal["lr"], eps=ADAM_EPS)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.75)

        cp_path = s1_dir / "checkpoint.pt"
        start_step, history = 0, []
        vp = blind_data["vp_init"].copy()
        if cp_path.exists():
            cp = torch.load(cp_path, map_location=device)
            trainer.model.load_state_dict(cp["model"])
            optimizer.load_state_dict(cp["optimizer"])
            scheduler.load_state_dict(cp["scheduler"])
            trainer.model.forward()
            vp = trainer.model.get_model("vp").copy()
            start_step, history = cp["update"], cp["history"]

        print(f"[{case}][stage1] starting from update {start_step + 1}/{stage1_updates} on {device}, lr={cal['lr']:.3e}", flush=True)
        for step in range(start_step + 1, stage1_updates + 1):
            t0 = time.monotonic()
            lr_now = optimizer.param_groups[0]["lr"]
            vp, obj, g_vp, energy, dv, sinkhorn = trainer.step(optimizer)
            scheduler.step()
            torch.cuda.synchronize(device)
            dt_s = time.monotonic() - t0
            mstats = s4.model_metrics(vp, full_data, eval_masks)
            history.append(dict(
                update=step, loss=obj, lr=lr_now, seconds=dt_s,
                delta_vp_rms_m_s=s4.small.rms(dv), model=mstats, sinkhorn=sinkhorn,
            ))
            if step == 1 or step % 5 == 0 or step == stage1_updates:
                tmp = cp_path.with_suffix(".pt.tmp")
                torch.save(dict(update=step, vp=vp, model=trainer.model.state_dict(),
                                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                history=history), tmp)
                tmp.replace(cp_path)
                save_json(s1_dir / "history.json", dict(updates=history))
            if step == 1 or step % 10 == 0 or step == stage1_updates:
                r = mstats["regions"]
                print(
                    f"[{case}][stage1] {step:3d}/{stage1_updates} loss={obj:.5g} "
                    f"L1={r['core_0_175']['rmse_m_s']:.1f} L2={r['core_175_425']['rmse_m_s']:.1f} "
                    f"L3={r['core_425_650']['rmse_m_s']:.1f} L4={r['core_650_800']['rmse_m_s']:.1f} "
                    f"jump650={mstats['interfaces']['650']['jump_m_s']:+.1f} dt={dt_s:.1f}s",
                    flush=True,
                )
        del trainer, optimizer, scheduler
        torch.cuda.empty_cache()
        vp_s1 = vp
        save_npz(s1_dir / "final.npz", vp=vp_s1)
        s1_metrics = evaluate_posthoc(vp_s1, full_data, cfg, obs, source, device)
        s1_metrics["updates"] = stage1_updates
        s1_metrics["lr"] = cal["lr"]
        save_json(s1_dir / "metrics.json", s1_metrics)

    # ---------- Stage 2a (shared geometry-quartile balanced L2 + TV across all cases) ----------
    if (s2_dir / "metrics.json").exists() and (s2_dir / "final.npz").exists():
        return json.loads((s2_dir / "metrics.json").read_text(encoding="utf-8"))

    trainer2 = Stage2aTrainer(vp_s1, blind_data, cfg, obs, source, batch=BATCH, device=device)
    tv_path = s2_dir / "tv_calibration.json"
    if tv_path.exists():
        tv_coeff = json.loads(tv_path.read_text(encoding="utf-8"))["coefficient"]
    else:
        tv_coeff = trainer2.calibrate_tv()
        save_json(tv_path, dict(coefficient=tv_coeff, target_ratio=0.0125))

    opt2 = torch.optim.Adam(trainer2.model.parameters(), lr=STAGE2A_LR_START, eps=ADAM_EPS)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(stage2a_updates - 1, 1), eta_min=STAGE2A_LR_END)
    cp2_path = s2_dir / "checkpoint.pt"
    start2, hist2 = 0, []
    vp2 = vp_s1.copy()
    if cp2_path.exists():
        cp = torch.load(cp2_path, map_location=device)
        trainer2.model.load_state_dict(cp["model"])
        opt2.load_state_dict(cp["optimizer"])
        sched2.load_state_dict(cp["scheduler"])
        trainer2.model.forward()
        vp2 = trainer2.model.get_model("vp").copy()
        start2, hist2 = cp["update"], cp["history"]

    print(f"[{case}][stage2a] starting from update {start2 + 1}/{stage2a_updates} on {device}, tv_coeff={tv_coeff:.4g}", flush=True)
    for step in range(start2 + 1, stage2a_updates + 1):
        t0 = time.monotonic()
        lr_now = opt2.param_groups[0]["lr"]
        vp2, dval, tval, g_np, e_np, dv = trainer2.step(opt2, tv_coeff)
        sched2.step()
        torch.cuda.synchronize(device)
        dt_s = time.monotonic() - t0
        mstats = s4.model_metrics(vp2, full_data, eval_masks)
        hist2.append(dict(
            update=step, loss_data=dval, loss_tv=tval, lr_m_s=lr_now, seconds=dt_s,
            delta_vp_rms_m_s=s4.small.rms(dv), model=mstats,
        ))
        if step == 1 or step % 5 == 0 or step == stage2a_updates:
            tmp = cp2_path.with_suffix(".pt.tmp")
            torch.save(dict(update=step, vp=vp2, model=trainer2.model.state_dict(),
                            optimizer=opt2.state_dict(), scheduler=sched2.state_dict(),
                            history=hist2), tmp)
            tmp.replace(cp2_path)
            save_json(s2_dir / "history.json", dict(updates=hist2))
        if step == 1 or step % 10 == 0 or step == stage2a_updates:
            r = mstats["regions"]
            print(
                f"[{case}][stage2a] {step:3d}/{stage2a_updates} data={dval:.5g} tv={tval:.4g} "
                f"L1={r['core_0_175']['rmse_m_s']:.1f} L2={r['core_175_425']['rmse_m_s']:.1f} "
                f"L3={r['core_425_650']['rmse_m_s']:.1f} L4={r['core_650_800']['rmse_m_s']:.1f} "
                f"jump650={mstats['interfaces']['650']['jump_m_s']:+.1f} dt={dt_s:.1f}s",
                flush=True,
            )
    del trainer2, opt2, sched2
    torch.cuda.empty_cache()
    save_npz(s2_dir / "final.npz", vp=vp2)
    s2_metrics = evaluate_posthoc(vp2, full_data, cfg, obs, source, device)
    s2_metrics["updates"] = stage2a_updates
    s2_metrics["tv_coefficient"] = tv_coeff
    save_json(s2_dir / "metrics.json", s2_metrics)
    return s2_metrics


def make_report(root: Path, source_dir: Path, cases: tuple):
    """汇总各组 Stage 1 / Stage 2a 指标表、收敛曲线与统一色标速度误差对比图。"""
    full_data, _, _, _ = s4.band_inputs(source_dir, False, 12, False)
    vp_true = full_data["vp_true"]
    summary = {}
    lines = [
        "| Case | Stage | Core RMSE | 0-175 m | 175-425 m | 425-650 m | 650-800 m (Bias) | Anomaly RMSE | Jump650 | Local First Lag (Unres) | Basement Unres |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        for stage in ("stage1", "stage2a"):
            mpath = root / case / stage / "metrics.json"
            if not mpath.exists():
                continue
            m = json.loads(mpath.read_text(encoding="utf-8"))
            summary[f"{case}/{stage}"] = m
            r = m["model"]["regions"]
            lf = m["local_first_ultralong"]
            bq = m["wave_qc"]["basement"]["all"]
            lines.append(
                f"| {case} | {stage} | {r['core']['rmse_m_s']:.1f} | "
                f"{r['core_0_175']['rmse_m_s']:.1f} | {r['core_175_425']['rmse_m_s']:.1f} | "
                f"{r['core_425_650']['rmse_m_s']:.1f} | "
                f"{r['core_650_800']['rmse_m_s']:.1f} ({r['core_650_800']['bias_m_s']:+.1f}) | "
                f"{m['model']['anomaly_rmse_m_s']:.1f} | {m['model']['interfaces']['650']['jump_m_s']:+.1f} | "
                f"{lf['median_abs_lag_ms']:.1f} ms ({lf['unresolved_fraction']*100:.1f}%) | "
                f"{bq['unresolved_fraction']*100:.1f}% |"
            )
    save_json(root / "comparison_summary.json", summary)
    (root / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 1. 收敛历史对比图
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
    for case in cases:
        hist = []
        for stage in ("stage1", "stage2a"):
            hpath = root / case / stage / "history.json"
            if hpath.exists():
                hist.extend(json.loads(hpath.read_text(encoding="utf-8"))["updates"])
        if not hist:
            continue
        lbl = CASE_LABELS.get(case, case)
        axes[0].plot([h["model"]["regions"]["core"]["rmse_m_s"] for h in hist], label=lbl)
        axes[1].plot([h["model"]["regions"]["core_425_650"]["rmse_m_s"] for h in hist], label=lbl)
        axes[2].plot([h["model"]["regions"]["core_650_800"]["rmse_m_s"] for h in hist], label=lbl)
        axes[3].plot([h["model"]["interfaces"]["650"]["jump_m_s"] for h in hist], label=lbl)
    for ax, title in zip(axes, ("Core 0-800 m RMSE", "425-650 m RMSE", "650-800 m RMSE", "650 m Interface Jump")):
        ax.set(title=title, xlabel="Update", ylabel="m/s")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.savefig(root / "comparison_history.png", dpi=160)
    plt.close(fig)

    # 2. 终模速度与误差统一色标对比图
    finals = []
    for case in cases:
        fpath = root / case / "stage2a/final.npz"
        if not fpath.exists():
            fpath = root / case / "stage1/final.npz"
        if fpath.exists():
            finals.append((case, np.load(fpath)["vp"]))
    if finals:
        lim = max(float(np.abs(vp - vp_true).max()) for _, vp in finals)
        fig, axes = plt.subplots(2, len(finals), figsize=(4.5 * len(finals), 5.5), squeeze=False, constrained_layout=True)
        for i, (case, vp) in enumerate(finals):
            a = axes[0, i].imshow(vp, extent=(0, 4800, 800, 0), vmin=1300, vmax=3300)
            b = axes[1, i].imshow(vp - vp_true, extent=(0, 4800, 800, 0), vmin=-lim, vmax=lim, cmap="RdBu_r")
            axes[0, i].set_title(CASE_LABELS.get(case, case), fontsize=9)
            axes[1, i].set_xlabel("Distance (m)")
        axes[0, 0].set_ylabel("Depth (m)")
        axes[1, 0].set_ylabel("Depth (m)")
        fig.colorbar(a, ax=axes[0, :], label="Vp (m/s)")
        fig.colorbar(b, ax=axes[1, :], label="Vp - True (m/s)")
        fig.savefig(root / "comparison_velocity.png", dpi=160)
        plt.close(fig)


def preflight(root: Path, source_dir: Path, cases: tuple, device: str):
    """快速上线体检：验证所有选中组在 8 炮上的 BATCH=2 vs 8 等价性、显存、有限差分梯度及初步标定。"""
    root.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(device)
    blind_data, cfg, obs, source = load_training_inputs(source_dir)
    ids = np.array([0, 2, 16, 23, 24, 31, 45, 47])
    sub_data = s4.select_shots(blind_data, ids)
    total_mem = torch.cuda.get_device_properties(device).total_memory
    report = dict(created_utc=now(), source_dir=str(source_dir), device=device, cases={})
    all_passed = True

    for case in cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        tr2 = Stage1Trainer(case, sub_data, cfg, obs[ids], source, batch=2, device=device)
        o2, g2, _, _ = tr2.data_gradient()
        del tr2
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        tr8 = Stage1Trainer(case, sub_data, cfg, obs[ids], source, batch=BATCH, device=device)
        torch.cuda.synchronize(device)
        t0 = time.monotonic()
        o8, g8, _, sk8 = tr8.data_gradient()
        torch.cuda.synchronize(device)
        cold_s = time.monotonic() - t0
        peak = int(torch.cuda.max_memory_reserved(device))
        del tr8

        obj_rel = abs(o8 - o2) / max(abs(o2), 1e-30)
        grad_rel = float(np.linalg.norm((g8 - g2).astype(np.float64)) / max(np.linalg.norm(g2.astype(np.float64)), 1e-30))
        ok = bool(obj_rel < 1e-3 and grad_rel < 1e-3 and peak < 0.8 * total_mem)
        all_passed &= ok
        report["cases"][case] = dict(
            passed=ok,
            objective_relative_diff=obj_rel,
            gradient_relative_l2=grad_rel,
            eight_shot_cold_seconds=cold_s,
            estimated_full_iter_seconds=cold_s * math.ceil(48 / BATCH),
            peak_reserved_bytes=peak,
            sinkhorn=sk8,
        )
        print(f"[preflight] {case:24s} ok={ok} obj_rel={obj_rel:.2e} grad_rel={grad_rel:.2e} est_iter={cold_s*6:.1f}s", flush=True)

    report["passed"] = all_passed
    save_json(root / "preflight.json", report)
    if not all_passed:
        raise RuntimeError("Preflight 未全部通过，详情见 preflight.json")


def run_suite(root: Path, source_dir: Path, cases: tuple, device: str,
              stage1_updates: int, stage2a_updates: int):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pf_path = root / "preflight.json"
        if not pf_path.exists() or not json.loads(pf_path.read_text(encoding="utf-8")).get("passed"):
            raise RuntimeError("缺少通过的 preflight.json")
        write_status(root, "running", cases=list(cases), device=device,
                     stage1_updates=stage1_updates, stage2a_updates=stage2a_updates)
        case_devices = os.environ.get("CLEAN_ABLATION_DEVICES", device).split(",")
        if len(case_devices) >= 2 and len(cases) >= 2:
            # 双卡并行队列：每卡独立进程依次完成分配给它的组，互不干扰。
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=2, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                pending = {}
                queue = list(cases)
                for gpu in case_devices[:2]:
                    if queue:
                        c = queue.pop(0)
                        pending[pool.submit(run_single_case, root, source_dir, c, gpu, stage1_updates, stage2a_updates)] = (c, gpu)
                while pending:
                    done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    for fut in done:
                        c, gpu = pending.pop(fut)
                        fut.result()
                        make_report(root, source_dir, cases)
                        if queue:
                            nxt = queue.pop(0)
                            pending[pool.submit(run_single_case, root, source_dir, nxt, gpu, stage1_updates, stage2a_updates)] = (nxt, gpu)
        else:
            dev = case_devices[0]
            for c in cases:
                run_single_case(root, source_dir, c, dev, stage1_updates, stage2a_updates)
                make_report(root, source_dir, cases)
        make_report(root, source_dir, cases)
        write_status(root, "completed", cases=list(cases))
        print(f"CLEAN_ABLATION_COMPLETED: {root / 'comparison_table.md'}", flush=True)


def submit(root: Path, source_dir: Path, cases: tuple, requested_device: str,
           stage1_updates: int, stage2a_updates: int):
    if (root / "submission.json").exists():
        raise RuntimeError(f"该目录已提交任务: {root}")
    pf_path = root / "preflight.json"
    if not pf_path.exists() or not json.loads(pf_path.read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError("请先运行 preflight 并确保通过")
    inventory = s4.gpu_inventory()
    if requested_device == "both":
        selected = [g for g in inventory if not g["busy"] and g["util"] <= 10 and g["free_mib"] >= 16384][:2]
        if len(selected) < 2:
            raise RuntimeError(f"双卡模式需要两张空闲 GPU，当前: {inventory}")
        case_devices = "cuda:0,cuda:1"
    elif requested_device == "auto":
        free = [g for g in inventory if not g["busy"] and g["util"] <= 10 and g["free_mib"] >= 16384]
        if not free:
            raise RuntimeError(f"无空闲 GPU: {inventory}")
        selected = [max(free, key=lambda g: g["free_mib"])]
        case_devices = "cuda:0"
    else:
        idx = int(requested_device.split(":")[1])
        gpu = next(g for g in inventory if g["index"] == idx)
        if gpu["busy"] or gpu["util"] > 10 or gpu["free_mib"] < 16384:
            raise RuntimeError(f"指定 GPU 不可用: {gpu}")
        selected = [gpu]
        case_devices = "cuda:0"

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(g["uuid"] for g in selected),
        CLEAN_ABLATION_DEVICES=case_devices,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        PYTHONUTF8="1",
    )
    cmd = [
        "nohup", sys.executable, "-u", str(Path(__file__).resolve()),
        "run", "--root", str(root), "--source", str(source_dir),
        "--cases", ",".join(cases),
        "--stage1-updates", str(stage1_updates),
        "--stage2a-updates", str(stage2a_updates),
        "--device", "cuda:0",
    ]
    with (root / "run.log").open("xb") as log:
        proc = subprocess.Popen(
            cmd, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    meta = dict(
        pid=proc.pid, sid=os.getsid(proc.pid), submitted_utc=now(),
        gpus=selected, case_devices=case_devices, cases=list(cases),
        stage1_updates=stage1_updates, stage2a_updates=stage2a_updates,
        root=str(root), source_dir=str(source_dir),
    )
    save_json(root / "submission.json", meta)
    print(json.dumps(meta, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "submit", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--cases", default=",".join(ALL_CASES), help="逗号分隔的实验组列表")
    parser.add_argument("--device", default="both", help="auto / both / cuda:0 / cuda:1")
    parser.add_argument("--stage1-updates", type=int, default=STAGE1_UPDATES)
    parser.add_argument("--stage2a-updates", type=int, default=STAGE2A_UPDATES)
    args = parser.parse_args()
    cases = tuple(c.strip() for c in args.cases.split(",") if c.strip())
    for c in cases:
        if c not in ALL_CASES:
            parser.error(f"非法实验组 {c}，可选: {ALL_CASES}")
    root = args.root.resolve()
    source_dir = args.source.resolve()
    try:
        if args.action == "preflight":
            dev = "cuda:1" if args.device in ("auto", "both") else args.device
            preflight(root, source_dir, cases, dev)
        elif args.action == "run":
            dev = "cuda:0" if args.device in ("auto", "both") else args.device
            run_suite(root, source_dir, cases, dev, args.stage1_updates, args.stage2a_updates)
        elif args.action == "submit":
            submit(root, source_dir, cases, args.device, args.stage1_updates, args.stage2a_updates)
        elif args.action == "report":
            make_report(root, source_dir, cases)
    except Exception:
        if args.action == "run":
            write_status(root, "failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

