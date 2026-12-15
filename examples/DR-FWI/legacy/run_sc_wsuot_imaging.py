"""独立的 SC-WSUOT 成像对照。冻结的 8 Hz 硬基准只作为近偏移补回试验的输入。"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfilt

import run_sc_wsuot_small as small
from ADFWI.dip import DIP_AcousticFWI, DIP_AcousticModel
from ADFWI.dip.model.CNN import CNN
from ADFWI.fwi import AcousticFWI
from ADFWI.fwi.misfit.L2 import Misfit_waveform_L2
from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator, GradProcessor
from ADFWI.survey import Receiver, SeismicData, Source, Survey

DATA_ROOT = Path(__file__).resolve().parent / "data"
QUICK_CASES = ("far_tv", "full_tv")
HD_CASES = ("grid_l2", "dip_l2", "grid_ws_duot", "dip_ws_duot", "grid_full_tv")
HD_LABELS = ("Grid + L2", "CNN + L2", "Grid + WS-dUOT", "CNN + WS-dUOT", "Stage 2 all offsets + TV")
HD_INTERVALS = (14, 34, 52)
HD_WS = dict(small.WS_CONFIG, time_bin=13)
TV_DELTA_M_S = 15.
TV_WEIGHT = 0.01


class SmoothTV(torch.nn.Module):
    """以 m/s 速度网格评估各向同性光滑 TV，返回可反传的标量。"""

    def __init__(self):
        super().__init__()
        self.alphax = self.alphaz = 1.

    def forward(self, vp):
        # 相邻网格速度差保留阶跃几何，delta 稳定零梯度点。除以 1000 m/s 得到无量纲惩罚。
        delta_z = vp[1:, :-1] - vp[:-1, :-1]
        delta_x = vp[:-1, 1:] - vp[:-1, :-1]
        magnitude = (self.alphax * delta_x.square() + self.alphaz * delta_z.square() + TV_DELTA_M_S ** 2).sqrt()
        return TV_WEIGHT * (magnitude - TV_DELTA_M_S).sum() / 1000.


def make_survey(data, config, wavelet):
    """用炮检网格索引及等间隔时间采样建立压力记录观测系统。"""
    source = Source(config["nt"], config["dt_s"], config["source_f0_hz"])
    acquisition_z = config.get("acquisition_z", small.ACQUISITION_Z)
    for ix in data["source_x"]:
        source.add_source(int(ix), acquisition_z, wavelet, "mt", np.eye(3))
    receiver = Receiver(config["nt"], config["dt_s"])
    receiver.add_receivers(data["receiver_x"], np.full(len(data["receiver_x"]), acquisition_z), "pr")
    return Survey(source, receiver)


def make_model(vp, rho, config, device, *, network=None, trainable=False):
    """输入 [深度, 距离] 的 Vp（m/s）与密度（kg/m³），构造声学正演网格。"""
    nz, nx = vp.shape
    geometry = (0, 0, nx, nz, config["dx_m"], config["dz_m"])
    bounds = dict(vp_bound=config.get("vp_bound_m_s", small.VP_BOUND), auto_update_rho=False, auto_update_vp=False,
                  free_surface=False, abc_type=config.get("abc_type", "PML"), nabc=config["nabc"], device=device)
    if network is None:
        return AcousticModel(*geometry, vp, rho, vp_grad=trainable, **bounds)
    return DIP_AcousticModel(*geometry, DIP_model_vp=network, reparameterization_strategy="vel_diff",
                             reparameterization_inputs="random", vp_init=vp, rho_init=rho, **bounds)


def make_propagator(model, survey, device, *, config=None):
    """全流程共用固定的 PML 参考速度，单位 m/s。"""
    propagator = AcousticPropagator(model, survey, device=device)
    vp_bound = small.VP_BOUND if config is None else config.get("vp_bound_m_s", small.VP_BOUND)
    propagator.boundary_condition(vmax=vp_bound[1])
    return propagator


def forward_pressure(vp, rho, survey, config, device):
    """返回 [炮, 时间, 道] 压力记录，供观察数据及终模独立评估。"""
    model = make_model(vp, rho, config, device)
    propagator = make_propagator(model, survey, device, config=config)
    with torch.no_grad():
        pressure = propagator.forward(checkpoint_segments=small.CHECKPOINT_SEGMENTS)["p"].cpu().numpy()
    if not np.isfinite(pressure).all():
        raise RuntimeError("正演压力包含非有限值")
    return pressure


def imaging_metrics(vp, vp_true, interface_rows):
    """补充按真实界面取样的速度跳变，并沿用既有 50–425 m 背景指标。"""
    metrics = small.model_metrics(vp, vp_true)
    jumps = {}
    for row in interface_rows:
        depth_m = str(int(row * small.DZ))
        jumps[depth_m] = float(np.median(vp[row, 8:-8] - vp[row - 1, 8:-8]))
    metrics["interface_jump_m_s"] = jumps
    return metrics


def run_case(output, data, config, device, vp_start, wavelet, p_obs, mask, *, iterations,
             rate, network=None, ws_config=None, refine=False, interface_rows=(14, 34)):
    """在相同全炮批次优化并保存各轮 Vp（m/s）、损失和未静音的终态压力。"""
    output.mkdir(parents=True, exist_ok=True)
    recipe = dict(iterations=iterations, rate=rate, source_count=len(data["source_x"]), active_traces=int(mask.sum()),
                  start_vp_sha256=hashlib.sha256(vp_start.tobytes()).hexdigest(), ws_duot=ws_config,
                  tv_weight=TV_WEIGHT if refine else 0., tv_delta_m_s=TV_DELTA_M_S if refine else None,
                  scheduler="cosine to 1.5" if refine else "StepLR(50, 0.75)", forw_illumination=refine,
                  pressure_sha256=hashlib.sha256(p_obs.tobytes()).hexdigest(),
                  wavelet_sha256=hashlib.sha256(wavelet.tobytes()).hexdigest(),
                  mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest())
    recipe = json.loads(json.dumps(recipe))
    recipe_path = output / "recipe.json"
    if recipe_path.is_file() and json.loads(recipe_path.read_text()) != recipe:
        raise RuntimeError(f"已有配置与当前试验不一致：{output}")
    metrics_path = output / "metrics.json"
    if metrics_path.is_file() and (output / "final.npz").is_file():
        return json.loads(metrics_path.read_text())
    small.save_json(recipe_path, recipe)

    survey = make_survey(data, config, wavelet)
    model = make_model(vp_start, data["rho"], config, device, network=network, trainable=True)
    np.testing.assert_array_equal(model.get_model("vp"), vp_start)
    observation = SeismicData(survey)
    observation.data = {"p": p_obs}
    observation.data_masks = mask[:, None, :]
    dt = config["dt_s"]
    loss = Misfit_waveform_L2(dt=dt)
    if ws_config is not None:
        loss = Misfit_WS_dUOT(dt, **ws_config, cache_observed=True,
                             trace_mask=torch.as_tensor(mask, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.75)
    regularization = {}
    if refine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations, eta_min=1.5)
        regularization = dict(regularization_fn=SmoothTV(), regularization_weights_x=[1., 0.],
                              regularization_weights_z=[1., 0.])
    processor = GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=refine)
    fwi_type = AcousticFWI if network is None else DIP_AcousticFWI
    fwi = fwi_type(propagator=make_propagator(model, survey, device), model=model, optimizer=optimizer,
                   scheduler=scheduler, loss_fn=loss, obs_data=observation, gradient_processor=processor,
                   waveform_normalize=False, cache_result=True, cache_result_epoch=1, **regularization)
    times = []
    on_cuda = torch.device(device).type == "cuda"
    for start in range(0, iterations, small.SAVE_INTERVAL):
        stop = min(start + small.SAVE_INTERVAL, iterations)
        begin = time.perf_counter()
        if not on_cuda and network is None:
            # CPU 的 NumPy 快照可能与网格参数共享内存，逐轮复制物理速度。
            for step in range(start, stop):
                fwi.forward(iteration=1, start_iter=step, batch_size=len(data["source_x"]),
                            checkpoint_segments=small.CHECKPOINT_SEGMENTS)
                fwi.iter_vp[-1] = fwi.iter_vp[-1].copy()
        else:
            fwi.forward(iteration=stop-start, start_iter=start, batch_size=len(data["source_x"]),
                        checkpoint_segments=small.CHECKPOINT_SEGMENTS)
        if on_cuda:
            torch.cuda.synchronize(device)
        times.append(time.perf_counter()-begin)
        models = np.asarray(fwi.iter_vp)
        losses = np.asarray(fwi.iter_loss)
        if models.shape[0] != stop or not (np.isfinite(models).all() and np.isfinite(losses).all()):
            raise RuntimeError(f"{output.name} 第 {stop} 轮记录不完整或含非有限值")
        small.save_npz(output / "history.npz", update=np.asarray(fwi.cache_iter_index)+1,
                       vp_m_s=models, loss_before_update=losses, block_seconds=np.array(times))
        print(f"{output.name} {stop}/{iterations}，loss={losses[-1]:.6g}，{times[-1]/(stop-start):.2f} s/it。", flush=True)
    vp = models[-1]
    pressure = forward_pressure(vp, data["rho"], survey, config, device)
    residual = pressure - p_obs
    metrics = imaging_metrics(vp, data["vp_true"], interface_rows)
    metrics.update(iterations=iterations, wall_seconds=sum(times), device=device, active_traces=int(mask.sum()),
                   active_pressure_residual=small.rms(residual.transpose(0, 2, 1)[mask]) / small.rms(p_obs.transpose(0, 2, 1)[mask]),
                   full_pressure_residual=small.rms(residual) / small.rms(p_obs),
                   native_loss_increases=int(np.count_nonzero(np.diff(losses) > 0)))
    small.save_npz(output / "final.npz", vp=vp, p_syn=pressure, trace_mask=mask)
    small.save_json(metrics_path, metrics)
    return metrics


def quick_inputs(hard):
    """从冻结档恢复 8 Hz 的未掩码压力，并匹配原有震源增益。"""
    directory = small.load_lock(hard)
    data, config = small.load_candidate(directory)
    with np.load(hard / "stage2" / "stage1_replay" / "dip_ws_duot" / "final.npz") as reference:
        vp_start = reference["vp"]
    p_obs = (data["p_hp"] * config["pressure_gain"]).astype(np.float32)
    np.testing.assert_array_equal(p_obs * data["trace_mask"][:, None, :], data["p_obs"])
    return data, config, vp_start, p_obs


def run_quick(root, hard, case, device):
    data, config, vp_start, p_obs = quick_inputs(hard)
    mask = data["trace_mask"]
    if case == "full_tv":
        mask = np.ones_like(mask)
    return run_case(root / "offset_qc" / case, data, config, device, vp_start, data["source_wavelet"], p_obs, mask,
                    iterations=100, rate=8., refine=True)


def quick_report(root, hard):
    data, _, vp_start, _ = quick_inputs(hard)
    output = root / "offset_qc"
    models = [data["vp_true"], vp_start]
    titles = ["True Vp", "Stage 1 replay"]
    report = dict(initial=imaging_metrics(vp_start, data["vp_true"], (14, 34)), cases={})
    for case, title in zip(QUICK_CASES, ("Far offsets + TV", "All offsets + TV")):
        folder = output / case
        if not (folder / "metrics.json").is_file():
            continue
        report["cases"][case] = json.loads((folder / "metrics.json").read_text())
        with np.load(folder / "final.npz") as archive:
            models.append(archive["vp"])
        titles.append(title)
    report["complete"] = len(report["cases"]) == len(QUICK_CASES)
    small.plot_velocity_comparison(output / "velocity_comparison.png", data["vp_true"], models, titles)
    small.save_json(output / "summary.json", report)
    print(f"全偏移对照汇总已保存至 {output / 'summary.json'}。", flush=True)


def prepare_hd(root, device):
    """生成 15 Hz 分阶段炮集，输入、正演稳定性和源谱均写入独立目录。"""
    output = root / "hd"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").is_file():
        load_hd(root)
        return
    config = dict(nt=1067, dt_s=0.0015, dx_m=12.5, dz_m=12.5, nabc=40, source_f0_hz=15.,
                  source_delay_s=small.SOURCE_DELAY, minimum_stage1_offset_m=600.,
                  low_band_hz=[6., 12.], full_band_hz=[6., 28.], interface_depths_m=[175., 425., 650.])
    nz, nx = small.NZ, small.NX
    iz, ix = np.mgrid[:nz, :nx]
    vp_true = np.where(iz < 14, 1950., np.where(iz < 34, 2450., np.where(iz < 52, 2900., 3250.)))
    anomaly = ((iz - 24) / 7) ** 2 + ((ix - 80) / 10) ** 2 <= 1
    vp_true[anomaly] += 350.
    vp_true = vp_true.astype(np.float32)
    vp_init = (1350. + 1000. * iz / (nz - 1)).astype(np.float32)
    rho = np.full((nz, nx), 2000., dtype=np.float32)
    data = dict(vp_true=vp_true, vp_init=vp_init, rho=rho, source_x=np.arange(4, 125, 8), receiver_x=np.arange(0, nx, 2))
    offsets = np.abs(data["source_x"][:, None] - data["receiver_x"][None, :]) * config["dx_m"]
    data["stage1_mask"] = offsets >= config["minimum_stage1_offset_m"]
    dt, nt = config["dt_s"], config["nt"]
    t, source = small.wavelet(nt, dt, config["source_f0_hz"], t0=config["source_delay_s"])
    data["t"] = t
    p_raw = forward_pressure(vp_true, rho, make_survey(data, config, source), config, device)
    # 对压力和子波使用相同因果滤波器，检查在本数值正演下的等价性。
    spectra = {}
    for name in ("low", "full"):
        sos = butter(4, config[f"{name}_band_hz"], fs=1 / dt, btype="bandpass", output="sos")
        wavelet = sosfilt(sos, source)
        pressure = sosfilt(sos, p_raw, axis=1)
        replay = forward_pressure(vp_true, rho, make_survey(data, config, wavelet), config, device)
        replay_error = small.rms(pressure-replay) / small.rms(pressure)
        if replay_error >= 1e-4:
            raise RuntimeError(f"{name} 观测和子波滤波的正演相对差 {replay_error:.3g}")
        power = np.abs(np.fft.rfft(wavelet, 4096)) ** 2
        frequency = np.fft.rfftfreq(4096, dt)
        peak_hz = float(frequency[power.argmax()])
        f99_hz = float(frequency[np.searchsorted(np.cumsum(power), .99 * power.sum())])
        spectra[name] = dict(source_peak_hz=peak_hz, source_f99_hz=f99_hz, replay_relative_error=replay_error,
                             true_min_points_per_wavelength_f99=float(vp_true.min()) / (f99_hz * config["dx_m"]),
                             bound_min_points_per_wavelength_f99=small.VP_BOUND[0] / (f99_hz * config["dx_m"]))
        data[f"wavelet_{name}"] = wavelet
        data[f"p_{name}"] = pressure
    gain = 1. / small.rms(data["p_full"])
    for name in ("low", "full"):
        data[f"wavelet_{name}"] *= gain
        data[f"p_{name}"] = (data[f"p_{name}"] * gain).astype(np.float32)
    survey_low = make_survey(data, config, data["wavelet_low"])
    data["p_init_low"] = forward_pressure(vp_init, rho, survey_low, config, device)
    # 网格上界均匀模型压力用于独立检查有限性及晚时振幅，避免只凭 CFL 数判断 PML。
    survey_full = make_survey(data, config, data["wavelet_full"])
    bound_pressure = forward_pressure(np.full_like(vp_true, small.VP_BOUND[1]), rho, survey_full, config, device)
    early_rms = small.rms(bound_pressure[:, :nt//2])
    late_rms = small.rms(bound_pressure[:, -100:])
    if early_rms <= 0. or late_rms >= early_rms:
        raise RuntimeError("最高允许速度均匀模型的晚时压力没有通过衰减检查")
    config.update(spectra=spectra, gain=gain, stability_qc=dict(cfl_axial=small.VP_BOUND[1]*dt/config["dx_m"],
                  uniform_vp_m_s=small.VP_BOUND[1], early_rms=early_rms, late_rms=late_rms),
                  shots=len(data["source_x"]), receivers=len(data["receiver_x"]))
    small.save_npz(output / "data.npz", **data)
    config["data_sha256"] = small.sha256(output / "data.npz")
    small.save_json(output / "config.json", config)
    print(f"15 Hz 炮集和 PML 体检完成。{output / 'config.json'}", flush=True)


def load_hd(root):
    """读取冻结的高清炮集，验证后续分组均使用同一快照。"""
    output = root / "hd"
    config = json.loads((output / "config.json").read_text())
    if small.sha256(output / "data.npz") != config["data_sha256"]:
        raise RuntimeError("高清验证炮集与配置指纹不符")
    with np.load(output / "data.npz") as archive:
        return dict(archive), config


def run_hd(root, case, device, *, updates=None):
    """从相同初模比较低频长偏移 2×2，或从 CNN＋WS-dUOT 终模接续全频全偏移。"""
    data, config = load_hd(root)
    output = root / "hd"
    refine = case == "grid_full_tv"
    if updates is not None:
        # 单步冒烟另存，保证其输出不会被正式精修误用。
        output = output / "smoke"
    vp_start = data["vp_init"]
    if refine:
        start_folder = output / "dip_ws_duot"
        if not (start_folder / "metrics.json").is_file():
            raise RuntimeError("全频精修需要先完成相同预算路径下的 dip_ws_duot")
        with np.load(start_folder / "final.npz") as stage1:
            vp_start = stage1["vp"]
    network = None
    if case.startswith("dip_"):
        torch.manual_seed(small.SEED)
        backbone = CNN(vp_start.shape, in_channels=[64, 64, 32], unit=1000, device=device).to(device)
        network = small.ZeroInitDeltaNet(backbone)
    band = "full" if refine else "low"
    mask = np.ones_like(data["stage1_mask"]) if refine else data["stage1_mask"]
    rate = 8. if refine else (1e-4 if network is not None else 10.)
    ws_config = HD_WS if case.endswith("ws_duot") else None
    iterations = (150 if refine else 100) if updates is None else updates
    return run_case(output / case, data, config, device, vp_start, data[f"wavelet_{band}"], data[f"p_{band}"], mask,
                    iterations=iterations, rate=rate, network=network, ws_config=ws_config, refine=refine,
                    interface_rows=HD_INTERVALS)


def hd_arrival_qc(p_obs, p_syn, data, config):
    """在相同 600–1200 m 首波窗口计算可靠道及其相对低带半周期的时差。"""
    dt = config["dt_s"]
    half_period = 0.5 / config["spectra"]["low"]["source_peak_hz"]
    shifts = np.arange(-round(.1 / dt), round(.25 / dt) + 1)
    t = data["t"]
    offsets = np.abs(data["source_x"][:, None] - data["receiver_x"][None, :]) * config["dx_m"]
    window = data["stage1_mask"] & (offsets <= 1200.)
    lags = np.full(offsets.shape, np.nan)
    for shot, receiver in np.argwhere(window):
        center = config["source_delay_s"] + offsets[shot, receiver] / 1950.
        indices = np.flatnonzero((t >= center - .055) & (t <= center + .085))
        ref = p_obs[shot, indices, receiver].astype(np.float64)
        shifted = p_syn[shot, indices[None, :] + shifts[:, None], receiver].astype(np.float64)
        norms = np.linalg.norm(ref) * np.linalg.norm(shifted, axis=1)
        scores = np.divide((shifted*ref).sum(axis=1), norms, out=np.zeros_like(norms), where=norms > 0)
        best = scores.argmax()
        if 0 < best < len(shifts)-1 and scores[best] >= .8:
            lags[shot, receiver] = shifts[best] * dt
    reliable = np.isfinite(lags)
    skipped = reliable & (np.abs(lags) > half_period)
    return lags, reliable, skipped


def hd_report(root, device):
    """对比两种尺度数据的数值结果与统一色标速度/残差图。"""
    data, config = load_hd(root)
    output = root / "hd"
    models, labels = [data["vp_true"], data["vp_init"]], ["True Vp", "Initial Vp"]
    lags, reliable, skipped = hd_arrival_qc(data["p_low"], data["p_init_low"], data, config)
    count = int(reliable.sum())
    report = dict(initial=imaging_metrics(data["vp_init"], data["vp_true"], HD_INTERVALS),
                  initial_reliable_traces=count, initial_cycle_skipped_fraction=int(skipped.sum())/max(count, 1),
                  cases={})
    for case, title in zip(HD_CASES, HD_LABELS):
        case_dir = output / case
        if not (case_dir / "metrics.json").is_file():
            continue
        metrics = json.loads((case_dir / "metrics.json").read_text())
        with np.load(case_dir / "final.npz") as archive:
            models.append(archive["vp"])
            if case != "grid_full_tv":
                lags, valid, skipped = hd_arrival_qc(data["p_low"], archive["p_syn"], data, config)
                valid &= reliable
                metrics.update(median_lag_ms=float(np.median(np.abs(lags[valid]))*1000) if valid.any() else None,
                               cycle_skipped_fraction=int((reliable & skipped).sum())/max(count, 1),
                               unresolved_fraction=int((reliable & (~valid | skipped)).sum())/max(count, 1))
        labels.append(title)
        report["cases"][case] = metrics
    report["complete"] = len(report["cases"]) == len(HD_CASES)
    cases = report["cases"]
    if all(case in cases for case in HD_CASES[:2]):
        limit = 0.75 * report["initial"]["background_rmse_m_s"]
        easy = [case for case in HD_CASES[:2] if cases[case]["background_rmse_m_s"] <= limit
                and cases[case]["unresolved_fraction"] < 0.25]
        double_skip = count >= 20 and report["initial_cycle_skipped_fraction"] >= 0.25 and not easy
        double_skip = double_skip and all(cases[case]["cycle_skipped_fraction"] > 0. for case in HD_CASES[:2])
        report.update(background_rmse_easy_limit_m_s=limit, easy_l2_cases=easy, double_skip_gate=double_skip)
    if "grid_full_tv" in cases and "dip_ws_duot" in cases:
        # 以同一宽频带角度评估接力起点及终态，避免混用 Stage 1 的低带数据残差。
        with np.load(output / "dip_ws_duot" / "final.npz") as stage1:
            vp_start = stage1["vp"]
        survey = make_survey(data, config, data["wavelet_full"])
        p_start = forward_pressure(vp_start, data["rho"], survey, config, device)
        p_full = data["p_full"]
        report["stage2_start_full_pressure_residual"] = small.rms(p_start - p_full) / small.rms(p_full)
    small.plot_velocity_comparison(output / "velocity_comparison.png", data["vp_true"], models, labels)
    small.save_json(output / "summary.json", report)
    print(f"高清成像汇总已保存至 {output / 'summary.json'}。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("quick", "quick-report", "hd-prepare", "hd", "hd-report"), required=True)
    parser.add_argument("--case", choices=QUICK_CASES + HD_CASES)
    parser.add_argument("--updates", type=int, help="只用于 hd 的独立冒烟目录")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hard", type=Path, default=DATA_ROOT / "sc_wsuot_hard")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "sc_wsuot_imaging")
    args = parser.parse_args()
    if args.stage == "quick" and args.case not in QUICK_CASES:
        parser.error("quick 阶段需要对应的 --case")
    if args.stage == "hd" and args.case not in HD_CASES:
        parser.error("hd 阶段需要对应的 --case")
    if args.updates is not None and (args.stage != "hd" or args.updates < 1):
        parser.error("--updates 须为 hd 冒烟测试的正轮数")
    if args.stage == "quick":
        run_quick(args.out, args.hard, args.case, args.device)
    elif args.stage == "quick-report":
        quick_report(args.out, args.hard)
    elif args.stage == "hd-prepare":
        prepare_hd(args.out, args.device)
    elif args.stage == "hd":
        run_hd(args.out, args.case, args.device, updates=args.updates)
    else:
        hd_report(args.out, args.device)


if __name__ == "__main__":
    main()
