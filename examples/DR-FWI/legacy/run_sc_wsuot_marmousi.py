"""40 m 去水层 Marmousi-2 的 SC-WSUOT 两阶段反演与数值体检。"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, correlate, sosfilt
from skimage.metrics import structural_similarity

import run_sc_wsuot_imaging as imaging
from run_sc_wsuot_ablation import LateWeightedL2, ScaledFWI, ScaledGrid, ScaledTV
from run_sc_wsuot_wide import CHECKPOINT_SEGMENTS, make_network, validate_recipe
from ADFWI.utils import load_marmousi_model, resample_marmousi_model

small = imaging.small
ROOT = imaging.DATA_ROOT / "sc_wsuot_marmousi"
MODEL_DIR = Path(__file__).resolve().parents[1] / "datasets" / "marmousi2_source"
STAGE1_CASES = imaging.HD_CASES[:4]
BANDS = (3, 4, 5)
LOW_BAND, FULL_BAND = BANDS[0], BANDS[-1]


def init_distributed(default_device):
    """若由 torchrun 启动则初始化 NCCL 进程组，否则保持单卡模式。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 1, default_device
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    return rank, world_size, f"cuda:{local_rank}"


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def dist_barrier():
    if dist.is_initialized():
        dist.barrier()


def shot_shard(n_shots, rank, world_size):
    """按炮交错切分索引，保证各卡炮数和长偏移有效道数均衡。"""
    if world_size <= 1:
        return np.arange(n_shots, dtype=int)
    if n_shots < world_size:
        raise RuntimeError(f"炮数 {n_shots} 少于并行卡数 {world_size}")
    return np.arange(rank, n_shots, world_size, dtype=int)


def make_fast_propagator(model, survey, device, cfg):
    """仅记录压力分量以减少每时间步对未用速度分量的冗余显存读写。"""
    prop = imaging.make_propagator(model, survey, device, config=cfg)
    prop.record_velocity = False
    return prop


def broadcast_model_state(model):
    """广播模型参数与缓冲区，确保多卡初始状态逐位一致。"""
    if not dist.is_initialized():
        return
    with torch.no_grad():
        for tensor in model.parameters():
            dist.broadcast(tensor.data, src=0)
        for tensor in model.buffers():
            dist.broadcast(tensor.data, src=0)


def register_grad_allreduce_hook(optimizer):
    """在 Adam.step 前汇总各卡参数梯度（严格等价于全炮求和）。"""
    if not dist.is_initialized():
        return

    def _sync(opt, args, kwargs):
        for group in opt.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)

    optimizer.register_step_pre_hook(_sync)


class DistributedScaledFWI(ScaledFWI):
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


def shard_data(data, shot_indices):
    """提取本卡负责的炮集子集，保持其余网格数组共享。"""
    local = dict(data)
    local["source_x"] = data["source_x"][shot_indices]
    local["offset_m"] = data["offset_m"][shot_indices]
    local["stage1_mask"] = data["stage1_mask"][shot_indices]
    return local


def predict(vp, data, cfg, wavelet, device, checkpoint_segments=0):
    """输入 Vp（m/s）、固定密度和采样子波，返回 [炮, 时间, 道] 压力。"""
    n_shots = len(data["source_x"])
    if dist.is_initialized() and n_shots >= dist.get_world_size():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        idx = shot_shard(n_shots, rank, world_size)
        local_data = shard_data(data, idx)
        survey = imaging.make_survey(local_data, cfg, wavelet)
        model = imaging.make_model(vp, data["rho"], cfg, device, trainable=False)
        prop = make_fast_propagator(model, survey, device, cfg)
        with torch.no_grad():
            local_p = prop.forward(checkpoint_segments=0)["p"].cpu().numpy()
        gathered = [None] * world_size
        dist.all_gather_object(gathered, (idx, local_p))
        full = np.empty((n_shots, local_p.shape[1], local_p.shape[2]), dtype=local_p.dtype)
        for part_idx, part_p in gathered:
            full[part_idx] = part_p
        if not np.isfinite(full).all():
            raise RuntimeError("正演压力包含非有限值")
        return full
    survey = imaging.make_survey(data, cfg, wavelet)
    model = imaging.make_model(vp, data["rho"], cfg, device, trainable=False)
    prop = make_fast_propagator(model, survey, device, cfg)
    with torch.no_grad():
        pressure = prop.forward(checkpoint_segments=checkpoint_segments)["p"].cpu().numpy()
    if not np.isfinite(pressure).all():
        raise RuntimeError("正演压力包含非有限值")
    return pressure


def distributed_iterate(fwi, optimizer, scheduler, output, updates, offset, device, checkpoint_segments):
    """兼容单卡与多卡（torchrun）的迭代与断点续跑，仅 rank 0 落盘并汇总全局损失。"""
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    checkpoint = output / "checkpoint.pt"
    models, losses, times = [], [], []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu")
        models, losses, times = state["models"], state["losses"], state["block_seconds"]
        fwi.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        fwi.model.forward()
        del state
    dist_barrier()
    completed = len(models)
    if completed > updates or completed != len(losses):
        raise RuntimeError(f"检查点与预算不符：{checkpoint}")
    for start in range(completed, updates, 5):
        stop = min(start + 5, updates)
        begin = time.perf_counter()
        for step in range(start, stop):
            fwi.forward(iteration=1, start_iter=offset + step, batch_size=fwi.propagator.src_n,
                        checkpoint_segments=checkpoint_segments)
            step_loss = float(fwi.iter_loss[-1])
            if is_dist:
                loss_t = torch.tensor(step_loss, device=device, dtype=torch.float64)
                dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
                step_loss = float(loss_t.item())
            step_vp = fwi.iter_vp[-1].copy()
            models.append(step_vp)
            losses.append(step_loss)
            if not np.isfinite(step_loss) or not np.isfinite(step_vp).all():
                raise RuntimeError(f"{output.name} 更新 {offset + step + 1} 出现非有限值")
            for field in ("iter_vp", "iter_rho", "iter_loss", "cache_iter_index", "iter_vp_grad"):
                if hasattr(fwi, field):
                    getattr(fwi, field).clear()
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - begin)
        if rank == 0:
            temporary = output / "checkpoint.pt.tmp"
            torch.save(dict(model=fwi.model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), models=models, losses=losses,
                            block_seconds=times), temporary)
            temporary.replace(checkpoint)
            small.save_npz(output / "history.npz", update=np.arange(1, stop + 1) + offset,
                           vp_m_s=np.asarray(models), loss_before_update=np.asarray(losses),
                           block_seconds=np.asarray(times))
            print(f"{output.name} {stop}/{updates}，loss={losses[-1]:.6g}，{times[-1] / (stop - start):.2f} s/it", flush=True)
        dist_barrier()
    if completed == updates and rank == 0:
        small.save_npz(output / "history.npz", update=np.arange(1, updates + 1) + offset,
                       vp_m_s=np.asarray(models), loss_before_update=np.asarray(losses),
                       block_seconds=np.asarray(times))
    dist_barrier()
    return models[-1], losses, sum(times)


def load_data(root):
    """校验炮集指纹，返回 SI 单位的模型、采样配置及归一化压力数组。"""
    cfg = json.loads((root / "config.json").read_text())
    path = root / "data.npz"
    if small.sha256(path) != cfg["data_sha256"]:
        raise RuntimeError("Marmousi-2 炮集指纹与配置不符")
    with np.load(path) as archive:
        return dict(archive), cfg


def prepare(root, device, smoke):
    """从本地 SEG-Y 裁出 40 m 网格，生成同源三频带炮集及稳定性诊断。"""
    if (root / "config.json").exists():
        _, cfg = load_data(root)
        if cfg["smoke"] != smoke:
            raise RuntimeError("已有数据的炮检几何与本次模式不符")
        return
    cfg = dict(nx=200, nz=76, nt=2500, dt_s=.003, dx_m=40., dz_m=40.,
               x_start_m=5000., z_start_m=500., vp_bound_m_s=[1400., 4800.],
               nabc=40, acquisition_z=2, free_surface=False,
               source_f0_hz=5., source_delay_s=.45, minimum_stage1_offset_m=1600.,
               center_x_m=[7000., 11000.], gaussian_sigma_grid=15., initial_vp_factor=.86,
               stage1_updates=1 if smoke else 150,
               stage2_schedule=list(zip(BANDS, (1, 1, 1) if smoke else (40, 50, 60))),
               smoke=smoke)
    # 3 Hz 周期较 15 Hz 长约 3 倍，epsilon 与 rho 量纲为 s²，同步按 3²=9 倍缩放以保持大时移凸性。
    cfg["ws_duot"] = dict(small.WS_CONFIG, frequencies=(2., 3., 4.),
                          epsilon=0.032, rho=0.81,
                          time_bin=max(1, round(cfg["nt"] / 80)))
    for name in ("vp", "vs", "density"):
        path = MODEL_DIR / f"{name}_marmousi-ii.segy.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
    model = load_marmousi_model(str(MODEL_DIR))
    x = cfg["x_start_m"] + cfg["dx_m"] * np.arange(cfg["nx"])
    z = cfg["z_start_m"] + cfg["dz_m"] * np.arange(cfg["nz"])
    sampled = resample_marmousi_model(x, z, model)
    # 原生插值返回 [x,z]，正演采用 [z,x]。深度从原模型 500 m 起算。
    truth = sampled["vp"].T.astype(np.float32)
    rho = sampled["rho"].T.astype(np.float32)
    del model, sampled
    lo, hi = cfg["vp_bound_m_s"]
    # 在平滑初模上施加可追踪的系统性偏慢，用长偏移首波体检初始跳周风险。
    initial = cfg["initial_vp_factor"] * gaussian_filter(truth, cfg["gaussian_sigma_grid"])
    initial = np.clip(initial, lo, hi)
    if not np.isfinite(truth).all() or truth.min() < lo or truth.max() > hi:
        raise RuntimeError("真值 Vp 超出配置的物理速度边界")
    if not np.isfinite(rho).all() or rho.min() <= 0.:
        raise RuntimeError("真值密度必须有限且为正")
    x_src = np.round(np.linspace(2, 197, 6)).astype(int) if smoke else np.arange(2, 198, 5)
    x_rcv = np.round(np.linspace(0, 199, 32)).astype(int) if smoke else np.arange(0, 200, 2)
    offsets = np.abs(x_src[:, None] - x_rcv[None, :]) * cfg["dx_m"]
    data = dict(vp_true=truth, vp_init=initial, rho=rho, x_m=x, z_m=z,
                source_x=x_src, receiver_x=x_rcv, offset_m=offsets,
                stage1_mask=offsets >= cfg["minimum_stage1_offset_m"])
    dt, nt = cfg["dt_s"], cfg["nt"]
    cfl = hi * dt / cfg["dx_m"]
    if cfl >= .5:
        raise RuntimeError(f"轴向 CFL {cfl:.3f} 超出本算例的 0.5 筛选阈值")
    data["t"], raw_wavelet = small.wavelet(nt, dt, cfg["source_f0_hz"], t0=cfg["source_delay_s"])
    # 40 m 网格上先限制震源频带，再正演最宽频观测，以免未滤波的高频参与传播。
    broad_sos = butter(8, [1.5, FULL_BAND], fs=1 / dt, btype="bandpass", output="sos")
    full_wavelet = sosfilt(broad_sos, raw_wavelet)
    print(f"Vp={truth.min():.1f}–{truth.max():.1f} m/s，初模={initial.min():.1f}–{initial.max():.1f} m/s，"
          f"{len(x_src)} 炮 × {len(x_rcv)} 道，开始正演", flush=True)
    full_pressure = predict(truth, data, cfg, full_wavelet, device)
    gain = 1. / small.rms(full_pressure)
    cfg["bands"] = {}
    for high in BANDS:
        if high == FULL_BAND:
            wavelet, pressure = full_wavelet, full_pressure
        else:
            sos = butter(8, high, fs=1 / dt, btype="lowpass", output="sos")
            wavelet = sosfilt(sos, full_wavelet)
            pressure = sosfilt(sos, full_pressure, axis=1).astype(np.float32)
        # 同一因果滤波作用于压力和子波，比较回放以检查时间、相位及正演口径。
        replay = predict(truth, data, cfg, wavelet, device)
        error = small.rms(replay - pressure) / small.rms(pressure)
        power = np.abs(np.fft.rfft(wavelet, 8192)) ** 2
        frequency = np.fft.rfftfreq(8192, dt)
        f99 = float(frequency[np.searchsorted(np.cumsum(power), .99 * power.sum())])
        ppw = lo / (f99 * cfg["dx_m"])
        if error >= 1.e-4 or ppw < 6.:
            raise RuntimeError(f"{high} Hz 档体检失败，回放误差 {error:.3g}，最少 {ppw:.2f} 点/波长")
        cfg["bands"][str(high)] = dict(replay_relative_error=error, f99_hz=f99,
                                       source_peak_hz=float(frequency[power.argmax()]),
                                       bound_min_points_per_wavelength=ppw)
        data[f"p_{high}"] = pressure * gain
        data[f"wavelet_{high}"] = wavelet * gain
        print(f"{high} Hz 档回放相对误差 {error:.3g}，f99={f99:.3f} Hz，{ppw:.2f} 点/波长", flush=True)
    bound_pressure = predict(np.full_like(truth, hi), data, cfg, data[f"wavelet_{FULL_BAND}"], device)
    early_rms = small.rms(bound_pressure[:, :nt // 2])
    late_rms = small.rms(bound_pressure[:, -100:])
    if early_rms <= 0. or late_rms >= early_rms:
        raise RuntimeError("速度上界均匀模型的晚时压力未衰减")
    for high in (LOW_BAND, FULL_BAND):
        data[f"p_init_{high}"] = predict(initial, data, cfg, data[f"wavelet_{high}"], device)
    cfg.update(pressure_scale=gain, shots=len(x_src), receivers=len(x_rcv),
               stage1_traces=int(data["stage1_mask"].sum()), max_offset_m=float(offsets.max()),
               last_sample_s=(nt - 1) * dt, vp_true_range_m_s=[float(truth.min()), float(truth.max())],
               vp_init_range_m_s=[float(initial.min()), float(initial.max())],
               rho_range_kg_m3=[float(rho.min()), float(rho.max())],
               pml_qc=dict(uniform_vp_m_s=hi, early_rms=early_rms, late_rms=late_rms,
                           tail_ratio=late_rms / early_rms, cfl_axial=cfl))
    small.save_npz(root / "data.npz", **data)
    cfg["data_sha256"] = small.sha256(root / "data.npz")
    small.save_json(root / "config.json", cfg)
    print(f"炮集已归档，Stage 1 长偏移 {cfg['stage1_traces']} 道", flush=True)


def parameter_scale(cfg):
    """按去水层后相对深度计算无量纲 [nz,1] 速度增量倍率。"""
    z_norm = np.linspace(0., 1., cfg["nz"])
    scale = np.interp(z_norm, [0., .05, .25, .60, .90, 1.], [.5, .5, 1., 2., 2.5, 2.5])
    return scale[:, None].astype(np.float32)


def arrival_qc(p_obs, p_syn, data, cfg):
    """从归一化压力拾取长偏移首波代理，返回匹配时移（ms）与相关系数。"""
    dt = cfg["dt_s"]
    half_cycle = .5 / cfg["bands"][str(LOW_BAND)]["source_peak_hz"]
    half_samples = round(half_cycle / dt)
    mask = data["stage1_mask"]
    lags = np.full(mask.shape, np.nan)
    scores = np.full(mask.shape, np.nan)
    for shot, receiver in np.argwhere(mask):
        obs = p_obs[shot, :, receiver].astype(np.float64)
        syn = p_syn[shot, :, receiver].astype(np.float64)
        obs_peak, syn_peak = np.max(np.abs(obs)), np.max(np.abs(syn))
        if min(obs_peak, syn_peak) <= 0.:
            continue
        # 以各道 5% 峰值拾取起跳，在合成起跳附近搜索以减少错配后续波峰。
        obs_onset = int(np.argmax(np.abs(obs) >= .05 * obs_peak))
        syn_onset = int(np.argmax(np.abs(syn) >= .05 * syn_peak))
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
        corr = correlate(window, ref, mode="valid") / np.maximum(norm, 1.e-30)
        best = int(corr.argmax())
        scores[shot, receiver] = corr[best]
        if corr[best] >= .55:
            lags[shot, receiver] = (search_start + best - start) * dt * 1000.
    valid = lags[mask & np.isfinite(lags)]
    count = int(mask.sum())
    beyond = int((np.abs(valid) >= half_cycle * 1000.).sum())
    summary = dict(half_cycle_ms=half_cycle * 1000., traces=count, matched_traces=len(valid),
                   beyond_half_cycle_traces=beyond,
                   beyond_half_cycle_fraction_matched=beyond / len(valid) if len(valid) else None,
                   unresolved_fraction=(count - len(valid) + beyond) / count,
                   median_lag_ms=float(np.median(valid)) if len(valid) else None,
                   median_abs_lag_ms=float(np.median(np.abs(valid))) if len(valid) else None)
    return summary, lags, scores


def first_step_qc(data, cfg, device):
    """试探首个 Adam 更新，使内域速度增量 RMS 落在 8–12 m/s。"""
    start = data["vp_init"]
    net = make_network(start.shape, device)
    survey = imaging.make_survey(data, cfg, data[f"wavelet_{LOW_BAND}"])
    model = imaging.make_model(start, data["rho"], cfg, device, network=net)
    prop = imaging.make_propagator(model, survey, device, config=cfg)
    mask = torch.as_tensor(data["stage1_mask"], device=device)
    obs = torch.as_tensor(data[f"p_{LOW_BAND}"], device=device) * mask[:, None, :]
    loss = imaging.Misfit_WS_dUOT(cfg["dt_s"], **cfg["ws_duot"], trace_mask=mask)
    pressure = prop.forward(checkpoint_segments=CHECKPOINT_SEGMENTS)["p"] * mask[:, None, :]
    loss.forward(pressure, obs).backward()
    params = list(net.parameters())
    initial = [param.detach().clone() for param in params]
    trials = []
    rate = 1.e-4
    for _ in range(4):
        torch.optim.Adam(params, lr=rate).step()
        with torch.no_grad():
            model.forward()
            update = model.get_model("vp") - start
            rms = small.rms(update[4:cfg["nz"] - 4, 8:-8])
            for param, saved in zip(params, initial):
                param.copy_(saved)
        trials.append(dict(lr=rate, interior_rms_m_s=rms))
        if 8. <= rms <= 12.:
            return dict(lr=rate, trials=trials, loss="WS-dUOT")
        if not np.isfinite(rms) or rms <= 0.:
            break
        rate *= 10. / rms
    raise RuntimeError(f"CNN 首步 RMS 未落在 8–12 m/s，{trials}")


def fast_qc(root, device):
    """检查首波时差、物理 Vp 与缩放参数的导数及 CNN 首步速度增量。"""
    data, cfg = load_data(root)
    out = root / "fast_qc"
    out.mkdir(exist_ok=True)
    if (out / "summary.json").is_file():
        if json.loads((out / "summary.json").read_text())["data_sha256"] != cfg["data_sha256"]:
            raise RuntimeError("体检与当前数据指纹不符")
        return
    # 固定的平滑无量纲增益提高晚时反射贡献，同样作用于观测与合成。
    gain = (1. + 3. * (data["t"] / data["t"][-1]) ** 1.5).astype(np.float32)
    arrivals, lags, scores = arrival_qc(data[f"p_{LOW_BAND}"], data[f"p_init_{LOW_BAND}"], data, cfg)
    print(f"初模长偏移首波体检 {arrivals}", flush=True)
    wavelet = data[f"wavelet_{FULL_BAND}"]
    obs = torch.as_tensor(data[f"p_{FULL_BAND}"], device=device)
    start, truth = data["vp_init"], data["vp_true"]
    scale = parameter_scale(cfg)
    survey = imaging.make_survey(data, cfg, wavelet)
    model = ScaledGrid(start, data["rho"], cfg, scale, device)
    prop = imaging.make_propagator(model, survey, device, config=cfg)
    l2 = imaging.Misfit_waveform_L2(dt=cfg["dt_s"])
    syn = prop.forward(checkpoint_segments=CHECKPOINT_SEGMENTS)["p"]
    l2.forward(syn, obs).backward()
    grad_vp = model.vp.grad.detach().cpu().numpy()
    grad_u = model.u.grad.detach().cpu().numpy()
    del prop, model, syn
    tv = ScaledTV(1.)
    tv.alphaz = .25
    vp_tv = torch.tensor(truth, dtype=torch.float64, requires_grad=True)
    tv(vp_tv).backward()
    grad_tv = vp_tv.grad.numpy()

    finite_diff = {}
    rows = slice(round(.55 * cfg["nz"]), round(.9 * cfg["nz"]))
    for name, grad in (("l2", grad_vp), ("smooth_tv", grad_tv), ("scaled_grid", grad_u)):
        direction = np.zeros_like(grad)
        direction[rows, 8:-8] = grad[rows, 8:-8]
        direction /= max(float(np.abs(direction).max()), 1.e-20)
        physical_direction = direction * scale if name == "scaled_grid" else direction
        autodiff = float(np.sum(grad * direction, dtype=np.float64))
        values = []
        for step in (-.5, .5):
            if name == "smooth_tv":
                vp = vp_tv.detach() + step * torch.as_tensor(direction)
                values.append(float(tv(vp)))
            else:
                vp = start + step * physical_direction
                pressure = torch.as_tensor(predict(vp, data, cfg, wavelet, device), device=device)
                values.append(float(l2.forward(pressure, obs)))
        numerical = values[1] - values[0]
        relative_error = abs(numerical - autodiff) / max(abs(autodiff), 1.e-20)
        finite_diff[name] = dict(autodiff=autodiff, finite_difference=numerical, relative_error=relative_error)
    small.save_npz(out / "diagnostics.npz", late_time_gain=gain, initial_lags_ms=lags,
                   initial_xcorr=scores, data_gradient=grad_vp, scaled_gradient=grad_u, tv_gradient=grad_tv)
    small.save_json(out / "gradient_qc.json", finite_diff)
    print(f"中心差分 {finite_diff}", flush=True)
    if any(not np.isfinite(item["relative_error"]) or item["relative_error"] >= .05
           or item["autodiff"] == 0. for item in finite_diff.values()):
        raise RuntimeError("中心差分梯度体检失败")
    calibration = first_step_qc(data, cfg, device)
    small.save_json(out / "summary.json", dict(data_sha256=cfg["data_sha256"],
                    late_gain=dict(formula="1 + 3*(t/t_end)**1.5", maximum=float(gain.max())),
                    finite_difference=finite_diff, initial_arrivals=arrivals,
                    cnn_calibration=calibration))
    print(f"CNN 首步标定 {calibration}", flush=True)


def model_metrics(vp, data, cfg):
    """返回全宽和中心区 Vp 误差，RMSE 为 m/s，SSIM 与相对 L2 无量纲。"""
    truth = data["vp_true"]
    data_range = float(truth.max() - truth.min())
    lo, hi = cfg["center_x_m"]
    center = (data["x_m"] >= lo) & (data["x_m"] < hi)
    results = {}
    for name, cols in (("full", slice(None)), ("center", center)):
        ref, estimate = truth[:, cols], vp[:, cols]
        error = estimate - ref
        rmse = small.rms(error)
        relative = rmse / small.rms(ref)
        metric = dict(rmse_m_s=rmse, relative_l2=relative,
                      ssim=float(structural_similarity(ref, estimate, data_range=data_range)),
                      snr_db=float(-20. * np.log10(relative)) if relative else None)
        for label, rows in zip(("shallow", "middle", "deep"), np.array_split(error, 3, axis=0)):
            metric[f"{label}_rmse_m_s"] = small.rms(rows)
        results[name] = metric
    return results


def run_stage1(root, case, device, checkpoint_segments=0):
    """以最低频长偏移道更新网格或 CNN Vp，支持单卡及 torchrun 按炮双卡并行。"""
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    data, cfg = load_data(root)
    qc = json.loads((root / "fast_qc" / "summary.json").read_text())
    if qc["data_sha256"] != cfg["data_sha256"]:
        raise RuntimeError("体检与当前数据指纹不符")
    out = root / "stage1" / case
    if (out / "metrics.json").exists():
        return
    network = make_network(data["vp_init"].shape, device) if case.startswith("dip_") else None
    rate = qc["cnn_calibration"]["lr"] if network is not None else 10.
    ws = case.endswith("ws_duot")
    updates = cfg["stage1_updates"]
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        validate_recipe(out / "recipe.json", dict(case=case, seed=small.SEED, updates=updates, lr=rate,
                        checkpoint_segments=checkpoint_segments, ws_duot=cfg["ws_duot"] if ws else None,
                        band_hz=LOW_BAND, data_sha256=cfg["data_sha256"], scheduler="StepLR(50, .75)"))
    dist_barrier()
    wavelet = data[f"wavelet_{LOW_BAND}"]
    obs_full = data[f"p_{LOW_BAND}"]
    mask_full = data["stage1_mask"]
    shot_indices = shot_shard(len(data["source_x"]), rank, world_size)
    local_data = shard_data(data, shot_indices)
    obs = obs_full[shot_indices]
    mask = mask_full[shot_indices]
    survey = imaging.make_survey(local_data, cfg, wavelet)
    model = imaging.make_model(data["vp_init"], data["rho"], cfg, device, network=network, trainable=True)
    broadcast_model_state(model)
    np.testing.assert_array_equal(model.get_model("vp"), data["vp_init"])
    observation = imaging.SeismicData(survey)
    observation.data = {"p": obs}
    observation.data_masks = mask[:, None, :]
    loss = imaging.Misfit_waveform_L2(dt=cfg["dt_s"])
    if ws:
        loss = imaging.Misfit_WS_dUOT(cfg["dt_s"], **cfg["ws_duot"], cache_observed=True,
                                     trace_mask=torch.as_tensor(mask, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    register_grad_allreduce_hook(optimizer)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=.75)
    fwi_cls = imaging.AcousticFWI if network is None else imaging.DIP_AcousticFWI
    fwi = fwi_cls(propagator=make_fast_propagator(model, survey, device, cfg), model=model,
                  optimizer=optimizer, scheduler=scheduler, loss_fn=loss, obs_data=observation,
                  gradient_processor=imaging.GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=False),
                  waveform_normalize=False, cache_result=True, cache_result_epoch=1)
    vp, losses, seconds = distributed_iterate(fwi, optimizer, scheduler, out, updates, 0, device, checkpoint_segments)
    del fwi, optimizer, scheduler, model, loss
    pressure = predict(vp, data, cfg, wavelet, device, checkpoint_segments=checkpoint_segments)
    full_pressure = predict(vp, data, cfg, data[f"wavelet_{FULL_BAND}"], device, checkpoint_segments=checkpoint_segments)
    if rank == 0:
        residual = (pressure - obs_full).transpose(0, 2, 1)[mask_full]
        arrivals, lags, scores = arrival_qc(obs_full, pressure, data, cfg)
        full_obs = data[f"p_{FULL_BAND}"]
        metrics = model_metrics(vp, data, cfg)
        metrics.update(stage1_pressure_relative_rms=small.rms(residual) / small.rms(obs_full.transpose(0, 2, 1)[mask_full]),
                       pressure_relative_rms=small.rms(full_pressure - full_obs) / small.rms(full_obs),
                       arrivals=arrivals, updates=len(losses), wall_seconds=seconds,
                       native_loss_increases=int((np.diff(losses) > 0).sum()),
                       device=f"{world_size}xGPU" if world_size > 1 else device, world_size=world_size)
        small.save_npz(out / "final.npz", vp=vp, p_syn=pressure, p_syn_full=full_pressure,
                       lags_ms=lags, xcorr=scores)
        small.save_json(out / "metrics.json", metrics)
    dist_barrier()


def run_stage2(root, device, checkpoint_segments=0):
    """从 CNN + WS-dUOT 终模接续全偏移多尺度 Vp 精修，支持单卡及 torchrun 双卡并行。"""
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    data, cfg = load_data(root)
    qc = json.loads((root / "fast_qc" / "summary.json").read_text())
    if qc["data_sha256"] != cfg["data_sha256"]:
        raise RuntimeError("体检与当前数据指纹不符")
    stage1 = root / "stage1" / "dip_ws_duot"
    if not (stage1 / "metrics.json").is_file():
        raise RuntimeError("Stage 2 需要完整的 CNN + WS-dUOT Stage 1")
    out = root / "stage2"
    if (out / "metrics.json").exists():
        return
    initial = json.loads((stage1 / "metrics.json").read_text())
    with np.load(stage1 / "final.npz") as archive:
        vp = archive["vp"]
    schedule = cfg["stage2_schedule"]
    full_obs = data[f"p_{FULL_BAND}"]
    band_scales = {str(high): (small.rms(data[f"p_{high}"]) / small.rms(full_obs)) ** 2
                   for high, _ in schedule}
    with np.load(root / "fast_qc" / "diagnostics.npz") as archive:
        gain = torch.as_tensor(archive["late_time_gain"], device=device)
    scale = parameter_scale(cfg)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        validate_recipe(out / "recipe.json", dict(schedule=schedule, band_tv_scales=band_scales,
                        tv_alpha_x=1., tv_alpha_z=.25, tv_base_weight=imaging.TV_WEIGHT,
                        initial_vp_sha256=hashlib.sha256(vp.tobytes()).hexdigest(),
                        data_sha256=cfg["data_sha256"], depth_scale=scale.ravel().tolist(),
                        late_gain=qc["late_gain"], lr_start=8., lr_end=4., forward_illumination=True,
                        checkpoint_segments=checkpoint_segments, scheduler="global cosine, fresh Adam per band"))
    dist_barrier()
    shot_indices = shot_shard(len(data["source_x"]), rank, world_size)
    local_data = shard_data(data, shot_indices)
    total = 0
    budget = sum(updates for _, updates in schedule)
    seconds = 0.
    for high, updates in schedule:
        # 频段切换只继承物理 Vp，Adam 动量重新初始化，学习率仍沿同一余弦轨迹。
        band = out / f"band_{high}"
        if rank == 0:
            band.mkdir(exist_ok=True)
        dist_barrier()
        survey = imaging.make_survey(local_data, cfg, data[f"wavelet_{high}"])
        model = ScaledGrid(vp, data["rho"], cfg, scale, device)
        broadcast_model_state(model)
        observation = imaging.SeismicData(survey)
        observation.data = {"p": data[f"p_{high}"][shot_indices]}
        optimizer = torch.optim.Adam(model.parameters(), lr=8.)
        optimizer.register_step_post_hook(model.after_update)

        def lr_multiplier(step, offset=total):
            return (6. + 2. * math.cos(math.pi * (offset + step) / budget)) / 8.

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
        loss = LateWeightedL2(cfg["dt_s"], gain)
        # 各卡按 1/world_size 计入 TV，经 DistributedScaledFWI 求和后与单卡完全等价。
        fwi = DistributedScaledFWI(propagator=make_fast_propagator(model, survey, device, cfg), model=model,
                                   optimizer=optimizer, scheduler=scheduler, loss_fn=loss, obs_data=observation,
                                   gradient_processor=imaging.GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=True),
                                   regularization_fn=ScaledTV(band_scales[str(high)] / world_size),
                                   regularization_weights_x=[1., 0.], regularization_weights_z=[.25, 0.],
                                   waveform_normalize=False, cache_result=True, cache_result_epoch=1)
        vp, losses, elapsed = distributed_iterate(fwi, optimizer, scheduler, band, updates, total, device, checkpoint_segments)
        total += len(losses)
        seconds += elapsed
        if rank == 0:
            small.save_json(band / "metrics.json", model_metrics(vp, data, cfg))
        dist_barrier()
        del fwi, model, scheduler, optimizer
    pressure = predict(vp, data, cfg, data[f"wavelet_{FULL_BAND}"], device, checkpoint_segments=checkpoint_segments)
    if rank == 0:
        metrics = model_metrics(vp, data, cfg)
        metrics.update(initial=initial, updates=total, wall_seconds=seconds,
                       device=f"{world_size}xGPU" if world_size > 1 else device, world_size=world_size,
                       pressure_relative_rms=small.rms(pressure - full_obs) / small.rms(full_obs))
        small.save_npz(out / "final.npz", vp=vp, p_syn=pressure)
        small.save_json(out / "metrics.json", metrics)
    dist_barrier()


def report(root):
    """生成速度图、中心剖面、分段误差历史及统一频带的模型和压力指标表。"""
    data, cfg = load_data(root)
    qc = json.loads((root / "fast_qc" / "summary.json").read_text())
    if qc["data_sha256"] != cfg["data_sha256"]:
        raise RuntimeError("体检与当前数据指纹不符")
    truth = data["vp_true"]
    initial = model_metrics(data["vp_init"], data, cfg)
    full_obs = data[f"p_{FULL_BAND}"]
    initial.update(arrivals=qc["initial_arrivals"],
                   pressure_relative_rms=small.rms(data[f"p_init_{FULL_BAND}"] - full_obs) / small.rms(full_obs))
    paths = [root / "stage1" / case for case in STAGE1_CASES] + [root / "stage2"]
    summary = dict(config=cfg, fast_qc=qc, initial=initial, runs={})
    cases = [("True Vp", truth), ("Initial", data["vp_init"])]
    for path in paths:
        if not (path / "metrics.json").is_file():
            continue
        with np.load(path / "final.npz") as archive:
            cases.append((path.name, archive["vp"]))
        summary["runs"][path.name] = json.loads((path / "metrics.json").read_text())
    small.save_json(root / "summary.json", summary)
    mode = "Smoke" if cfg["smoke"] else "Reference"
    lines = [f"# Marmousi-2 · {mode} · {cfg['shots']} shots × {cfg['receivers']} receivers", "",
             "Vp RMSE is in m/s. Pressure residual uses all offsets in the widest band (1.5–5 Hz).", "",
             "| Run | Region | Vp RMSE | Relative L2 | SSIM | SNR (dB) | Shallow RMSE | Middle RMSE | Deep RMSE | Pressure relative RMS |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    results = [("Initial", initial)] + list(summary["runs"].items())
    for name, result in results:
        for region in ("full", "center"):
            m = result[region]
            snr = "∞" if m["snr_db"] is None else f"{m['snr_db']:.2f}"
            pressure = f"{result['pressure_relative_rms']:.5f}" if region == "full" else "—"
            lines.append(f"| {name} | {region} | {m['rmse_m_s']:.1f} | {m['relative_l2']:.5f} | "
                         f"{m['ssim']:.4f} | {snr} | {m['shallow_rmse_m_s']:.1f} | "
                         f"{m['middle_rmse_m_s']:.1f} | {m['deep_rmse_m_s']:.1f} | {pressure} |")
    lines.extend(["", "Long-offset onset and cross-correlation QC in the Stage 1 band", "",
                  "| Run | Matched / total | ≥ half cycle / matched | Median absolute lag (ms) | Unresolved |",
                  "|---|---:|---:|---:|---:|"])
    for name, result in results:
        if "arrivals" not in result:
            continue
        a = result["arrivals"]
        lag = a["median_abs_lag_ms"]
        lag_text = "—" if lag is None else f"{lag:.1f}"
        lines.append(f"| {name} | {a['matched_traces']} / {a['traces']} | "
                     f"{a['beyond_half_cycle_traces']} / {a['matched_traces']} | "
                     f"{lag_text} | {a['unresolved_fraction']:.2%} |")
    (root / "metrics_table.md").write_text("\n".join(lines) + "\n")
    plt = small.plt
    fig, axes = plt.subplots(2, len(cases), figsize=(3.2 * len(cases), 4.8), layout="constrained")
    dx, dz = cfg["dx_m"], cfg["dz_m"]
    x, z = data["x_m"], data["z_m"]
    extent = (x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2)
    limit = max(float(np.abs(vp - truth).max()) for _, vp in cases)
    for i, (label, vp) in enumerate(cases):
        model_image = axes[0, i].imshow(vp, extent=extent, vmin=cfg["vp_bound_m_s"][0],
                                        vmax=cfg["vp_bound_m_s"][1], cmap="viridis", aspect="auto")
        error_image = axes[1, i].imshow(vp - truth, extent=extent, vmin=-limit, vmax=limit,
                                         cmap="RdBu_r", aspect="auto")
        axes[0, i].set_title(label)
        for axis in axes[:, i]:
            for edge in cfg["center_x_m"]:
                axis.axvline(edge, color="black", linestyle=":", linewidth=.5)
        axes[1, i].set_xlabel("Distance (m)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Depth (m)")
    fig.colorbar(model_image, ax=axes[0].tolist(), label="Vp (m/s)")
    fig.colorbar(error_image, ax=axes[1].tolist(), label="Vp residual (m/s)")
    fig.savefig(root / "velocity_comparison.png", dpi=180)
    plt.close(fig)

    lo, hi = cfg["center_x_m"]
    center = (x >= lo) & (x < hi)
    fig, axis = plt.subplots(figsize=(6., 6.), layout="constrained")
    for label, vp in cases:
        axis.plot(np.median(vp[:, center], axis=1), z, label=label)
    axis.invert_yaxis()
    axis.set(xlabel="Center median Vp (m/s)", ylabel="Depth (m)")
    axis.legend()
    fig.savefig(root / "center_profiles.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12., 4.), layout="constrained")
    depth_rows = np.array_split(np.arange(cfg["nz"]), 3)
    for path in paths:
        bands = [path] if path.name != "stage2" else [path / f"band_{high}" for high, _ in cfg["stage2_schedule"]]
        histories = [band / "history.npz" for band in bands]
        if not all(history.exists() for history in histories):
            continue
        updates, residuals = [], []
        for history in histories:
            with np.load(history) as archive:
                error = archive["vp_m_s"][:, :, center] - truth[:, center]
                updates.extend(archive["update"])
                residuals.append(error)
        error = np.concatenate(residuals)
        for axis, rows in zip(axes, depth_rows):
            rmse = np.sqrt(np.mean(error[:, rows] ** 2, axis=(1, 2)))
            axis.plot(updates, rmse, marker=".", label=path.name)
    for axis, rows in zip(axes, depth_rows):
        axis.set(xlabel="Update within stage", ylabel="Center Vp RMSE (m/s)",
                 title=f"{z[rows[0]]:.0f}–{z[rows[-1]]:.0f} m")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels)
    fig.savefig(root / "depth_rmse_history.png", dpi=180)
    plt.close(fig)


def main():
    """解析独立实验入口，支持单卡及 torchrun 双卡按炮并行。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fast-qc", "stage1", "stage2", "report"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case", choices=STAGE1_CASES, default="dip_ws_duot")
    parser.add_argument("--smoke", action="store_true", help="使用 6 炮 × 32 道及每频段 1 次更新")
    parser.add_argument("--checkpoint-segments", type=int, default=0,
                        help="时间分段重算数；0 表示不重算（显存充足时最快），显存紧时可设为 4 或 24")
    args = parser.parse_args()
    rank, world_size, device = init_distributed(args.device)
    try:
        root = (args.out or (ROOT / "smoke" if args.smoke else ROOT)).resolve()
        data_root = imaging.DATA_ROOT.resolve()
        if root == data_root or (data_root in root.parents and root.relative_to(data_root).parts[0] != ROOT.name):
            parser.error("Marmousi-2 输出目录须与原有实验分开")
        if args.stage != "prepare":
            config_path = root / "config.json"
            if not config_path.is_file():
                parser.error(f"请先对同一输出目录运行 prepare，{root}")
            cfg = json.loads(config_path.read_text())
            if cfg["smoke"] != args.smoke:
                parser.error("输出目录的数据模式与 --smoke 不符")
        if args.stage in ("stage1", "stage2", "report") and not (root / "fast_qc" / "summary.json").is_file():
            parser.error(f"请先对同一输出目录运行 fast-qc，{root}")
        lock_dir = root
        if args.stage == "stage1":
            lock_dir = root / "stage1" / args.case
        elif args.stage == "stage2":
            lock_dir = root / "stage2"
        lock_file = None
        if rank == 0:
            lock_dir.mkdir(parents=True, exist_ok=True)
            lock_file = (lock_dir / ".run.lock").open("a")
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        dist_barrier()
        try:
            if args.stage == "prepare":
                if world_size > 1:
                    raise RuntimeError("prepare 请用单卡运行，或通过 torchrun 运行 stage1 / stage2")
                prepare(root, device, args.smoke)
            elif args.stage == "fast-qc":
                if rank == 0:
                    fast_qc(root, device)
                dist_barrier()
            elif args.stage == "stage1":
                run_stage1(root, args.case, device, checkpoint_segments=args.checkpoint_segments)
            elif args.stage == "stage2":
                run_stage2(root, device, checkpoint_segments=args.checkpoint_segments)
            else:
                if rank == 0:
                    report(root)
                dist_barrier()
        finally:
            dist_barrier()
            if lock_file is not None:
                lock_file.close()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
