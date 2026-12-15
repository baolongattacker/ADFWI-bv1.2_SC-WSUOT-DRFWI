"""V4 的模型、散射场与优化共享实现。模型为 [z,x]，炮集为 [炮,时间,道]。"""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np
import scipy
from scipy.fft import dctn
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import butter, sosfiltfilt
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
FROZEN = ROOT / "frozen"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT.parent))

from workflow._step_guard import PhysicalStepGuard, StepRejected

CONFIG_PATH = ROOT / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
V2 = (ROOT / CONFIG["v2_directory"]).resolve()
V3 = ROOT.parent / "a100_misfit_v3"
ARMS = CONFIG["arm_sources"]
STAGES = CONFIG["stages"]
OPT = CONFIG["optimization"]
DX = CONFIG["spacing_m"]
DT = CONFIG["dt_s"]
NT = CONFIG["nt"]
BOUNDS = CONFIG["vp_bounds_m_s"]
PML = CONFIG["pml"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, write, mode="wb"):
    """同目录临时文件写完后替换，读者只看到完整的产物。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_json(path, values):
    payload = (json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(payload))


def write_manifest(path, manifest):
    """原子写入 UTF-8 清单，返回实际落盘字节的 SHA256。"""
    save_json(path, manifest)
    return sha(path)


def save_npz(path, **values):
    atomic_write(path, lambda f: np.savez(f, **values))


def read_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return dict(values)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_path(path):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    return path


def source_paths():
    """返回只读的几何、母模型和经归档验证的三臂起点路径。"""
    manifest = V2 / "frozen/manifest.json"
    archived = read_json(manifest)
    model = REPO / "ADFWI/model/model_geometry"
    paths = {
        "coarse_manifest": manifest,
        "coarse_model": V2 / "frozen" / archived["model_file"],
        "coarse_wavelet": V2 / "frozen" / archived["wavelet_file"],
        "vp": model / "vp_00221_00601_12.5m.bin",
        "rho": model / "rho_00221_00601_12.5m.bin",
    }
    for arm, base in ARMS.items():
        paths[arm] = V2 / "results" / base / "vp_final.npy"
        paths[arm + "_summary"] = paths[arm].with_name("summary.json")
    return paths


def file_hashes(paths):
    return {str(path.relative_to(REPO)): sha(path) for path in sorted(paths)}


def execution_files():
    return [CONFIG_PATH, *(ROOT.glob("*.py")), ROOT / "launch.sh",
            ROOT.parent / "workflow/_step_guard.py",
            REPO / "ADFWI/propagator/acoustic_split_pml.py",
            REPO / "ADFWI/propagator/acoustic_propagator.py",
            REPO / "ADFWI/model/acoustic_model.py"]


def provenance(paths):
    archived = read_json(paths["coarse_manifest"])["runtime"]["code_sha256"]
    audit = [V2 / name for name in ("config.json", "common.py", "run_v2.py")]
    audit += [V3 / name for name in ("common.py", "run_v3.py", "diagnose_v3.py", "compare_v3.py", "TEST_REPORT.md")]
    return dict(
        repo_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        inputs=file_hashes(set(paths.values()) | set(audit)),
        execution=file_hashes(execution_files()),
        v2_historical_code_differences={
            name: dict(archived=digest, current=sha(REPO / name))
            for name, digest in archived.items() if sha(REPO / name) != digest
        },
        v2_common_review="V3 TEST_REPORT.md records an end-of-file blank line difference and identical Python AST.",
    )


def init_device():
    """初始化单卡 FP32，确认逻辑 CUDA 设备绑定到指定物理 UUID。"""
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid or torch.cuda.device_count() != 1:
        raise RuntimeError("请通过 CUDA_VISIBLE_DEVICES 指定单个物理 GPU UUID")
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    props = torch.cuda.get_device_properties(0)
    return torch.device("cuda:0"), dict(
        gpu_uuid=uuid, gpu=props.name, total_bytes=props.total_memory,
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        torch=torch.__version__, cuda=torch.version.cuda, tf32=False,
        seed=CONFIG["seed"], host=os.uname().nodename,
    )


def water_mask(vp, rho):
    """返回与顶部水体连通的各列水节点，Vp 单位 m/s，密度 kg/m³。"""
    if np.any(vp[0] != vp[0, 0]) or np.any(rho[0] != rho[0, 0]):
        raise ValueError("模型顶部行与均匀水体不一致")
    mask = np.logical_and.accumulate((vp == vp[0, 0]) & (rho == rho[0, 0]), axis=0)
    if mask.all(axis=0).any():
        raise ValueError("水层覆盖了整列，缺少沉积端延拓值")
    return mask


def prolong_velocity(vp, coarse_water, true_fine, fine_water, coarse_zx, fine_zx):
    """在物理坐标 z/x（m）上延拓沉积端、双线性插值和投影，输出 FP32 m/s。"""
    columns = np.arange(vp.shape[1])
    first_coarse = coarse_water.sum(axis=0)
    extended = np.where(coarse_water, vp[first_coarse, columns][None, :], vp)
    fine_z, fine_x = np.meshgrid(*fine_zx, indexing="ij")
    points = np.stack((fine_z, fine_x), axis=-1)
    fine = RegularGridInterpolator(coarse_zx, extended, bounds_error=True)(points)
    np.clip(fine, *BOUNDS, out=fine)
    fine = fine.astype(np.float32)
    fine[fine_water] = true_fine[fine_water]
    return fine


def load_models(paths):
    """核验 V2 输入来源及采集坐标，构造冻结的物理网格与起点。"""
    coarse = read_npz(paths["coarse_model"])
    old = read_json(paths["coarse_manifest"])
    shape = tuple(CONFIG["shape_zx"])
    vp_true, rho = (
        np.fromfile(paths[key], dtype="<f4").reshape(shape, order="F").copy()
        for key in ("vp", "rho")
    )
    if not np.isfinite(vp_true).all() or not np.isfinite(rho).all() or rho.min() <= 0:
        raise ValueError("原生网格存在非有限值或非正密度")
    if vp_true.min() < BOUNDS[0] or vp_true.max() > BOUNDS[1]:
        raise ValueError("原生 Vp 超过 V4 速度界")
    for label, array, key in (("vp", vp_true, "vp_true"), ("rho", rho, "rho")):
        if sha(paths[label]) != old["model_sources"][label]["sha256"] or not np.array_equal(array[::2, ::2], coarse[key]):
            raise ValueError(f"{label} 原生模型与 V2 来源或下采样结果不一致")
    z, x = [np.arange(size, dtype=np.float64) * DX for size in shape]
    water = water_mask(vp_true, rho)
    coarse_water = water_mask(coarse["vp_true"], coarse["rho"])
    first = water.sum(axis=0)
    first_coarse = coarse_water.sum(axis=0)
    if not np.all(first == first[0]) or not np.array_equal(water[::2, ::2], coarse_water):
        raise ValueError("冻结水掩码与当前矩形沉积域或 V2 不一致")
    rows = np.arange(shape[1])
    fields = dict(vp_true=vp_true, rho=rho, water=water, z_m=z, x_m=x)
    report = dict(water_rows=int(first[0]), coarse_water_rows=int(first_coarse[0]),
                  last_water_sample_m=[float(z[first.min()-1]), float(z[first.max()-1])],
                  first_sediment_sample_m=[float(z[first.min()]), float(z[first.max()])],
                  coarse_first_sediment_m=float(coarse["z_m"][first_coarse[0]]),
                  vp_true_range_m_s=[float(vp_true.min()), float(vp_true.max())],
                  rho_range_kg_m3=[float(rho.min()), float(rho.max())], starts={})
    for arm in (*ARMS, "init_linear_fine"):
        if arm == "init_linear_fine":
            vp = coarse["vp_init"]
        else:
            vp = np.load(paths[arm], allow_pickle=False)
            if read_json(paths[arm + "_summary"])["history"][-1]["step"] != 120:
                raise ValueError(f"{arm} 的 V2 终模不是第 120 步")
        if (vp.shape != coarse_water.shape or not np.isfinite(vp).all()
                or vp.min() < BOUNDS[0] or vp.max() > BOUNDS[1]
                or not np.array_equal(vp[coarse_water], coarse["vp_true"][coarse_water])):
            raise ValueError(f"{arm} 的粗网格起点无效")
        coarse_axes = coarse["z_m"], coarse["x_m"]
        fine = prolong_velocity(vp, coarse_water, vp_true, water, coarse_axes, (z, x))
        expected = np.interp(x, coarse["x_m"], vp[first_coarse, np.arange(vp.shape[1])]).astype(np.float32)
        if (not np.isfinite(fine).all() or fine.min() < BOUNDS[0] or fine.max() > BOUNDS[1]
                or not np.array_equal(fine[water], vp_true[water])
                or not np.array_equal(fine[first, rows], expected)):
            raise ValueError(f"{arm} 的沉积端延拓或水层投影失败")
        direct = RegularGridInterpolator(coarse_axes, vp, bounds_error=True)(np.column_stack((z[first], x)))
        delta = fine[first, rows].astype(np.float64) - direct
        error = fine[first, rows].astype(np.float64) - vp_true[first, rows]
        report["starts"][arm] = dict(
            water_max_difference_m_s=0.0, sediment_interface_difference_min_max_m_s=[float(delta.min()), float(delta.max())],
            first_sediment_rmse_m_s=rms(error), first_sediment_bias_m_s=float(error.mean()),
            inherited_first_sediment_below_water=int(np.count_nonzero(expected < vp_true[0, 0])),
            **model_metrics(fine, fields, spectrum=True),
        )
        fields[arm] = fine

    geometry = ("source_x_train", "source_x_holdout", "source_x", "source_z", "receiver_x", "receiver_z")
    shifts = {}
    for key in geometry:
        old_index = coarse[key]
        if not np.array_equal(old_index, old["acquisition"][key]):
            raise ValueError(f"V2 冻结几何与清单不一致: {key}")
        axis = "z_m" if key.endswith("_z") else "x_m"
        physical = coarse[axis][old_index]
        new_index = np.rint(physical / DX).astype(np.int64)
        shifts[key] = float(np.max(np.abs(fields[axis][new_index] - physical)))
        fields[key] = new_index
    train_x, holdout_x, receiver_x = (fields[k] for k in ("source_x_train", "source_x_holdout", "receiver_x"))
    if (max(shifts.values()) != 0 or (len(train_x), len(holdout_x), len(receiver_x)) != (24, 4, 151)
            or np.intersect1d(train_x, holdout_x).size
            or not np.array_equal(fields["source_x"], np.r_[train_x, holdout_x])
            or not np.all(z[fields["source_z"]] == 25) or not np.all(z[fields["receiver_z"]] == 25)):
        raise ValueError("炮检物理坐标、序号或训练留出划分无效")
    return fields, report, dict(max_error_m=max(shifts.values()), by_array_m=shifts,
                                ntrain=len(train_x), nholdout=len(holdout_x), nreceiver=len(receiver_x))


def time_axis():
    return np.arange(NT, dtype=np.float64) * DT


def start_taper(times, length):
    return 0.5 * (1 - np.cos(np.pi * np.clip(times / length, 0, 1)))


def record_taper():
    return start_taper(time_axis()[::-1], CONFIG["wavelet"]["record_taper_s"]).astype(np.float32)


def ricker():
    wavelet = CONFIG["wavelet"]
    q = (np.pi * wavelet["ricker_hz"] * (time_axis() - wavelet["delay_s"])) ** 2
    return (1 - 2 * q) * np.exp(-q)


def bandpass(values, band, axis):
    """用同一双向 SOS 滤波器处理源或炮集，时间轴两端补零再裁回。"""
    wavelet = CONFIG["wavelet"]
    padding = round(wavelet["padding_s"] / DT)
    widths = [(0, 0)] * values.ndim
    widths[axis] = (padding, padding)
    fitted = butter(wavelet["order"], band, btype="bandpass", fs=1 / DT, output="sos")
    filtered = sosfiltfilt(fitted, np.pad(values, widths), axis=axis)
    selection = [slice(None)] * values.ndim
    selection[axis] = slice(padding, padding + values.shape[axis])
    return filtered[tuple(selection)].astype(np.float32)


def source_wavelets(master):
    """生成实际注入的 FP32 子波以及频谱和时间支持诊断。"""
    nfft = 32768
    freq = np.fft.rfftfreq(nfft, DT)
    a = start_taper(time_axis(), CONFIG["wavelet"]["source_taper_s"])
    waves, reports = {}, {}
    for stage in STAGES:
        original = bandpass(master, stage["band_hz"], axis=0)
        wave = (a * original).astype(np.float32)
        power = np.abs(np.fft.rfft(wave, nfft)) ** 2
        cumulative = power.cumsum() / power.sum()
        peak, f95, f99 = freq[[power.argmax(), cumulative.searchsorted(.95), cumulative.searchsorted(.99)]]
        amp = float(np.abs(wave).max())
        early = time_axis() <= CONFIG["wavelet"]["source_taper_s"]
        reports[stage["file"]] = dict(
            f_peak_hz=float(peak), f95_hz=float(f95), f99_hz=float(f99), ppw=float(BOUNDS[0] / (DX * f99)),
            peak_amplitude=amp, first_over_peak=float(abs(wave[0]) / amp),
            untapered_first_over_peak=float(abs(original[0]) / np.abs(original).max()),
            early_max_over_peak=float(np.abs(wave[early]).max() / amp),
            early_energy_fraction=float(np.linalg.norm(wave[early]) ** 2 / np.linalg.norm(wave) ** 2),
            taper_change_relative_l2=relative_l2(wave, original),
        )
        waves[stage["file"]] = wave
    return waves, reports


def make_operator(models, vp, pulse, cells, device, *, trainable=False, spacing=DX, dt=DT):
    """构造固定密度的 ADFWI 压力传播器。坐标为格索引，dt 为秒。"""
    from ADFWI.model import AcousticModel
    from ADFWI.propagator import AcousticPropagator
    from ADFWI.survey import Receiver, Source, Survey

    nz, nx = vp.shape
    source = Source(len(pulse), dt, CONFIG["wavelet"]["ricker_hz"])
    source.add_sources(models["source_x"], models["source_z"], pulse, "mt", np.eye(3))
    receiver = Receiver(len(pulse), dt)
    receiver.add_receivers(models["receiver_x"], models["receiver_z"], "pr")
    model = AcousticModel(0, 0, nx, nz, spacing, spacing, vp, models["rho"],
                          vp_grad=trainable, rho_grad=False, auto_update_rho=False, auto_update_vp=False,
                          free_surface=False, abc_type="split_pml", nabc=cells, device=device)
    operator = AcousticPropagator(model, Survey(source, receiver), device=device)
    operator.boundary_condition(vmax=PML["reference_speed_m_s"])
    operator.record_velocity = False
    return operator


def shot_batches(indices, batch_size):
    if batch_size < 1:
        raise ValueError("微批炮数必须为正")
    for first in range(0, len(indices), batch_size):
        yield indices[first:first + batch_size]


@torch.no_grad()
def pressure(operator, indices, batch_size):
    """分批返回有限的 CPU FP32 压力，按原始炮 ID 顺序拼接。"""
    parts = []
    for part in shot_batches(indices, batch_size):
        result = operator.forward(shot_index=part, checkpoint_segments=0)["p"]
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("正演压力存在 NaN/Inf")
        parts.append(result.cpu().numpy())
    return np.concatenate(parts)


def observation_peak(obs):
    peak = obs.abs().amax(dim=1, keepdim=True)
    return torch.where(peak > 0, peak, 1.0)


def peak_l2(syn, obs, peak, dt=DT):
    return 0.5 * dt * ((syn - obs) / peak).square().sum()


def training_loss(operator, obs, direct, peak, taper, indices, batch_size, checkpoint_segments, *, backward):
    """累加 V2 同定义的炮集平方和，训练时逐微批反传并释放各计算图。"""
    vp = operator.model.vp
    if backward:
        vp.grad = None
    total = 0.0
    with torch.set_grad_enabled(backward):
        for part in shot_batches(indices, batch_size):
            select = torch.as_tensor(part, device=vp.device)
            p = operator.forward(shot_index=part, checkpoint_segments=checkpoint_segments if backward else 0)["p"]
            syn = (p - direct.index_select(0, select)) * taper
            loss = peak_l2(syn, obs.index_select(0, select), peak.index_select(0, select))
            value = float(loss.detach())
            if not math.isfinite(value):
                if backward:
                    raise FloatingPointError("训练梯度的前向损失非有限")
                return value
            if backward:
                loss.backward()
            total += value
    return total


def smooth_gradient(grad, water_rows, sigma_zx):
    """对完整梯度的沉积矩形区反射平滑，格数为尺度，补回零水层梯度。"""
    field = grad[None, None, water_rows:, :]
    for axis, sigma in ((-1, sigma_zx[1]), (-2, sigma_zx[0])):
        radius = math.ceil(4 * sigma)
        offsets = torch.arange(-radius, radius + 1, device=grad.device, dtype=grad.dtype)
        weight = torch.exp(-0.5 * (offsets / sigma).square())
        weight = weight / weight.sum()
        if axis == -1:
            field = F.conv2d(F.pad(field, (radius, radius, 0, 0), mode="reflect"), weight.view(1, 1, 1, -1))
        else:
            field = F.conv2d(F.pad(field, (0, 0, radius, radius), mode="reflect"), weight.view(1, 1, -1, 1))
    return F.pad(field[0, 0], (0, 0, water_rows, 0))


def make_guard(masks, device):
    options = dict(OPT["guard"])
    max_rms = options.pop("max_rms")
    options.pop("max_loss_multiple")
    sediment = torch.as_tensor(masks["sediment"], device=device)
    regions = {key: torch.as_tensor(mask, device=device) for key, mask in masks.items() if key != "sediment"}
    guard = PhysicalStepGuard(sediment, regions, BOUNDS, max_rms=min(20, max_rms), **options)
    guard.max_rms = max_rms
    return guard


@torch.no_grad()
def project(vp, truth, water):
    """保留异常供护栏识别；正常时限制 m/s 范围并逐点冻结水层。"""
    if bool(torch.isfinite(vp).all()):
        vp.clamp_(*BOUNDS)
        vp[water] = truth[water]


def make_adam(vp, lr, eps):
    return torch.optim.Adam([vp], lr=lr, eps=eps, betas=tuple(OPT["betas"]))


def make_scheduler(adam, steps):
    floor = OPT["eta_min_fraction"]
    return torch.optim.lr_scheduler.LambdaLR(adam, lambda step: floor + (1 - floor) * (1 + math.cos(
        math.pi * min(step, steps) / steps)) / 2)


@torch.no_grad()
def calibrate(vp, truth, water, guard, target):
    """用真实 FP32 Adam 和投影搜首步速度更新 RMS，所有标定试探均恢复。"""
    gradient = vp.grad
    if gradient is None or not bool(torch.isfinite(gradient).all()):
        raise FloatingPointError("首步标定缺少有限梯度")
    grad_rms = float(gradient[guard.sediment].double().square().mean().sqrt())
    if not grad_rms > 0:
        raise ValueError("首步标定的沉积梯度 RMS 为零")
    epsilon = max(OPT["adam_eps"], OPT["eps_rms_factor"] * grad_rms)
    adam = make_adam(vp, 1, epsilon)
    old = vp.detach().clone()
    state = deepcopy(adam.state_dict())

    def trial(lr):
        vp.copy_(old)
        adam.load_state_dict(deepcopy(state))
        adam.param_groups[0]["lr"] = lr
        adam.step()
        project(vp, truth, water)
        return guard.inspect(old, vp)

    try:
        low, high = 0.0, float(target)
        for _ in range(32):
            row = trial(high)
            if row.get("rms_m_s", -1) >= target:
                break
            if "nonfinite_velocity" in row["reasons"]:
                raise FloatingPointError("首步标定产生非有限速度")
            low, high = high, 2 * high
        else:
            raise RuntimeError("首步标定找不到包含目标的区间")
        for _ in range(40):
            lr = (low + high) / 2
            row = trial(lr)
            error = row["rms_m_s"] - target
            if abs(error) <= min(1e-4, OPT["first_rms_rel_tol"] * target):
                if row["reasons"]:
                    raise RuntimeError(f"标定的首步违背速度护栏: {row}")
                return dict(lr=lr, eps=epsilon, gradient_rms=grad_rms, target_rms_m_s=target,
                            measured_rms_m_s=row["rms_m_s"])
            if error < 0:
                low = lr
            else:
                high = lr
        raise RuntimeError("首步标定未达到 RMS 容差")
    finally:
        vp.copy_(old)
        adam.load_state_dict(state)


@torch.no_grad()
def guarded_update(vp, truth, water, adam, scheduler, guard, previous_loss, evaluate, *, first_target=None, first_backoff=False):
    """从同一事务快照试探候选，接受后仅推进一次名义调度。"""
    if not math.isfinite(previous_loss) or previous_loss <= 0:
        raise ValueError("护栏需要正且有限的步前损失")
    if vp.grad is None or not bool(torch.isfinite(vp.grad).all()):
        raise FloatingPointError("更新梯度不存在或非有限")
    previous = vp.detach().clone()
    gradient = vp.grad.detach().clone()
    adam_state = deepcopy(adam.state_dict())
    schedule_state = deepcopy(scheduler.state_dict())
    nominal = adam.param_groups[0]["lr"]

    def restore():
        vp.copy_(previous)
        vp.grad = gradient.clone()
        adam.load_state_dict(deepcopy(adam_state))
        scheduler.load_state_dict(deepcopy(schedule_state))

    first_step = first_target is not None
    loss_limit = previous_loss if first_step else OPT["guard"]["max_loss_multiple"] * previous_loss
    attempts = []
    try:
        retries = 0 if first_step and not first_backoff else guard.max_retries
        for retry in range(retries + 1):
            if retry:
                restore()
            lr = nominal * guard.backoff ** retry
            adam.param_groups[0]["lr"] = lr
            adam.step()
            project(vp, truth, water)
            row = guard.inspect(previous, vp)
            row.update(retry=retry, lr=lr, nominal_lr=nominal, objective_candidate=None)
            if first_step and "rms_m_s" in row:
                actual = row["rms_m_s"]
                if actual <= 0 or (retry == 0 and abs(actual - first_target) > OPT["first_rms_rel_tol"] * first_target):
                    row["reasons"].append("first_update_rms")
            if not row["reasons"]:
                loss = float(evaluate())
                row["objective_candidate"] = loss if math.isfinite(loss) else None
                if not math.isfinite(loss) or loss >= loss_limit:
                    row["reasons"].append("objective")
            attempts.append(row)
            if not row["reasons"]:
                if first_step:
                    # 首步回退后，以实际接受学习率为本阶段余弦预算的起点。
                    adam.param_groups[0]["initial_lr"] = lr
                    scheduler.base_lrs[0] = lr
                    row["accepted_stage_base_lr"] = lr
                scheduler.step()
                return (vp - previous).detach().clone(), attempts
    except BaseException:
        restore()
        raise
    restore()
    raise StepRejected(attempts)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def regional_masks(models):
    z, x = models["z_m"][:, None], models["x_m"][None, :]
    sediment = ~models["water"]
    deep = sediment & (z >= 2000) & (z <= 2750)
    return dict(sediment=sediment, deep=deep,
                core=sediment & (z >= 475) & (z <= 2000) & (x >= 1500) & (x <= 6000),
                deep_left=deep & (x < 1500), deep_right=deep & (x > 6000),
                deep_corners=deep & ((x < 1500) | (x > 6000)))


def model_metrics(vp, models, spectrum=False, masks=None):
    """在统一沉积掩码上计算 m/s 指标，DCT 频带能量与整体误差满足 Parseval。"""
    err = vp.astype(np.float64) - models["vp_true"]
    masks = regional_masks(models) if masks is None else masks
    results = dict(regions={key: dict(rmse_m_s=rms(err[mask]), bias_m_s=float(err[mask].mean()),
                                      nodes=int(mask.sum()))
                             for key, mask in masks.items() if mask.any()})
    if spectrum:
        mask = masks["sediment"]
        rows = np.flatnonzero(mask.all(axis=1))
        if rows.size == 0 or mask.sum() != rows.size * err.shape[1] or np.any(np.diff(rows) != 1):
            raise ValueError("波数分解要求连续矩形沉积域")
        rectangle = err[rows]
        spectrum2 = dctn(rectangle, norm="ortho") ** 2
        nz, nx = rectangle.shape
        k = np.hypot(np.arange(nz)[:, None] / (2 * nz * DX), np.arange(nx)[None, :] / (2 * nx * DX))
        edges = [0, 1/800, 1/400, 1/200, 1/100, 1/50, np.inf]
        labels = [">800", "400–800", "200–400", "100–200", "50–100", "<50"]
        energies = [float(spectrum2[(k >= lo) & (k < hi)].sum() / rectangle.size)
                    for lo, hi in zip(edges, edges[1:])]
        expected = results["regions"]["sediment"]["rmse_m_s"] ** 2
        if not np.isclose(sum(energies), expected, rtol=1e-12, atol=1e-12):
            raise RuntimeError("DCT 波数分带能量与沉积模型误差不闭合")
        results.update(wavelength_rmse_m_s=dict(zip(labels, map(math.sqrt, energies))),
                       parseval_difference_m2_s2=sum(energies) - expected)
    return results


def relative_l2(candidate, reference):
    reference = np.asarray(reference, dtype=np.float64)
    denominator = np.linalg.norm(reference)
    if not denominator > 0 or not np.isfinite(denominator):
        raise ValueError("参考场能量为零或非有限")
    result = np.linalg.norm(np.asarray(candidate, dtype=np.float64) - reference) / denominator
    if not np.isfinite(result):
        raise FloatingPointError("相对 L2 非有限")
    return float(result)


def offset_m(models):
    return DX * np.abs(models["source_x"][:, None] - models["receiver_x"][None, :])


def load_band(stage):
    return read_npz(FROZEN / "bands" / (stage["file"] + ".npz"))


def validated_manifest(*, cuda_runtime=None):
    """核验数据、代码和通过报告属于同一冻结运行，正式入口及烟测共用。"""
    path = FROZEN / "manifest.json"
    manifest = read_json(path)
    qc = read_json(FROZEN / "qc_report.json")
    probe = read_json(FROZEN / "benchmark_probe.json")
    fingerprint = sha(path)
    if (not qc["passed"] or not probe["passed"]
            or qc["manifest_sha256"] != fingerprint or probe["manifest_sha256"] != fingerprint
            or manifest["execution"] != file_hashes(execution_files())):
        raise ValueError("冻结数据/源码、数值门禁和 GPU 探测结果不匹配")
    for name, digest in manifest["artifacts"].items():
        if sha(FROZEN / name) != digest:
            raise ValueError(f"冻结产物哈希不符: {name}")
    if cuda_runtime is not None and any(probe["runtime"][key] != cuda_runtime[key]
                                        for key in ("gpu", "total_bytes", "torch", "cuda", "tf32")):
        raise ValueError("当前 CUDA 环境与 GPU 吞吐探测不符")
    return manifest, fingerprint, probe["selected"]


def stage_cursor(completed, stages=STAGES):
    """从全局已接受步确定下一阶段号和阶段内已完成步；全部完成返回末端。"""
    for index, stage in enumerate(stages):
        if completed < stage["steps"]:
            return index, completed
        completed -= stage["steps"]
    if completed:
        raise ValueError("checkpoint 步数超过完整计划")
    return len(stages), 0
