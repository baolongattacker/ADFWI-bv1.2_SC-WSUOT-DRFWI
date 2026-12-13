"""匹配 V4 冻结输入的 Deepwave DW-S2 至 DW-S6 验证入口。"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata, util
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

import deepwave
import numpy as np
import torch

from backend import (
    REPO, AdfwiSplitPmlBackend, DeepwaveAcousticBackend, observation_peak, peak_l2,
    pressure_batches, training_loss,
)
from reference_sources import cnn_type, misfit_type
from test_backend_checks import derivative_check, record_taper, relative_error, run_checks, small_case


HERE = Path(__file__).resolve().parent
V4 = HERE.parent / "a100_multiscale_v4"
FROZEN = V4 / "frozen"
WIDTHS = (20, 30, 40, 64)
BATCHES = (24, 12, 8, 6, 4)
SEGMENTS = (None, 4, 8, 16, 32)
TEST_BANDS = ("band_8p5", "band_15")
PML_TARGET = 0.005
PML_LIMIT = 0.02
MEMORY_LIMIT = 0.75


def json_read(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path, values):
    """在同一文件系统内以 rename 原子更新本次报告。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(values, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def nvidia(uuid, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", uuid, query, "--format=csv,noheader,nounits"], text=True,
    ).strip()


def runtime_identity():
    return dict(host=socket.gethostname(), python=sys.version, torch=str(torch.__version__),
                cuda=torch.version.cuda, numpy=np.__version__, deepwave=metadata.version("deepwave"),
                deepwave_path=deepwave.__file__, repo_head=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip())


def memory_estimate(config, cells, shots, segments, mode="device", extra_step=True):
    """预估 Deepwave CUDA 波场预算；对齐 V4 的调用额外推进一个零源步。"""
    return deepwave.estimate_memory(
        "acoustic", config["shape_zx"], config["nt"] + int(extra_step), shots, torch.float32,
        accuracy=4, pml_width=cells, models_requiring_grad=["v"],
        model_gradient_sampling_interval=1, storage_mode=mode, storage_compression=False,
        device="cuda", n_segments=segments,
    )


def audit(config, manifest):
    """DW-S2 记录本地 API、物理映射、兼容性及 V4 显存下界。"""
    required = dict(acoustic=("sources", "receivers", "boundary", "backend", "checkpoint_segments"),
                    estimate_memory=("n_segments", "models_requiring_grad"),
                    suggest_discretisation=("max_freq", "dispersion_error"))
    signatures = {}
    for name, parameters in required.items():
        signature = inspect.signature(getattr(deepwave, name))
        if not set(parameters).issubset(signature.parameters):
            raise RuntimeError(f"Deepwave API {name} 与预期版本不同")
        signatures[name] = str(signature)
    frequency = {item: float(item) for item in ("8.5", "11", "15", "18")}
    frequency.update({name + "_f99": record["f99_hz"] for name, record in manifest["wavelets"].items()})
    vmin, vmax = config["vp_bounds_m_s"]
    grids = {}
    for name, fmax in frequency.items():
        suggestion = deepwave.suggest_discretisation(
            vmin, max_freq=fmax, ndim=2, accuracy=4, propagator="acoustic", max_vel=vmax,
            dispersion_error=0.01, min_points_per_wavelength=6,
        )
        grids[name] = dict(max_freq_hz=fmax, actual_ppw=vmin / (config["spacing_m"] * fmax),
                           **suggestion._asdict())
    memory = []
    for width, shots, segments in itertools.product((20, 40, 64), BATCHES, SEGMENTS):
        exact_nt = memory_estimate(config, width, shots, segments, extra_step=False)
        aligned = memory_estimate(config, width, shots, segments)
        memory.append(dict(pml_width=width, shots=shots, checkpoint_segments=segments,
                           nt_nominal=config["nt"], nt_engine=config["nt"] + 1,
                           nominal_nt_total_bytes=exact_nt["total_bytes_lower_bound"], **aligned))
    sources = [
        V4 / "config.json", V4 / "common.py", V4 / "prepare_v4.py",
        REPO / "ADFWI/propagator/acoustic_split_pml.py",
        REPO / "ADFWI/propagator/acoustic_propagator.py",
        REPO / "ADFWI/fwi/misfit/ws_duot.py", REPO / "ADFWI/dip/model/CNN.py",
        *sorted(HERE.glob("*.py")),
    ]
    inputs = {
        name: sha256(FROZEN / name) for name in (
            "models_and_geometry.npz", "bands/band_8p5.npz", "bands/band_15.npz",
            "manifest.json", "benchmark_probe.json",
        )
    }
    for name, digest in inputs.items():
        if name in manifest["artifacts"] and digest != manifest["artifacts"][name]:
            raise ValueError(f"V4 冻结输入 SHA256 不匹配：{name}")
    baseline = json_read(FROZEN / "benchmark_probe.json")
    if baseline["manifest_sha256"] != inputs["manifest.json"] or not baseline["passed"]:
        raise ValueError("V4 基准与冻结清单不匹配")
    return dict(runtime=runtime_identity(), seed=config["seed"], signatures=signatures,
                dependencies={name: util.find_spec(name) is not None for name in
                              ("numpy", "scipy", "matplotlib", "pytest", "torch")},
                checked_reference_classes=[misfit_type().__name__, cnn_type().__name__],
                frozen_sha256=inputs, source_sha256={str(p.relative_to(REPO)): sha256(p) for p in sources},
                model_geometry=dict(shape_zx=config["shape_zx"], spacing_m=config["spacing_m"],
                                    dt_s=config["dt_s"], recorded_nt=config["nt"]),
                physics=dict(
                    coordinates="ADFWI (z,x) = Deepwave 2D (y,x); integer grid indices",
                    pressure_rate="ADFWI adds dt*a; Deepwave adds dt*K*s; s=a/K at each current source node",
                    pressure_clock="Deepwave records p(t) before injection; output[...,1:nt+1] with trailing zero source",
                    pressure_sign="compression positive in both implementations",
                    spatial="fourth-order centered staggered first derivatives",
                    density="ADFWI uses adjacent integer-node 1/rho; Deepwave uses 2/(rho_left+rho_right)",
                    boundary="direction-split PML vs CFS-CPML; four absorbing faces",
                    pml_freq_hz=config["wavelet"]["ricker_hz"],
                    max_vel_m_s=vmax, gradients="compiled, uncompressed, internal model gradient stride 1"),
                discretisation=grids, memory_estimate=memory, estimate_safety_margin_fraction=0.20)


class FrozenCase:
    """从冻结 V4 读取模型 (m/s, kg/m³)、坐标（整数格）和分频带压力率源。"""

    def __init__(self, config, device):
        with np.load(FROZEN / "models_and_geometry.npz", allow_pickle=False) as model:
            self.shape = tuple(config["shape_zx"])
            self.vp = model["vp_true"]
            self.rho = model["rho"]
            self.start = model["hybrid_to_multiscale_l2"]
            self.source_zx = np.stack((model["source_z"], model["source_x"]), axis=-1)
            self.receiver_zx = np.stack((model["receiver_z"], model["receiver_x"]), axis=-1)
            self.ntrain = len(model["source_x_train"])
            train_x = model["source_x_train"]
            holdout_x = model["source_x_holdout"]
            self.edge_mid_ids = np.argsort(self.source_zx[:self.ntrain, 1])[
                [0, self.ntrain // 2 - 1, self.ntrain // 2, -1]]
            if (self.vp.shape != self.shape or self.rho.shape != self.shape
                    or self.ntrain != 24 or len(holdout_x) != 4 or len(self.receiver_zx) != 151
                    or not np.array_equal(self.source_zx[:, 1], np.r_[train_x, holdout_x])):
                raise ValueError("冻结模型尺寸或原来的训练/留出几何不匹配")
            if not bool(model["water"][tuple(self.source_zx.T)].all()):
                raise ValueError("统一直达参考场要求全部炮点在固定水层")
        self.device = device
        self.config = config
        self.dx = config["spacing_m"]
        self.dt = config["dt_s"]
        self.nt = config["nt"]
        self.true = torch.as_tensor(self.vp, device=device)
        self.density = torch.as_tensor(self.rho, device=device)
        self.water_vp = torch.full_like(self.true, float(self.vp[0, 0]))
        self.water_rho = torch.full_like(self.density, float(self.rho[0, 0]))
        self.taper = record_taper(self.nt, self.dt, config["wavelet"]["record_taper_s"],
                                  device=device, dtype=self.true.dtype)

    def inputs(self, band, indices):
        """返回源 [shot,1,time] 及炮检索引，保留原炮序。"""
        with np.load(FROZEN / "bands" / (band + ".npz"), allow_pickle=False) as data:
            wave = torch.as_tensor(data["wavelet"], device=self.device)
        n = len(indices)
        sources = torch.as_tensor(self.source_zx[indices, None], device=self.device)
        receivers = torch.as_tensor(self.receiver_zx, device=self.device)[None].expand(n, -1, -1)
        if wave.shape != (self.nt,) or not torch.isfinite(wave).all():
            raise ValueError("冻结源子波的采样点数或有限性检查失败")
        return wave[None, None].expand(n, 1, -1), sources, receivers

    def deepwave(self, width, storage="device"):
        return DeepwaveAcousticBackend(
            self.dx, self.dt, width, pml_freq_hz=self.config["wavelet"]["ricker_hz"],
            max_vel_m_s=self.config["vp_bounds_m_s"][1], storage_mode=storage,
        )

    def scattered(self, backend, args, batch):
        """扣除同算子同边界的均匀水压力，再乘 V4 末端窗。"""
        pressure = pressure_batches(backend, self.true, self.density, *args, batch)
        direct = pressure_batches(backend, self.water_vp, self.water_rho, *args, batch)
        return (pressure - direct) * self.taper, direct


def trace_comparison(candidate, reference, dt_s, max_lag_s=0.020):
    """逐道互相关、时移（预测滞后为正，单位 s）和压力 L2 比。"""
    a = np.asarray(candidate, dtype=np.float64).transpose(0, 2, 1).reshape(-1, candidate.shape[1])
    b = np.asarray(reference, dtype=np.float64).transpose(0, 2, 1).reshape(-1, reference.shape[1])
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    keep = (norm_a > 0) & (norm_b > 0)
    a, b, norm_a, norm_b = a[keep], b[keep], norm_a[keep], norm_b[keep]
    n = a.shape[1]
    lag = round(max_lag_s / dt_s)
    nfft = 1 << (2 * n - 2).bit_length()
    correlations = []
    for start in range(0, len(a), 48):
        part = slice(start, start + 48)
        fft_a, fft_b = np.fft.rfft(a[part], nfft), np.fft.rfft(b[part], nfft)
        cross = np.fft.irfft(fft_a * fft_b.conj(), nfft)
        cross = np.c_[cross[:, -lag:], cross[:, :lag + 1]]
        correlations.append(cross / (norm_a[part] * norm_b[part])[:, None])
    if not correlations:
        raise ValueError("没有两者均非零的接收道")
    corr = np.concatenate(correlations)
    rows = np.arange(len(corr))
    best = corr.argmax(axis=1)
    mid = (best > 0) & (best < 2 * lag)
    shift = (best - lag).astype(np.float64)
    left = corr[rows[mid], best[mid] - 1]
    center = corr[rows[mid], best[mid]]
    right = corr[rows[mid], best[mid] + 1]
    curvature = left - 2 * center + right
    shift[mid] += np.divide(0.5 * (left - right), curvature,
                            out=np.zeros_like(curvature), where=curvature != 0)

    def quantiles(values):
        return dict(zip(("min", "p05", "median", "p95", "max"),
                        map(float, np.quantile(values, [0, .05, .5, .95, 1]))))

    return dict(n_traces=int(keep.sum()), excluded_zero=int((~keep).sum()),
                zero_lag_ncc=quantiles(corr[:, lag]), best_ncc=quantiles(corr[rows, best]),
                best_lag_s=quantiles(shift * dt_s), pressure_l2_ratio=quantiles(norm_a / norm_b))


def pml_metrics(candidate, reference, case, ids):
    """记录全域、远偏移 >4 km、晚时 >3.5 s 散射场相对误差。"""
    candidate, reference = candidate.double(), reference.double()
    offsets = abs(case.source_zx[ids, None, 1] - case.receiver_zx[None, :, 1]) * case.dx
    far = torch.as_tensor(offsets > 4000.0)
    mask = np.arange(case.nt) * case.dt > 3.5

    def one(a, b):
        denom = float(torch.linalg.vector_norm(b))
        return dict(relative_l2=relative_error(a, b), reference_l2_pa=denom)

    return dict(global_domain=one(candidate, reference),
                far_offset=one(candidate.transpose(1, 2)[far], reference.transpose(1, 2)[far]),
                late=one(candidate[:, mask], reference[:, mask]))


def cross_backend(case, record):
    """DW-S4 在层状小算例和冻结的 V4 细网格上完成压力与 PML 对照。"""
    device = case.device
    mini = small_case(device, torch.float64, shots=1, nt=700)
    args = mini.source_rate, mini.sources, mini.receivers
    mini_results = {}
    for name, operator in (("ADFWI", AdfwiSplitPmlBackend(case.dx, case.dt, 40)), ("Deepwave", case.deepwave(40))):
        water = operator.pressure(torch.full_like(mini.vp, 1500.),
                                  torch.full_like(mini.rho, 1000.), *args)
        layered = operator.pressure(mini.vp, mini.rho, *args)
        mini_results[name] = dict(direct=water.cpu().numpy(), scattered=((layered - water) * mini.taper).cpu().numpy())
    mini_report = {key: trace_comparison(mini_results["Deepwave"][key], mini_results["ADFWI"][key], case.dt)
                   for key in ("direct", "scattered")}

    ids = case.edge_mid_ids
    by_band = {}
    for band in TEST_BANDS:
        args = case.inputs(band, ids)
        reference, _ = case.scattered(case.deepwave(160), args, 4)
        reference = reference.cpu()
        with np.load(FROZEN / "bands" / (band + ".npz"), allow_pickle=False) as data:
            frozen_adfwi = data["obs"][ids]
        cross = trace_comparison(reference.numpy(), frozen_adfwi, case.dt)
        by_band[band] = dict(cross_backend_frozen_adfwi=cross, pml={})
        for width in WIDTHS:
            scattered, _ = case.scattered(case.deepwave(width), args, 4)
            metrics = pml_metrics(scattered.cpu(), reference, case, ids)
            largest = max(item["relative_l2"] for item in metrics.values())
            by_band[band]["pml"][width] = dict(metrics=metrics, max_error=largest,
                                              meets_target=largest < PML_TARGET, meets_hard_gate=largest < PML_LIMIT)
            record(dict(status="running", small_model=mini_report, shot_ids=ids.tolist(),
                        source_x_m=(case.source_zx[ids, 1] * case.dx).tolist(), bands=by_band))
            print(f"DW-S4 {band} width={width} max_error={largest:.6f}", flush=True)
    target = [width for width in WIDTHS if all(by_band[b]["pml"][width]["meets_target"] for b in TEST_BANDS)]
    hard = [width for width in WIDTHS if all(by_band[b]["pml"][width]["meets_hard_gate"] for b in TEST_BANDS)]
    return dict(small_model=mini_report, shot_ids=ids.tolist(),
                source_x_m=(case.source_zx[ids, 1] * case.dx).tolist(), bands=by_band,
                best_target_width=min(target) if target else None,
                best_hard_gate_width=min(hard) if hard else None, passed=bool(hard),
                target=PML_TARGET, hard_gate=PML_LIMIT,
                note="V4 frozen ADFWI observations were filtered from a master record; Deepwave uses the frozen band source. "
                     "Correlation is diagnostic. Generate synthetic observations and predictions with the same backend.")


def timed_cuda(operation):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return time.perf_counter() - start, result


def benchmark(case, pml, baseline, gpu_uuid, record):
    """DW-S5 在空闲 A10 上计时同一批 24 炮，比较实测显存与数值。"""
    selected_width = pml["best_target_width"] or pml["best_hard_gate_width"]
    widths = sorted({selected_width, 64})
    args = case.inputs("band_8p5", np.arange(case.ntrain))
    # 合成数据与预测同后端，160 格真模观测和候选边界直达场口径分别固定。
    observation, _ = case.scattered(case.deepwave(160), args, 4)
    vp = torch.as_tensor(case.start, device=case.device).clone().requires_grad_()
    total = torch.cuda.get_device_properties(0).total_memory
    margin = 1.20
    rows = []
    references = {}

    def measure(width, batch, segments, mode, direct):
        estimate = memory_estimate(case.config, width, batch, segments, mode)
        # CPU 模式的官方总数也计入主机波场历史。GPU 只计双缓冲和设备工作区。
        host_history = 0 if mode == "device" else memory_estimate(
            case.config, width, batch, segments)["backward_storage_bytes"]
        gpu_lower = estimate["total_bytes_lower_bound"] - host_history
        row = dict(width=width, batch_size=batch, checkpoint_segments=segments, storage_mode=mode,
                   gpu_estimate_bytes=gpu_lower, host_history_estimate_bytes=host_history)
        if foreign_gpu_pids(gpu_uuid):
            raise RuntimeError("A10 出现其他计算进程，停止后续测速")
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        initial_nonallocator = max(0, total - free - torch.cuda.memory_reserved())
        if margin * gpu_lower + initial_nonallocator >= MEMORY_LIMIT * total:
            return dict(row, status="memory_estimate_exceeds_budget")
        if mode == "cpu":
            meminfo = Path("/proc/meminfo").read_text().splitlines()
            available = int(next(line for line in meminfo if line.startswith("MemAvailable:")).split()[1]) * 1024
            if margin * host_history >= 0.25 * available:
                return dict(row, status="host_memory_estimate_exceeds_budget")
        operator = case.deepwave(width, mode)
        torch.cuda.reset_peak_memory_stats()

        def loss(backward):
            return training_loss(operator, vp, case.density, *args, observation, direct, case.taper,
                                 batch, backward=backward, checkpoint_segments=segments)

        try:
            # 首轮完整梯度与护栏前向预热，随后进行两轮稳态测量。
            loss(True)
            loss(False)
            times = []
            for _ in range(2):
                grad_s, value = timed_cuda(lambda: loss(True))
                guard_s, guard_value = timed_cuda(lambda: loss(False))
                times.append(dict(gradient_seconds=grad_s, guard_forward_seconds=guard_s,
                                  step_seconds=grad_s + guard_s))
            plain_s, pressure = timed_cuda(
                lambda: pressure_batches(operator, vp, case.density, *args, batch))
            grad = vp.grad.detach().cpu()
            pressure = pressure.cpu()
            if not (torch.isfinite(grad).all() and torch.isfinite(pressure).all()
                    and all(map(math.isfinite, (value, guard_value)))):
                return dict(row, status="nonfinite")
            # 完整炮集以每个 PML 厚度的首个成功配置为同后端参考。
            ref = references.setdefault(width, (grad, pressure, value))
            errors = dict(gradient=relative_error(grad, ref[0]), pressure=relative_error(pressure, ref[1]),
                          loss=abs(value - ref[2]) / abs(ref[2]),
                          forward_vs_gradient_loss=abs(value - guard_value) / abs(value))
            reserved = torch.cuda.max_memory_reserved()
            allocated = torch.cuda.max_memory_allocated()
            fraction = (reserved + initial_nonallocator) / total
            gate_passed = max(errors.values()) < 1e-5 and fraction < MEMORY_LIMIT
            medians = {key: statistics.median(sample[key] for sample in times) for key in times[0]}
            return dict(row, status="measured", eligible=gate_passed, pressure_seconds=plain_s,
                        gradient_l2=float(grad.norm()), loss=value, runs=times, **medians,
                        peak_reserved_bytes=reserved, peak_allocated_bytes=allocated,
                        nonallocator_baseline_bytes=initial_nonallocator, memory_fraction=fraction, errors=errors)
        except torch.OutOfMemoryError as error:
            oom = str(error)
        vp.grad = None
        torch.cuda.empty_cache()
        return dict(row, status="oom", error=oom)

    for width in widths:
        direct = pressure_batches(case.deepwave(width), case.water_vp, case.water_rho, *args, 4)
        for batch, segments in itertools.product(BATCHES, SEGMENTS):
            row = measure(width, batch, segments, "device", direct)
            rows.append(row)
            record(dict(status="running", candidates=rows, attempted_widths=widths))
            print("DW-S5", width, batch, segments, row["status"], row.get("step_seconds"), flush=True)
        no_checkpoint = any(row.get("eligible") and row["width"] == width
                            and row["checkpoint_segments"] is None for row in rows)
        if not no_checkpoint:
            for batch in BATCHES:
                row = measure(width, batch, None, "cpu", direct)
                rows.append(row)
                record(dict(status="running", candidates=rows, attempted_widths=widths))
                print("DW-S5 CPU storage", width, batch, row["status"], row.get("step_seconds"), flush=True)
                if row.get("eligible"):
                    break

    eligible = [row for row in rows if row.get("eligible") and row["width"] == selected_width]
    best = min(eligible, key=lambda row: row["step_seconds"], default=None)
    historical = baseline["selected"]
    result = dict(candidates=rows, attempted_widths=widths, selected_width=selected_width,
                  measurement_repeats=2, historical_adfwi=historical,
                  historical_runtime=baseline["runtime"], historical_baseline_kind="different torch/CUDA runtime",
                  workload=dict(shape_zx=list(case.shape), nt=case.nt, engine_nt=case.nt + 1,
                                shots=case.ntrain, receivers=len(case.receiver_zx), band="band_8p5",
                                start="hybrid_to_multiscale_l2"), passed=best is not None,
                  note="Step = gradient + one loss/guard forward at the fixed V4 starting model. "
                       "Retries, diagnostics, optimizer and I/O are excluded from Deepwave projections.")
    if best is not None:
        step = best["step_seconds"]
        result.update(best=best, speedups=dict(
            pressure_proxy=historical["candidate_seconds"] / best["pressure_seconds"],
            gradient=historical["gradient_seconds"] / best["gradient_seconds"],
            matched_guard_forward=historical["candidate_seconds"] / best["guard_forward_seconds"],
            step=historical["step_seconds"] / step),
            projections_seconds=dict(one_arm_120_one_gpu=120 * step, three_arms_360_one_gpu=360 * step,
                                     three_independent_arms_two_gpus_wall=240 * step))
    return result


def chains(device):
    """DW-S6 测试已有 WS-dUOT 与 CNN 的端到端反向传播。"""
    torch.manual_seed(1234)
    case = small_case(device, torch.float64, shots=2, nt=400)
    # 使用同一接收线中的三道复核最小链路，保留全时间窗。
    receivers = case.receivers[:, 3:6]
    args = case.rho, case.source_rate, case.sources, receivers
    op = DeepwaveAcousticBackend(12.5, .001, 20, pml_freq_hz=10.)
    direct = op.pressure(torch.full_like(case.vp, 1500.), torch.full_like(case.rho, 1000.), *args[1:])
    observation = (op.pressure(case.true, *args) - direct) * case.taper

    def prediction(velocity):
        return (op.pressure(velocity, *args) - direct) * case.taper

    ws_settings = dict(dt=.001, frequencies=(12.0, 16.0, 20.0), J=2, time_bin=10,
                       tolerance=1e-9, max_iter=1024, chunk_size=6)
    ws = misfit_type()(**ws_settings)

    def ws_loss(vp):
        return ws(prediction(vp), observation)

    gradient = derivative_check(ws_loss, case.vp, (.1, .02, .005, .001), mask=case.water)
    gradient.update(settings=ws_settings, limit=1e-3, last_sinkhorn_iterations=ws.last_iterations,
                    last_sinkhorn_residual=ws.last_residual,
                    passed=gradient["best_relative_error"] < 1e-3)
    peak = observation_peak(observation)
    cnn = cnn_type()(tuple(case.vp.shape), in_channels=[4, 8, 4], unit=100,
                     random_state_num=24, device=device).to(dtype=case.vp.dtype, device=device)
    # 原生 CNN 的 latent 不是 buffer，随本测试的精度显式转换。
    cnn.random_latent_vector = cnn.random_latent_vector.to(case.vp)
    outcomes = {}
    for name in ("L2", "WS-dUOT"):
        cnn.zero_grad(set_to_none=True)
        velocity = torch.where(case.water, case.vp, case.vp + cnn())
        synthetic = prediction(velocity)
        loss = peak_l2(synthetic, observation, peak, .001) if name == "L2" else ws(synthetic, observation)
        loss.backward()
        param_grad = {}
        for key, parameter in cnn.named_parameters():
            if parameter.grad is not None and torch.isfinite(parameter.grad).all():
                param_grad[key] = float(parameter.grad.norm())
            else:
                param_grad[key] = None
        outcomes[name] = dict(loss=float(loss.detach()), parameter_gradient_l2=param_grad,
                              passed=bool(param_grad) and all(g is not None and g > 0 for g in param_grad.values()))
    return dict(ws_duot=gradient, cnn=outcomes, passed=gradient["passed"] and all(
        outcome["passed"] for outcome in outcomes.values()))


def foreign_gpu_pids(uuid):
    return [pid for pid in nvidia(uuid, "--query-compute-apps=pid").splitlines()
            if pid.strip() and pid.strip() != str(os.getpid())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=HERE / "reports")
    parser.add_argument("--resume-audit", action="store_true", help="重用同目录中与当前源码相符的 DW-S2 报告")
    parser.add_argument("--gpu-uuid", help="单张空闲 A10 的物理 UUID，必须与 CUDA_VISIBLE_DEVICES 一致")
    options = parser.parse_args()
    directory = options.report_dir.resolve()
    report_path = directory / "eval_report.json"
    audit_path = directory / "physics_audit.json"
    if report_path.exists() or (audit_path.exists() and not options.resume_audit):
        parser.error("报告路径已存在，请使用新的 --report-dir")
    config = json_read(V4 / "config.json")
    manifest = json_read(FROZEN / "manifest.json")
    physics = audit(config, manifest)
    if options.resume_audit and audit_path.exists():
        saved = json_read(audit_path)
        if saved["source_sha256"] != physics["source_sha256"] or saved["frozen_sha256"] != physics["frozen_sha256"]:
            raise RuntimeError("旧 DW-S2 报告对应的源码或输入已变化")
    else:
        atomic_json(audit_path, physics)
    if options.audit_only:
        print(audit_path)
        return 0

    uuid = options.gpu_uuid
    if not uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        parser.error("GPU 验证要求以 CUDA_VISIBLE_DEVICES 和 --gpu-uuid 同时指定单张物理卡")
    if nvidia(uuid, "--query-gpu=memory.used,utilization.gpu") != "0, 0" or foreign_gpu_pids(uuid):
        parser.error("指定 GPU 有占用")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA A10":
        parser.error("本轮性能对照要求单张 A10")
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(status="running", pid=os.getpid(), physics_audit_sha256=sha256(audit_path),
                  runtime=dict(physics["runtime"], gpu_uuid=uuid, gpu=torch.cuda.get_device_name(0),
                               tf32=False, total_device_bytes=torch.cuda.get_device_properties(0).total_memory),
                  stages={"DW-S2": {"status": "passed"}}, started_utc=datetime.now(timezone.utc).isoformat())

    def record(stage, payload):
        result["stages"][stage] = payload
        result["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(report_path, result)

    def assess(stage, operation):
        record(stage, {"status": "running"})
        print(f"{stage} running", flush=True)
        try:
            output = operation()
        except Exception as error:
            record(stage, dict(result["stages"][stage], status="error", reason=str(error)))
            raise
        output["status"] = "passed" if output["passed"] else "failed"
        record(stage, output)
        print(f"{stage} {output['status']}", flush=True)
        return output

    try:
        checks = assess("DW-S3", lambda: run_checks("cuda"))
        if checks["passed"]:
            case = FrozenCase(config, "cuda")
            boundaries = assess("DW-S4", lambda: cross_backend(case, lambda row: record("DW-S4", row)))
            if boundaries["passed"]:
                baseline = json_read(FROZEN / "benchmark_probe.json")
                assess("DW-S5", lambda: benchmark(case, boundaries, baseline, uuid,
                                                lambda row: record("DW-S5", row)))
            else:
                record("DW-S5", {"status": "blocked", "reason": "DW-S4 CPML error exceeds the hard gate"})
            # 小模型梯度链独立于 Marmousi 的边界门禁。
            assess("DW-S6", lambda: chains("cuda"))
        else:
            for name in ("DW-S4", "DW-S5", "DW-S6"):
                record(name, {"status": "blocked", "reason": "DW-S3 gradient gate failed"})
    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        atomic_json(report_path, result)
        raise
    all_passed = all(result["stages"][stage]["status"] == "passed" for stage in
                     ("DW-S2", "DW-S3", "DW-S4", "DW-S5", "DW-S6"))
    result["status"] = "passed" if all_passed else "stopped_by_gate"
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    result["dw_s7"] = "awaiting_user_authorization"
    atomic_json(report_path, result)
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
