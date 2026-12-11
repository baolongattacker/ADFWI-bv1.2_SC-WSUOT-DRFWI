"""冻结 V4 输入，验收正演、回放和微批，探测单卡显存与吞吐。"""

import argparse
from datetime import datetime
import itertools
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import correlate, correlation_lags, hilbert
import torch

import common as c


GATES = ("unit_tests", "model", "geometry", "cfl", "source_wavelets", "cross_grid_source", "dispersion",
         "pml", "replay", "cuda_microbatch", "gpu_probe")
QC = c.CONFIG["qc"]
BATCH_QC = 4


class GateFailed(RuntimeError):
    pass


class Report:
    def __init__(self, runtime):
        self.values = dict(passed=False, status="running", runtime=runtime, pid=os.getpid(),
                           gates={key: dict(status="not_run") for key in GATES}, manifest_sha256=None)
        self.write()

    def write(self):
        self.values["updated_at"] = datetime.now().astimezone().isoformat()
        c.save_json(c.FROZEN / "qc_report.json", self.values)

    def state(self, gate, status, **details):
        self.values["gates"][gate] = dict(status=status, **details)
        self.write()
        print(f"{gate}: {status}", flush=True)

    def check(self, gate, result, passed=True, *, stop=True):
        self.state(gate, "passed" if passed else "failed", **result)
        if stop and not passed:
            raise GateFailed(gate)


def simulate(models, vp, wave, cells, device, *, spacing=c.DX, dt=c.DT):
    op = c.make_operator(models, vp, wave, cells, device, spacing=spacing, dt=dt)
    return c.pressure(op, np.arange(len(models["source_x"])), BATCH_QC)


def water_fields(models):
    speed = np.full_like(models["vp_true"], models["vp_true"][0, 0])
    density = np.full_like(models["rho"], models["rho"][0, 0])
    return speed, dict(models, rho=density)


def shot_energy_metrics(candidate, reference, models):
    """记录同一索引集合上差与参考的二范数、相对 L2、炮级及掩码级诊断。"""
    ref = reference.astype(np.float64)
    diff = candidate.astype(np.float64) - ref
    far = c.offset_m(models) > 4000
    late = c.time_axis() > 3.5

    def norm_report(a, b):
        num, den = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return dict(numerator_l2=num, reference_l2=den, reference_energy=den ** 2,
                    relative_l2=num / den if den > 0 else None, samples=a.size)

    def summarize(a, b, keep):
        return dict(global_domain=norm_report(a, b),
                    far_offset=norm_report(a.T[keep], b.T[keep]),
                    late=norm_report(a[late], b[late]),
                    far_and_late=norm_report(a[late].T[keep], b[late].T[keep]))

    overall = dict(global_domain=norm_report(diff, ref),
                   far_offset=norm_report(diff.transpose(0, 2, 1)[far], ref.transpose(0, 2, 1)[far]),
                   late=norm_report(diff[:, late], ref[:, late]),
                   far_and_late=norm_report(diff[:, late].transpose(0, 2, 1)[far],
                                            ref[:, late].transpose(0, 2, 1)[far]))
    return dict(overall=overall, shots=[summarize(a, b, keep) for a, b, keep in zip(diff, ref, far)])


def direct_window(trace, times, arrival, before=.4, after=.4):
    keep = (times >= arrival - before) & (times <= arrival + after)
    return trace[keep].astype(np.float64)


def arrival_lag(predicted, reference, dt, max_lag_s):
    """求固定直达窗的相对滞后，正值代表预测较晚，归一化相关以两窗范数为分母。"""
    den = np.linalg.norm(predicted) * np.linalg.norm(reference)
    if den <= 0:
        raise ValueError("直达波或参考子波窗能量为零")
    corr = correlate(predicted, reference, mode="full") / den
    lags = correlation_lags(len(predicted), len(reference))
    keep = np.abs(lags * dt) <= max_lag_s
    index = np.flatnonzero(keep)[corr[keep].argmax()]
    shift = 0.0
    if 0 < index < len(corr) - 1:
        left, center, right = corr[index - 1 : index + 2]
        curvature = left - 2 * center + right
        if curvature < 0:
            shift = float(np.clip((left - right) / (2 * curvature), -0.5, 0.5))
    return float((lags[index] + shift) * dt), float(corr[index])


def uniform_qc(models, paths, broad, device):
    """在相同水模型和采集位置隔离粗细网格震源离散差与细网格频散。"""
    coarse = c.read_npz(paths["coarse_model"])
    frozen = c.read_npz(paths["coarse_wavelet"])
    coarse_dt = float(c.read_json(paths["coarse_manifest"])["time"]["dt_s"])
    wave_coarse = frozen["wavelet"]
    offsets = (500, 1000, 2000, 6000)
    source_m = 300
    depth_m = 25
    receiver_m = source_m + np.array(offsets, dtype=np.int64)
    dt_fine = c.DT
    times_fine = c.time_axis()

    def homogeneous(template, spacing):
        shape = template["vp_true"].shape
        return np.full(shape, 1500, dtype=np.float32), dict(
            rho=np.full(shape, models["rho"][0, 0], dtype=np.float32),
            source_x=np.array([round(source_m / spacing)]),
            source_z=np.array([round(depth_m / spacing)]),
            receiver_x=np.rint(np.r_[source_m, receiver_m] / spacing).astype(np.int64),
            receiver_z=np.full(len(offsets) + 1, round(depth_m / spacing), dtype=np.int64),
        )

    coarse_dx = float(coarse["x_m"][1] - coarse["x_m"][0])
    coarse_speed, coarse_geometry = homogeneous(coarse, coarse_dx)
    fine_speed, fine_geometry = homogeneous(models, c.DX)
    fine_wave = CubicSpline(frozen["t_s"], wave_coarse)(times_fine).astype(np.float32)
    coarse_record = simulate(coarse_geometry, coarse_speed, wave_coarse, round(800/coarse_dx),
                             device, spacing=coarse_dx, dt=coarse_dt)[0]
    fine_record = simulate(fine_geometry, fine_speed, fine_wave, round(800/c.DX), device)[0]
    times = frozen["t_s"]
    fine_on_coarse = fine_record[::round(coarse_dt / dt_fine)]
    rows = []
    for rec, offset in enumerate((0, *offsets)):
        if offset == 6000:
            continue
        arrival = c.CONFIG["wavelet"]["delay_s"] + offset / 1500
        a = direct_window(fine_on_coarse[:, rec], times, arrival)
        b = direct_window(coarse_record[:, rec], times, arrival)
        lag, corr = arrival_lag(a, b, coarse_dt, .05)
        rows.append(dict(offset_m=offset, lag_s=lag, correlation=corr,
                         fine_to_coarse_amplitude_ratio=float(np.abs(a).max() / np.abs(b).max()),
                         coarse_peak=float(np.abs(b).max()), fine_peak=float(np.abs(a).max())))
    source_report = dict(coarse_dt_s=coarse_dt, fine_dt_s=dt_fine,
                         shared_v2_wavelet="V2 frozen wavelet, cubic resampling",
                         fine_wavelet_matched_samples=bool(np.array_equal(fine_wave[::2], wave_coarse)),
                         source_injection="dp=dt*src_v; grid area factor absent", source_m=source_m,
                         depth_m=depth_m, direct_windows=rows, dtype=str(fine_record.dtype))

    broad_record = simulate(fine_geometry, fine_speed, broad, round(800/c.DX), device)[0]
    delay = c.CONFIG["wavelet"]["delay_s"]
    near_arrival, far_arrival = (delay + offset / 1500 for offset in (1000, 6000))
    local = np.arange(-350, 351) * c.DT

    def sample_trace(arrival, receiver):
        return np.interp(arrival + local, times_fine, broad_record[:, receiver]).astype(np.float64)

    near, far = sample_trace(near_arrival, 2), sample_trace(far_arrival, 4)
    lag, corr = arrival_lag(far, near, c.DT, .06)
    fft_near, fft_far = (np.fft.rfft(trace * np.hanning(len(local)), 8192) for trace in (near, far))
    freq = np.fft.rfftfreq(8192, c.DT)
    active = ((freq >= 12) & (freq <= 15) & (np.abs(fft_near) > .05 * np.abs(fft_near).max())
              & (np.abs(fft_far) > .05 * np.abs(fft_far).max()))
    phase = np.angle(fft_far[active] * fft_near[active].conj())
    peak_far = float(local[np.argmax(np.abs(hilbert(far)))])
    dispersion = dict(speed_m_s=1500, offsets_m=[1000, 6000], near_nominal_arrival_s=near_arrival,
                      far_nominal_arrival_s=far_arrival, far_envelope_peak_offset_s=peak_far,
                      aligned_far_minus_near_lag_s=lag, correlation=corr, window_seconds=[-.35, .35],
                      phase_frequencies_hz=freq[active].tolist(), phase_far_minus_near_deg=np.degrees(phase).tolist(),
                      spectral_amplitude_floor_fraction=.05)
    return source_report, dispersion


def save_bands(models, waves, master, device, report):
    candidate, reference = c.PML["inversion_cells"], c.PML["reference_cells"]
    vp = models["vp_true"]
    uniform, water = water_fields(models)
    timer = time.perf_counter()
    print("正演母源 160/64 格，真模与均匀水", flush=True)
    s_ref = simulate(models, vp, master, reference, device) - simulate(water, uniform, master, reference, device)
    s_candidate = simulate(models, vp, master, candidate, device) - simulate(water, uniform, master, candidate, device)
    c.save_npz(c.FROZEN / "observed_master.npz", scattered=s_ref)
    taper = c.record_taper()[None, :, None]
    pml, replay = {}, {}
    pml_ok = replay_ok = True
    for stage in c.STAGES:
        tag = stage["file"]
        print(f"{tag}: 过滤母记录，执行 64 格分频带回放", flush=True)
        direct = simulate(water, uniform, waves[tag], candidate, device)
        prediction = taper * (simulate(models, vp, waves[tag], candidate, device) - direct)
        obs = np.empty_like(s_ref)
        filtered_candidate = np.empty_like(s_candidate)
        for indices in c.shot_batches(np.arange(len(obs)), BATCH_QC):
            obs[indices] = taper * c.bandpass(s_ref[indices], stage["band_hz"], axis=1)
            filtered_candidate[indices] = taper * c.bandpass(s_candidate[indices], stage["band_hz"], axis=1)
        pml[tag] = shot_energy_metrics(filtered_candidate, obs, models)
        replay[tag] = shot_energy_metrics(prediction, filtered_candidate, models)
        replay[tag]["total_vs_observed"] = shot_energy_metrics(prediction, obs, models)
        peak = np.abs(obs).max(axis=1, keepdims=True)
        safe = np.where(peak > 0, peak, 1)
        replay[tag]["total_vs_observed"]["peak_normalized_l2"] = float(
            .5 * c.DT * np.square((prediction.astype(np.float64) - obs) / safe).sum())
        pml_local = all(pml[tag]["overall"][key]["relative_l2"] is not None
                        and pml[tag]["overall"][key]["relative_l2"] < QC["pml_limit"]
                        for key in ("global_domain", "far_offset", "late"))
        replay_error = replay[tag]["overall"]["global_domain"]["relative_l2"]
        replay_local = replay_error is not None and replay_error < QC["replay_limit"]
        pml[tag]["passed"], replay[tag]["passed"] = pml_local, replay_local
        pml_ok &= pml_local
        replay_ok &= replay_local
        print(f"{tag}: PML={pml_local}, replay={replay_error:.8f}, elapsed={time.perf_counter()-timer:.1f}s", flush=True)
        c.save_npz(c.FROZEN / "bands" / (tag + ".npz"), wavelet=waves[tag], obs=obs, direct=direct)
        report.state("pml", "running", bands=pml, threshold=QC["pml_limit"])
        report.state("replay", "running", bands=replay, threshold=QC["replay_limit"])
    report.check("pml", dict(bands=pml, threshold=QC["pml_limit"]), pml_ok, stop=False)
    report.check("replay", dict(bands=replay, threshold=QC["replay_limit"]), replay_ok, stop=False)
    if not (pml_ok and replay_ok):
        raise GateFailed("pml/replay")


def make_training_inputs(device, stage):
    models = c.read_npz(c.FROZEN / "models_and_geometry.npz")
    band = c.load_band(stage)
    op = c.make_operator(models, models["hybrid_to_multiscale_l2"], band["wavelet"], c.PML["inversion_cells"],
                         device, trainable=True)
    obs, direct, taper = (torch.as_tensor(values, device=device)
                          for values in (band["obs"], band["direct"], c.record_taper()[None, :, None]))
    peak = c.observation_peak(obs)
    return models, op, obs, direct, peak, taper


def cuda_microbatch(device):
    models, op, obs, direct, peak, taper = make_training_inputs(device, c.STAGES[0])
    ids = np.arange(0, len(models["source_x_train"]), 4)
    rows = []
    for batch in (6, 4):
        loss = c.training_loss(op, obs, direct, peak, taper, ids, batch, 64, backward=True)
        rows.append((loss, op.model.vp.grad.detach().cpu().numpy().copy()))
    loss_diff = abs(rows[0][0] - rows[1][0]) / abs(rows[0][0])
    grad_diff = c.relative_l2(rows[1][1], rows[0][1])
    return dict(shot_indices=ids.tolist(), batches=[6, 4], checkpoint_segments=64,
                loss_values=[row[0] for row in rows], loss_relative_error=loss_diff,
                gradient_relative_error=grad_diff, threshold=QC["microbatch_rel_tol"])


def nvidia_memory_mib():
    return int(subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"], text=True).strip())


def probe_once(batch, segments, output, diagnostics=False):
    """独立 CUDA 进程内测完整一步，步前快照和比较与训练共用。"""
    baseline = nvidia_memory_mib() * 1024 ** 2
    device, runtime = c.init_device()
    fraction = c.CONFIG["probe"]["memory_fraction_limit"]
    total = runtime["total_bytes"]
    torch.cuda.set_per_process_memory_fraction(min(.99, fraction - baseline / total))
    stage = c.STAGES[0]
    result = dict(batch_size=batch, checkpoint_segments=segments, band=stage["name"],
                  diagnostics=diagnostics, baseline_bytes=baseline)
    try:
        models, op, obs, direct, peak, taper = make_training_inputs(device, stage)
        vp = op.model.vp
        truth = torch.as_tensor(models["vp_true"], device=device)
        water = torch.as_tensor(models["water"], device=device)
        guard = c.make_guard(c.regional_masks(models), device)
        ids = np.arange(len(models["source_x_train"]))
        holdout = np.arange(len(ids), len(models["source_x"]))
        water_rows = int(models["water"][:, 0].sum())

        def evaluate(indices, backward=False):
            return c.training_loss(op, obs, direct, peak, taper, indices, batch, segments, backward=backward)

        evaluate(ids[:batch], backward=True)
        evaluate(ids[:batch])
        torch.cuda.synchronize()
        warmup_peak = torch.cuda.max_memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        before = evaluate(ids, backward=True)
        torch.cuda.synchronize()
        gradient_seconds = time.perf_counter() - start
        vp.grad = c.smooth_gradient(vp.grad, water_rows, stage["sigma_zx"])
        calibration = c.calibrate(vp, truth, water, guard, stage["first_rms_m_s"])
        adam = c.make_adam(vp, calibration["lr"], calibration["eps"])
        scheduler = c.make_scheduler(adam, stage["steps"])
        candidate_seconds = 0.0
        objective = None
        physical = None
        try:
            torch.cuda.synchronize()
            start_candidate = time.perf_counter()
            _, attempts = c.guarded_update(vp, truth, water, adam, scheduler, guard, before,
                                           lambda: evaluate(ids), first_target=stage["first_rms_m_s"])
            objective = attempts[-1]["objective_candidate"]
            physical = attempts[-1]
        except c.StepRejected as exc:
            physical = exc.attempts[-1]
        torch.cuda.synchronize()
        candidate_seconds = time.perf_counter() - start_candidate
        step_seconds = time.perf_counter() - start
        result.update(step_seconds=step_seconds, gradient_seconds=gradient_seconds,
                      candidate_seconds=candidate_seconds, candidate_evaluated=physical["objective_candidate"] is not None,
                      calibration=calibration, objective_before=before, objective_candidate=objective,
                      guard_attempt=physical)
        if diagnostics:
            begin = time.perf_counter()
            values = c.pressure(op, holdout, batch)
            _ = c.relative_l2((values - direct[holdout].cpu().numpy()) * taper.cpu().numpy(),
                              obs[holdout].cpu().numpy())
            result["holdout_seconds"] = time.perf_counter() - begin

            # 宽频探测使用与实际阶段首尾诊断对应的源、观测和事件窗。
            broad = c.load_band(c.STAGES[-1])
            broad_op = c.make_operator(models, vp.detach().cpu().numpy(), broad["wavelet"],
                                       c.PML["inversion_cells"], device)
            begin = time.perf_counter()
            broad_pressure = c.pressure(broad_op, holdout, batch)
            prediction = (broad_pressure - broad["direct"][holdout]) * c.record_taper()[None, :, None]
            _ = c.relative_l2(prediction, broad["obs"][holdout])
            result["broadband_holdout_seconds"] = time.perf_counter() - begin
            begin = time.perf_counter()
            from event_diagnostics import catalog_for_holdout, matched_holdout
            catalog, envelope, peak_hz = catalog_for_holdout(
                broad["obs"][holdout], c.read_json(c.FROZEN / "manifest.json"))
            result["event_catalog_seconds"] = time.perf_counter() - begin
            begin = time.perf_counter()
            matched_holdout(catalog, envelope, prediction, peak_hz)
            result["event_matching_seconds"] = time.perf_counter() - begin
            begin = time.perf_counter()
            io_file = output.with_suffix(".checkpoint.pt")
            try:
                c.atomic_write(io_file, lambda stream: torch.save(
                    dict(vp=vp.detach().cpu(), adam=adam.state_dict(), scheduler=scheduler.state_dict(),
                         stage_models=[vp.detach().cpu().numpy().copy() for _ in c.STAGES]), stream))
            finally:
                io_file.unlink(missing_ok=True)
            result["checkpoint_seconds"] = time.perf_counter() - begin
        reserved = max(warmup_peak, torch.cuda.max_memory_reserved())
        result.update(peak_reserved_bytes=reserved, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      total_fraction=(baseline + reserved) / total,
                      status="measured" if physical["objective_candidate"] is not None else "no_candidate_forward")
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" not in str(exc).lower() and not isinstance(exc, torch.cuda.OutOfMemoryError):
            result.update(status="error", error=str(exc))
        else:
            result.update(status="oom", error=str(exc))
    c.save_json(output, result)


def gpu_probe(runtime, fingerprint):
    probe_directory = c.ROOT / "logs/probe"
    probe_directory.mkdir(parents=True, exist_ok=True)
    config = c.CONFIG["probe"]
    rows = []

    def candidate(batch, segments, extra=False):
        label = f"b{batch}_s{segments}" + ("_diagnostics" if extra else "")
        output = probe_directory / (label + ".json")
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--probe-one", str(batch), str(segments),
               "--probe-output", str(output)]
        if extra:
            cmd += ["--probe-diagnostics"]
        print("GPU probe", label, flush=True)
        with (probe_directory / (label + ".log")).open("x") as stream:
            child = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if child.returncode != 0 or not output.is_file():
            return dict(batch_size=batch, checkpoint_segments=segments, status="error", returncode=child.returncode,
                        log=str(probe_directory / (label + ".log")))
        return c.read_json(output)

    def write(**fields):
        c.save_json(c.FROZEN / "benchmark_probe.json", dict(runtime=runtime, manifest_sha256=fingerprint,
                    candidates=rows, memory_fraction_limit=config["memory_fraction_limit"], **fields))

    for batch, segments in itertools.product(config["batch_sizes"], config["checkpoint_segments"]):
        rows.append(candidate(batch, segments))
        write(passed=False, status="running")
    acceptable = [row for row in rows if row["status"] == "measured"
                  and row["total_fraction"] < config["memory_fraction_limit"]]
    if not acceptable:
        write(passed=False, status="failed")
        raise GateFailed("gpu_probe")
    best = min(acceptable, key=lambda row: row["step_seconds"])
    extra = candidate(best["batch_size"], best["checkpoint_segments"], extra=True)
    if extra["status"] != "measured" or extra["total_fraction"] >= config["memory_fraction_limit"]:
        write(passed=False, status="failed", diagnostics=extra)
        raise GateFailed("gpu_probe_diagnostics")
    steps = sum(stage["steps"] for stage in c.STAGES)
    holdout_times = sum(stage["steps"] // c.OPT["checkpoint_interval"] + 1 for stage in c.STAGES)
    boundaries = 2 * len(c.STAGES)
    saves = sum(stage["steps"] // c.OPT["checkpoint_interval"] for stage in c.STAGES)
    overhead = (holdout_times * extra["holdout_seconds"]
                + boundaries * (extra["broadband_holdout_seconds"] + extra["event_matching_seconds"])
                + extra["event_catalog_seconds"] + saves * extra["checkpoint_seconds"])
    base = steps * best["step_seconds"]
    estimate = dict(one_arm_base_s=base, three_arms_base_s=3*base, one_arm_with_diagnostics_s=base+overhead,
                    three_arms_with_diagnostics_s=3*(base+overhead),
                    extra_retry_forward_s=best["candidate_seconds"], representative_checkpoint_io_s=extra["checkpoint_seconds"],
                    basis="One warmed full 24-shot gradient plus one full 24-shot candidate; same FDTD dimensions in all bands.")
    write(passed=True, status="passed", selected=best, diagnostics=extra, estimate=estimate)
    return dict(selected=best, estimate=estimate)


def prepare():
    c.FROZEN.mkdir(exist_ok=True)
    if (c.FROZEN / "qc_report.json").exists():
        raise FileExistsError("frozen 已有 V4 验收记录，保留原归档")
    report = Report(None)
    try:
        report.state("unit_tests", "running")
        unit_tests_path = c.ROOT / "logs/unit_tests.xml"
        suite = ET.parse(unit_tests_path).find("testsuite")
        if suite is None:
            raise ValueError("缺少 pytest JUnit testsuite")
        counts = {key: int(suite.attrib[key]) for key in ("tests", "errors", "failures", "skipped")}
        report.check("unit_tests", dict(counts=counts, sha256=c.sha(unit_tests_path),
                                      file=str(unit_tests_path.relative_to(c.ROOT))),
                     counts["tests"] > 0 and all(counts[key] == 0 for key in ("errors", "failures", "skipped")))
        paths = c.source_paths()
        report.state("model", "running")
        models, model_qc, geometry_qc = c.load_models(paths)
        report.check("model", model_qc)
        report.check("geometry", geometry_qc)
        vmax = max(float(models["vp_true"].max()), c.BOUNDS[1])
        cfl = vmax * c.DT * math.sqrt(2) / c.DX
        report.check("cfl", dict(vmax_m_s=vmax, cfl=cfl, limit=6/7), cfl <= 6/7)
        master = c.ricker().astype(np.float32)
        waves, wave_report = c.source_wavelets(master)
        report.check("source_wavelets", dict(bands=wave_report), all(
            row["first_over_peak"] < QC["source_first_sample_limit"] and row["ppw"] >= QC["ppw_min"]
            for row in wave_report.values()))
        c.save_npz(c.FROZEN / "models_and_geometry.npz", **models)
        c.save_npz(c.FROZEN / "master_wavelet.npz", wavelet=master, t_s=c.time_axis(),
                   record_taper=c.record_taper(), source_taper=c.start_taper(c.time_axis(), c.CONFIG["wavelet"]["source_taper_s"]))
        device, runtime = c.init_device()
        report.values["runtime"] = runtime
        report.state("cross_grid_source", "running")
        source_report, dispersion = uniform_qc(models, paths, waves[c.STAGES[-1]["file"]], device)
        report.check("cross_grid_source", source_report, all(
            row["correlation"] > QC["uniform_correlation_min"]
            for row in source_report["direct_windows"] if row["offset_m"] != 0))
        report.state("dispersion", "recorded", **dispersion)
        report.state("pml", "running")
        report.state("replay", "running")
        save_bands(models, waves, master, device, report)
        artifacts = [c.FROZEN / name for name in ("models_and_geometry.npz", "master_wavelet.npz", "observed_master.npz")]
        artifacts += [c.FROZEN / "bands" / (stage["file"] + ".npz") for stage in c.STAGES]
        manifest = dict(**c.provenance(paths), runtime=runtime, wavelets=wave_report, model=model_qc,
                        geometry=geometry_qc, artifacts={str(p.relative_to(c.FROZEN)): c.sha(p) for p in artifacts})
        manifest_path = c.FROZEN / "manifest.json"
        c.save_json(manifest_path, manifest)
        fingerprint = c.sha(manifest_path)
        report.values["manifest_sha256"] = fingerprint
        report.state("cuda_microbatch", "running")
        micro = cuda_microbatch(device)
        report.check("cuda_microbatch", micro, max(micro["loss_relative_error"], micro["gradient_relative_error"])
                     < QC["microbatch_rel_tol"])
        torch.cuda.empty_cache()
        report.state("gpu_probe", "running")
        report.check("gpu_probe", gpu_probe(runtime, fingerprint))
        report.values.update(passed=True, status="passed")
        report.write()
    except BaseException as exc:
        for gate, row in report.values["gates"].items():
            if row["status"] == "running":
                report.values["gates"][gate] = dict(row, status="failed", error=str(exc))
        report.values.update(status="failed", error=str(exc))
        report.write()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-one", type=int, nargs=2, metavar=("BATCH", "SEGMENTS"))
    parser.add_argument("--probe-output", type=c.checked_path)
    parser.add_argument("--probe-diagnostics", action="store_true")
    args = parser.parse_args()
    if args.probe_one:
        probe_once(*args.probe_one, args.probe_output, diagnostics=args.probe_diagnostics)
    else:
        prepare()


if __name__ == "__main__":
    main()
