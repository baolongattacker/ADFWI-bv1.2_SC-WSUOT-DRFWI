"""全宽去水层 Marmousi-2 的 12 s 代表炮诊断，输出压力、照明和局部方向灵敏度。"""

import argparse
import os
from pathlib import Path
import subprocess
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import obspy
from scipy import fft
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import butter, sosfilt
from scipy.signal.windows import tukey
import torch

import run_sc_wsuot_imaging as imaging
from run_sc_wsuot_small import save_json, save_npz, sha256, wavelet


REPO = Path(__file__).resolve().parents[2]
DX, DT, NT, F0 = 12.5, .0009375, 12801, 6.
REFERENCE_CELLS = 96
CHECK_CELLS = 64
PILOT = np.array([0, 21, 42, 63, 84])
OFFSET_EDGES = [0, 2000, 5000, 8000, 12000, 17000]
CENTERS = dict(left_bottom=(2500., 3250.), center_bottom=(8500., 3250.),
               right_bottom=(14500., 3250.), center_shallow=(8500., 1250.))


def load_grid(paths):
    """读取 [x,z] SEG-Y，裁至原深度 500–3500 m；低通抽样后返回 [z,x] SI 数组。"""
    fields = []
    for path in paths:
        native = np.stack([trace.data for trace in obspy.read(str(path), format="segy")])
        if native.shape != (13601, 2801):
            raise ValueError(f"Unexpected shape in {path.name}: {native.shape}")
        # 在裁去水层后对模型做空间高斯低通，避免点抽样混叠和水层被平滑回物理域。
        crop = gaussian_filter(native[:, 400:], sigma=5., mode="nearest")
        fields.append(np.ascontiguousarray(crop[::10, ::10].T * 1000., dtype=np.float32))
        del native, crop
    return fields


def propagate(vp, rho, cfg, source_x, receiver_x, pulse, device):
    """输入 SI 模型、炮检格点和子波，返回 [炮,时间,道] 压力与 [z,x] 累计压力平方。"""
    survey = imaging.make_survey(dict(source_x=source_x, receiver_x=receiver_x), cfg, pulse)
    model = imaging.make_model(vp, rho, cfg, device)
    prop = imaging.make_propagator(model, survey, device, config=cfg)
    prop.record_velocity = False
    with torch.no_grad():
        fields = prop.forward(checkpoint_segments=0)
        pressure = fields["p"].cpu().numpy()
        illumination = fields["forward_wavefield_p"].cpu().numpy()
    if not np.isfinite(pressure).all() or not np.isfinite(illumination).all():
        raise RuntimeError("正演压力或源波场累计平方含非有限值")
    return pressure, illumination


def time_metrics(energy, t):
    """输入时间序列上的平方和，返回 10 s 后占比与能量分位时间，单位 s。"""
    cumulative = np.cumsum(energy, dtype=np.float64)
    total = float(cumulative[-1])
    if total <= 0:
        return dict(energy_dt=0., tail_10_to_12_fraction=None, t05_t50_t95_s=None)
    quantiles = t[np.searchsorted(cumulative, total * np.array([.05, .50, .95]))]
    tail = float(np.sum(energy[t >= 10.], dtype=np.float64))
    return dict(energy_dt=total * DT, tail_10_to_12_fraction=tail / total,
                t05_t50_t95_s=quantiles.tolist())


def wave_metrics(signal, groups, t):
    """统计每个偏移距箱的压力或 JδVp 平方能量、尾窗占比与时间分位。"""
    energy = np.square(signal)
    records = {}
    for name, mask in groups.items():
        energy_by_time = np.einsum("str,sr->t", energy, mask, dtype=np.float64)
        record = time_metrics(energy_by_time, t)
        record.update(traces=int(mask.sum()), energy_fraction_after_4p8_s=None)
        if record["energy_dt"] > 0:
            record["energy_fraction_after_4p8_s"] = float(energy_by_time[t >= 4.8].sum() / energy_by_time.sum())
        records[name] = record
    return records


def fk_diagnostic(dense):
    """由 25 m 道距炮集测量会折叠到 50 m 采样带内的 f-k 能量。"""
    frequency = fft.rfftfreq(NT, DT)
    rows = (frequency >= 1.5) & (frequency <= 11.)
    fx = fft.fftshift(fft.fftfreq(dense.shape[-1], 25.))
    tap_t = tukey(NT, .10).astype(np.float32)[:, None]
    tap_x = tukey(dense.shape[-1], .10).astype(np.float32)[None, :]
    spectra, metrics = [], []
    for pressure in dense:
        frequency_data = fft.rfft(pressure * tap_t * tap_x, axis=0)[rows]
        magnitude = np.abs(fft.fftshift(fft.fft(frequency_data, axis=1), axes=1)) ** 2
        spectra.append(magnitude)
        record = {}
        for name, inside in (("1p5_to_11_hz", np.ones(rows.sum(), dtype=bool)),
                             ("8_to_11_hz", frequency[rows] >= 8.)):
            power = magnitude[inside]
            record[name] = float(power[:, np.abs(fx) > .01].sum(dtype=np.float64)
                                 / max(power.sum(dtype=np.float64), 1.e-30))
        metrics.append(record)
    return frequency[rows], fx, np.stack(spectra), metrics


def candidate_arrivals(pressure, offset, t):
    """两档包络阈值拾取候选初至，输出 [炮,道] 秒及两档一致的标记。"""
    amplitude = np.sqrt(np.maximum(uniform_filter1d(pressure**2, round(.07 / DT), axis=1), 0.))
    peak = amplitude.max(axis=1, keepdims=True)
    # 排除明显早于最高速度传播且受包络平滑影响的样点，两阈值相差过大的道交人工复核。
    allowed = t[None, :, None] >= offset[:, None, :] / 4800. - .035
    picks = []
    for ratio in (.01, .03):
        crossed = (amplitude > ratio * peak) & allowed
        picks.append(np.where(crossed.any(axis=1), t[crossed.argmax(axis=1)], np.nan))
    return picks[0], np.isfinite(picks[1]) & (abs(picks[1] - picks[0]) <= .12)


def plot_diagnostics(out, x, z, t, pressure, source_x, candidate, valid, illumination, frequency, kx, fk):
    """绘制代表炮、空间采样频谱和源照明；诊断图同时保留原始数组。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    shot = 2
    clip = max(float(np.percentile(np.abs(pressure[shot]), 98.)), 1.e-15)
    image = axes[0].imshow(pressure[shot][::4], extent=(0, 17, 12, 0), aspect="auto",
                           cmap="RdBu_r", vmin=-clip, vmax=clip)
    axes[0].scatter(x[::4][valid[shot]] / 1000., candidate[shot][valid[shot]], s=2, c="k")
    axes[0].axhline(10, color="orange", lw=1.)
    axes[0].set(title=f"Shot x = {source_x[shot]/1000.:g} km", xlabel="Receiver x (km)", ylabel="Time (s)")
    fig.colorbar(image, ax=axes[0], shrink=.8, label="Pressure (solver units)")

    power = fk.sum(axis=0)
    spectrum = 10. * np.log10(np.maximum(power / power.max(), 1.e-8))
    image = axes[1].imshow(spectrum, extent=(kx[0], kx[-1], frequency[0], frequency[-1]),
                           origin="lower", aspect="auto", cmap="magma", vmin=-55, vmax=0)
    for sign in (-1, 1):
        axes[1].axvline(sign * .01, color="cyan", lw=.8, ls="--")
    axes[1].set(title="Dense receiver f-k spectrum", xlabel="Wavenumber (cycles/m)", ylabel="Frequency (Hz)")
    fig.colorbar(image, ax=axes[1], shrink=.8, label="Relative power (dB)")

    image = axes[2].imshow(np.log10(np.maximum(illumination / illumination.max(), 1.e-8)),
                           extent=(0, 17, z[-1]/1000., z[0]/1000.), aspect="auto", cmap="viridis")
    for cx, cz in CENTERS.values():
        axes[2].add_patch(plt.Circle((cx/1000., cz/1000.), .25, edgecolor="white", fill=False))
    axes[2].set(title="Source illumination and Vp probes", xlabel="x (km)", ylabel="Original depth (km)")
    fig.colorbar(image, ax=axes[2], shrink=.8, label="log10 relative pressure-squared sum")
    fig.savefig(out / "diagnostics.png", dpi=150)
    plt.close(fig)


def run(out, device):
    """执行全宽代表炮、空间采样与局部 Vp 中心差分，写入本次独立目录。"""
    start = time.monotonic()
    status = dict(pid=os.getpid(), host=os.uname().nodename, device=str(device),
                  gpu=torch.cuda.get_device_name(device), cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    save_json(out / "run_status.json", dict(status, state="running", phase="load_model"))
    model_dir = REPO / "examples/datasets/marmousi2_source"
    paths = [model_dir / name for name in ("vp_marmousi-ii.segy.gz", "density_marmousi-ii.segy.gz")]
    vp, rho = load_grid(paths)
    if (vp.shape != (241, 1361) or vp.min() < 1000. or vp.max() > 4800.
            or not np.isfinite(vp).all() or not np.isfinite(rho).all() or rho.min() <= 0.):
        raise ValueError("全宽模型形状、Vp 范围或密度无效")
    x, z = np.arange(1361) * DX, 500. + np.arange(241) * DX
    _, raw = wavelet(NT, DT, F0, t0=.45)
    t = np.arange(NT) * DT
    pulse = sosfilt(butter(8, [1.5, 11.], fs=1/DT, btype="bandpass", output="sos"), raw).astype(np.float32)
    f = fft.rfftfreq(65536, DT)
    e = abs(fft.rfft(pulse, 65536))**2
    f99 = float(f[np.searchsorted(e.cumsum(), .99 * e.sum())])
    ppw = 1000. / (DX * f99)
    if ppw < 6.:
        raise ValueError(f"源频谱采样不达标（{ppw:.3g} 点/波长）")
    cfg = dict(nx=1361, nz=241, dx_m=DX, dz_m=DX, dt_s=DT, nt=NT, source_f0_hz=F0,
               acquisition_z=6, vp_bound_m_s=[1000., 4800.], abc_type="split_pml", nabc=REFERENCE_CELLS,
               free_surface=False)
    all_source_m, receiver_m = np.arange(100, 17000, 200), np.arange(0, 17001, 50)
    shot_m = all_source_m[PILOT]
    source_x, receiver_x = (shot_m / DX).astype(int), (receiver_m / DX).astype(int)
    dense_x = np.arange(0, len(x), 2)
    np.testing.assert_array_equal(x[dense_x[::2]], receiver_m)
    np.testing.assert_array_equal(x[source_x], shot_m)
    offset = abs(shot_m[:, None] - receiver_m)
    groups = {f"{lo//1000}_{hi//1000}km": (offset >= lo) & (offset < hi)
              for lo, hi in zip(OFFSET_EDGES[:-1], OFFSET_EDGES[1:])}
    groups = dict(all=np.ones_like(offset, dtype=bool), **groups)

    save_json(out / "config.json", dict(cfg, proposal="B", model_z_origin_m=500., acquisition_depth_m=75.,
              all_source_m=all_source_m.tolist(), pilot_indices=PILOT.tolist(), receiver_m=receiver_m.tolist(),
              dense_receiver_spacing_m=25., record_s=12., source_delay_s=.45, source_band_hz=[1.5, 11.],
              source_bandpass_order=8, source_f99_hz=f99, source_fraction_through_3_hz=float(e[f<=3.].sum()/e.sum()),
              ppw_at_1000=ppw, cfl_axial=4800.*DT/DX, spatial_gaussian_sigma_native_cells=5.,
              vp_range_m_s=[float(vp.min()), float(vp.max())], rho_range_kg_m3=[float(rho.min()), float(rho.max())],
              region_centers_original_m=CENTERS, perturbation_radius_m=250., perturbation_fractions=[.01, .02],
              check_pml_cells=CHECK_CELLS, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
              software=dict(torch=torch.__version__, cuda=torch.version.cuda, obspy=obspy.__version__),
              input_sha256={str(p.relative_to(REPO)): sha256(p) for p in [*paths, Path(__file__).resolve(),
                  REPO / "ADFWI/propagator/acoustic_split_pml.py", REPO / "ADFWI/propagator/acoustic_propagator.py"]}))
    print(f"模型 [z,x]={vp.shape}，V_p={vp.min():.1f}–{vp.max():.1f} m/s，f99={f99:.3f} Hz，炮点 {shot_m.tolist()} m", flush=True)

    save_json(out / "run_status.json", dict(status, state="running", phase="pilot_forward"))
    dense, illumination = propagate(vp, rho, cfg, source_x, dense_x, pulse, device)
    pressure = np.ascontiguousarray(dense[:, :, ::2])
    frequency, kx, fk, fk_metrics = fk_diagnostic(dense)
    del dense
    check, _ = propagate(vp, rho, dict(cfg, nabc=CHECK_CELLS), source_x, receiver_x, pulse, device)
    difference = check - pressure
    del check
    metrics = dict(pressure=wave_metrics(pressure, groups, t),
                   pml_difference_energy=wave_metrics(difference, groups, t),
                   fk_outside_50m_nyquist_by_shot=[dict(shot_x_m=int(sx), **record)
                                                 for sx, record in zip(shot_m, fk_metrics)])
    for label, error in metrics["pml_difference_energy"].items():
        baseline = metrics["pressure"][label]
        error["relative_l2"] = float(np.sqrt(error["energy_dt"] / baseline["energy_dt"])) if baseline["energy_dt"] else None
        base_tail = baseline["energy_dt"] * (baseline["tail_10_to_12_fraction"] or 0.)
        diff_tail = error["energy_dt"] * (error["tail_10_to_12_fraction"] or 0.)
        error["relative_l2_10_to_12_s"] = float(np.sqrt(diff_tail / base_tail)) if base_tail else None
    low = sosfilt(butter(8, 5., fs=1/DT, output="sos"), pressure, axis=1).astype(np.float32)
    arrivals, valid = candidate_arrivals(low, offset, t)
    del low, difference
    metrics["first_arrival_candidates_5hz"] = {
        key: dict(total=int(mask.sum()), agreement=int((mask & valid).sum()),
                  median_first_s=float(np.median(arrivals[mask & valid])) if (mask & valid).any() else None)
        for key, mask in groups.items()}
    save_npz(out / "pilot.npz", x_m=x, original_z_m=z, t_s=t, vp_m_s=vp, rho_kg_m3=rho,
             shot_m=shot_m, receiver_m=receiver_m, offset_m=offset, wavelet=pulse, pressure=pressure,
             first_candidate_s=arrivals, first_two_thresholds_agree=valid, source_illumination=illumination,
             fk_frequency_hz=frequency, fk_wavenumber_cycles_m=kx, fk_dense_power=fk)
    save_json(out / "pilot_qc.json", metrics)
    plot_diagnostics(out, x, z, t, pressure, shot_m, arrivals, valid, illumination, frequency, kx, fk)
    print(f"代表炮、f-k 与边界对照已保存，耗时 {time.monotonic()-start:.1f} s", flush=True)

    xx, zz = np.meshgrid(x, z)
    sensitivities = {}
    for label, (cx, cz) in CENTERS.items():
        save_json(out / "run_status.json", dict(status, state="running", phase="local_jacobian", region=label))
        distance = np.hypot(xx - cx, zz - cz)
        window = (.5 * (1. + np.cos(np.pi * np.minimum(distance / 250., 1.)))).astype(np.float32)
        direction = vp * window
        derivatives = []
        for fraction in (.01, .02):
            plus, _ = propagate(vp + fraction * direction, rho, cfg, source_x, receiver_x, pulse, device)
            minus, _ = propagate(vp - fraction * direction, rho, cfg, source_x, receiver_x, pulse, device)
            derivatives.append((plus - minus) / (2. * fraction))
            del plus, minus
        derivative, second = derivatives
        norm = float(np.linalg.norm(derivative.ravel()))
        linearity = float(np.linalg.norm((second - derivative).ravel()) / max(norm, 1.e-30))
        record = dict(linearity_relative_l2=linearity, linearity_passed=norm > 0. and linearity < .05,
                      source_illumination_average_per_shot=float((illumination * window).sum() / window.sum() / len(PILOT)),
                      by_offset=wave_metrics(derivative, groups, t))
        tail_error = wave_metrics(second - derivative, groups, t)
        for key, entry in record["by_offset"].items():
            tail = entry["energy_dt"] * (entry["tail_10_to_12_fraction"] or 0.)
            error = tail_error[key]["energy_dt"] * (tail_error[key]["tail_10_to_12_fraction"] or 0.)
            entry["tail_linearity_relative_l2"] = float(np.sqrt(error / tail)) if tail else None
        sensitivities[label] = record
        save_npz(out / f"jacobian_{label}.npz", direction_m_s=direction, jacobian_direction=derivative)
        save_json(out / "sensitivity_qc.json", sensitivities)
        print(f"{label} 中心差分线性差异 {linearity:.3%}，10–12 s 能量比例 "
              f"{record['by_offset']['all']['tail_10_to_12_fraction']}", flush=True)
        del derivatives, derivative, second

    summary = dict(metrics, jacobian=sensitivities, elapsed_s=time.monotonic()-start,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   interpretation="5-shot local diagnostics; first picks and deep sensitivity time quantiles are candidate windows, not event identification or inversion weights",
                   sampling_f_k_meaning="fraction of 25 m sampled spectrum outside the 50 m receiver Nyquist band; finite aperture and taper leakage apply",
                   boundary_meaning="64 vs 96 cell truth-only pressure comparison; separate PML acceptance pending")
    save_json(out / "summary.json", summary)
    save_json(out / "run_status.json", dict(status, state="completed", phase="report", elapsed_s=summary["elapsed_s"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = args.out.resolve()
    try:
        torch.set_num_threads(2)
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        run(out, device)
    except Exception:
        save_json(out / "run_status.json", dict(state="failed", pid=os.getpid(), error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
