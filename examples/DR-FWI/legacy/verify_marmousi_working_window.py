"""全宽 Marmousi-2 前两步：冻结双网格输入，验收实际数据窗内的 Split-PML 波形和梯度。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import butter, correlate, resample_poly, sosfilt
import torch

from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
from run_sc_wsuot_imaging import make_model, make_propagator, make_survey
from run_sc_wsuot_small import save_json, save_npz, sha256
from verify_marmousi_cpml import gradient_metrics


REPO = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).resolve().parent / "data/marmousi_cpml_qc/full-20261208-195744"
DT_FINE = .0009375
HOLDOUT = (8, 19, 32, 44, 57, 71, 80)
PRESET = {25.: (3, 5), 12.5: (8, 11)}
BATCH = 2


def filter_band(value, high, axis):
    """从冻结 1.5–11 Hz 压力或子波派生同相位低通频段。"""
    if high == 11:
        return value.copy()
    sos = butter(8, high, fs=1/DT_FINE, output="sos")
    return sosfilt(sos, value, axis=axis).astype(np.float32)


def coarsen(vp, rho):
    """由同一物理域的 12.5 m 模型构造 25 m 等效体压缩率与密度，并恢复 SI Vp。"""
    inverse_bulk = gaussian_filter(1. / (rho * vp**2), .85, mode="nearest")[::2, ::2]
    density = gaussian_filter(rho, .85, mode="nearest")[::2, ::2]
    velocity = np.sqrt(1. / (density * inverse_bulk))
    return np.ascontiguousarray(velocity, dtype=np.float32), np.ascontiguousarray(density, dtype=np.float32)


def window_config(t, offsets, shot_m, observed):
    """冻结 [炮,时间,道] 振幅窗、有效道及归一化后使用的权重。"""
    # 12 s 主时间轴上定义同一个窗；10 s 试验截断此窗，保留仍存在的晚时信号。
    begin = np.where(offsets >= 8000., 8., 9.)
    taper = .5 * (1. + np.cos(np.pi * np.clip((t[None, :, None] - begin[:, None, :]) / (12.-begin[:, None, :]), 0., 1.)))
    taper = taper.astype(np.float32)
    nt10 = np.searchsorted(t, 10., side="right")
    peak = np.max(np.abs(observed[:, :nt10] * taper[:, :nt10]), axis=1)
    eligible = offsets < 12000.
    floors = .01 * np.array([np.median(p[m]) for p, m in zip(peak, eligible)])
    good = eligible & (peak > floors[:, None])
    # 全道常数降权放在逐道目标之后，防止被 WS-dUOT 的逐道峰值归一化抵消。
    edge_weight = np.where((shot_m < 400.) | (shot_m > 16600.), .5, 1.).astype(np.float32)
    return taper, good, np.broadcast_to(edge_weight[:, None], offsets.shape).copy()


def spectrum(pulse, dt):
    """返回实际离散子波峰值、累计能量 f99 和 1000 m/s 下网格筛选量。"""
    frequencies = np.fft.rfftfreq(65536, dt)
    power = np.abs(np.fft.rfft(pulse, n=65536))**2
    return float(frequencies[power.argmax()]), float(frequencies[np.searchsorted(power.cumsum(), .99*power.sum())])


def prepare(out):
    """从通过有效窗检查的厚参考冻结五炮压力、双网格模型、子波、采集与数据窗。"""
    out.mkdir(parents=True, exist_ok=True)
    status = json.loads((REFERENCE / "reference_qc.json").read_text())
    if not all(status[name]["passed"] for name in ("truth", "start")):
        raise RuntimeError("冻结真值或起点参考尚未收敛")
    with np.load(REFERENCE / "inputs.npz") as archive:
        raw = dict(archive)
    with np.load(REFERENCE / "reference_truth.npz") as archive:
        pressure = archive["pressure"]
    provenance = {}
    sums = (REFERENCE / "inputs.npz", REFERENCE / "reference_truth.npz", REFERENCE / "reference_start.npz",
            REFERENCE / "reference_qc.json", Path(__file__).resolve(),
            REPO / "ADFWI/fwi/misfit/ws_duot.py", REPO / "ADFWI/propagator/acoustic_split_pml.py",
            REPO / "ADFWI/propagator/acoustic_propagator.py")
    for dx, bands in PRESET.items():
        coarse = dx == 25.
        dt = DT_FINE * (2 if coarse else 1)
        vp, rho = coarsen(raw["vp"], raw["rho"]) if coarse else (raw["vp"], raw["rho"])
        start = coarsen(raw["start"], raw["rho"])[0] if coarse else raw["start"]
        z = raw["z"][::2] if coarse else raw["z"]
        x = raw["x"][::2] if coarse else raw["x"]
        t = raw["t"][::2] if coarse else raw["t"]
        sx = np.rint(raw["shot_m"] / dx).astype(int)
        rx = np.rint(raw["receiver_m"] / dx).astype(int)
        np.testing.assert_array_equal(x[sx], raw["shot_m"])
        np.testing.assert_array_equal(x[rx], raw["receiver_m"])
        np.testing.assert_equal(z[round(75/dx)], 575.)
        offsets = abs(raw["shot_m"][:, None] - raw["receiver_m"])
        case = dict(vp=vp, rho=rho, start=start, x=x, z=z, t=t, source_x=sx, receiver_x=rx,
                    shot_m=raw["shot_m"], receiver_m=raw["receiver_m"], offset=offsets)
        profiles = {}
        for high in bands:
            pulse, obs = filter_band(raw["pulse"], high, 0), filter_band(pressure, high, 1)
            if coarse:
                pulse = resample_poly(pulse, 1, 2) / 4.
                obs = resample_poly(obs, 1, 2, axis=1)
            taper, good, weight = window_config(t, offsets, raw["shot_m"], obs)
            peak, f99 = spectrum(pulse, dt)
            ppw = 1000./(dx*f99)
            if ppw < 6. or pulse.shape != t.shape or obs.shape != (len(sx), len(t), len(rx)):
                raise ValueError(f"{dx} m {high} Hz 频散门槛或炮集维度未通过")
            case.update({f"pulse_{high}": pulse, f"obs_{high}": obs, f"taper_{high}": taper,
                         f"use_{high}": good, f"weight_{high}": weight})
            profiles[str(high)] = dict(peak_hz=peak, f99_hz=f99, min_ppw=ppw,
                                      retained_lt10=int((good & (offsets < 10000.)).sum()), retained_lt12=int(good.sum()))
        label = "coarse" if coarse else "fine"
        save_npz(out / f"{label}_inputs.npz", **case)
        provenance[label] = dict(dx_m=dx, dt_s=dt, grid=list(vp.shape), bands=profiles,
                                 archive_sha256=sha256(out / f"{label}_inputs.npz"))
    save_json(out / "frozen_config.json", dict(grids=provenance, pilot_shots_m=raw["shot_m"].tolist(),
              full_shots_m=np.arange(100, 17000, 200).tolist(), holdout_shot_indices=HOLDOUT, receivers=341,
              acquisition_depth_m=75., pilot_microbatch=BATCH, thick_fine_truth_cells=status["truth"]["cells"],
              thick_fine_start_cells=status["start"]["cells"],
              start="reuse Step 1 CPML archive, Gaussian sigma=300 m; fixed density",
              coarse_material_filter_fine_cells=.85, short_record_s=10., long_record_s=12.,
              window="cosine to zero at 12 s; starts at 8 s at >=8 km and 9 s otherwise",
              weak_threshold="1% of eligible per-shot median observed peak inside the tapered 0–10 s record",
              weights="0.5 for x <400 or x>16600 m; 1 elsewhere; applied after trace loss",
              files={str(p): sha256(p) for p in sums}, torch=torch.__version__, cuda=torch.version.cuda,
              git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO).strip()))


def make_op(case, vp, pulse, cfg, cells, device, *, trainable):
    """用现有 Split-PML 构造网格；参考速度固定 4800 m/s。"""
    run_cfg = dict(cfg, nt=len(pulse), nabc=cells)
    model = make_model(vp, case["rho"], run_cfg, device, trainable=trainable)
    survey = make_survey(case, run_cfg, pulse)
    op = make_propagator(model, survey, device, config=run_cfg)
    op.record_velocity = False
    return op


def pressure(case, vp, pulse, cfg, cells, device):
    """无梯度压力正演，输出 [炮,时间,道]。"""
    op = make_op(case, vp, pulse, cfg, cells, device, trainable=False)
    with torch.no_grad():
        p = op.forward(checkpoint_segments=0)["p"].cpu().numpy()
    if not np.isfinite(p).all():
        raise ValueError("波形含非有限值")
    return p


def wave_qc(case, high, a, b, threshold):
    """按炮和有效偏移窗评价参考与候选压力；掩码、余弦窗固定。"""
    t, off = case["t"], case["offset"]
    good, taper = case[f"use_{high}"], case[f"taper_{high}"]
    a, b = a*taper, b*taper
    rows = []
    for i, shot in enumerate(case["shot_m"]):
        for name, lo, hi, start, stop in (("lt10", 0., 10000., 0., 10.), ("lt12", 0., 12000., 0., 10.),
                                          ("10_12km", 10000., 12000., 0., 10.),
                                          ("8_12km_8_10s", 8000., 12000., 8., 10.),
                                          ("lt12_10_12s", 0., 12000., 10., 12.)):
            mask = good[i] & (off[i] >= lo) & (off[i] < hi)
            if not mask.any():
                continue
            sample = (t >= start) & (t < stop)
            ref = b[i][np.ix_(sample, mask)]
            residual = a[i][np.ix_(sample, mask)] - ref
            amp = float(np.linalg.norm(ref.astype(np.float64)))
            err = float(np.linalg.norm(residual.astype(np.float64)))
            ratio = err / amp if amp > 1.e-20 else None
            rows.append(dict(shot_m=float(shot), window=name, traces=int(mask.sum()), reference_l2=amp,
                             residual_l2=err, relative_l2=ratio, passed=ratio is not None and ratio < threshold))
    flags = {key: all(row["passed"] for row in rows if row["window"] in windows)
             for key, windows in {"lt10": ("lt10",), "lt12": ("lt12", "10_12km", "8_12km_8_10s")}.items()}
    return dict(threshold=threshold, passed=flags, rows=rows)


def arrival_qc(observed, replay, case, high, dt):
    """双阈值候选拾取后用局部初至窗测走时；弱道或匹配失败计入未解决。"""
    t, off = case["t"], case["offset"]
    peak_hz, _ = spectrum(case[f"pulse_{high}"], dt)
    period = 1./peak_hz
    amplitude = np.sqrt(np.maximum(uniform_filter1d(observed**2, max(3, round(.07/dt)), axis=1), 0.))
    max_amp = amplitude.max(axis=1, keepdims=True)
    eligible = t[None, :, None] >= off[:, None, :] / 4800. - .035
    picks = []
    for frac in (.01, .03):
        crossing = (amplitude > frac*max_amp) & eligible
        picks.append(np.where(crossing.any(axis=1), t[crossing.argmax(axis=1)], np.nan))
    valid = (abs(picks[1]-picks[0]) <= .12) & case[f"use_{high}"]
    lag = np.full(off.shape, np.nan)
    for i, j in np.argwhere(valid):
        start, stop = np.searchsorted(t, [max(0., picks[0][i,j]-.5*period), picks[0][i,j]+2.*period])
        a, b = observed[i, start:stop, j], replay[i, start:stop, j]
        if len(a) < 5:
            continue
        taper = np.hanning(len(a))
        a, b = a*taper, b*taper
        norm = np.linalg.norm(a)*np.linalg.norm(b)
        if not norm > 1.e-20:
            continue
        cc = correlate(b, a, method="fft") / norm
        shift = min(round(.5*period/dt), len(a)-1)
        mid = len(a)-1
        segment = cc[mid-shift:mid+shift+1]
        idx = int(segment.argmax())
        if segment[idx] >= .60 and 0 < idx < len(segment)-1:
            lag[i,j] = (idx-shift)*dt
    report = {}
    for lo, hi in ((0, 5), (5, 8), (8, 10), (10, 12)):
        mask = (off >= lo*1000.) & (off < hi*1000.)
        good_lags = abs(lag[mask & np.isfinite(lag)])
        result = dict(total=int(mask.sum()), reliable_pick=int((mask & valid).sum()), matched=len(good_lags),
                      median_ms=float(np.median(good_lags)*1000.) if len(good_lags) else None,
                      p90_ms=float(np.percentile(good_lags,90)*1000.) if len(good_lags) else None,
                      unresolved_half_cycle_fraction=float(1.-np.sum(good_lags < .5*period)/mask.sum()))
        report[f"{lo}_{hi}km"] = result
    return dict(peak_hz=peak_hz, half_cycle_s=.5*period, bins=report,
                use="同频带跨网格回放诊断；正式切档在独立留出炮按下一档观测频谱重复")


def wavestep(case, cfg, high, out, frozen, device, fine_prior):
    """分别检查同网格厚参考及候选边界，并独立记录粗细网格残差。"""
    fine = cfg["dx_m"] == 12.5
    pulse = case[f"pulse_{high}"]
    obs = case[f"obs_{high}"]
    references = {}
    reference_cells = {}
    ref_qc = {}
    if fine:
        references["truth"] = obs
        with np.load(REFERENCE / "reference_start.npz") as archive:
            references["start"] = filter_band(archive["pressure"], high, 1)
        reference_cells = dict(truth=frozen["thick_fine_truth_cells"], start=frozen["thick_fine_start_cells"])
        for name, earlier in fine_prior.items():
            ref_qc[name] = wave_qc(case, high, filter_band(earlier, high, 1), references[name], .0025)
            ref_qc[name]["cells"] = reference_cells[name]
    else:
        for name, field in (("truth", "vp"), ("start", "start")):
            previous = pressure(case, case[field], pulse, cfg, 112, device)
            comparisons = {}
            for cells in (160, 224):
                print(f"25 m {high} Hz {name} 厚参考 {cells} 格", flush=True)
                current = pressure(case, case[field], pulse, cfg, cells, device)
                comparisons[str(cells)] = wave_qc(case, high, previous, current, .0025)
                if comparisons[str(cells)]["passed"]["lt12"]:
                    break
                previous = current
            references[name], reference_cells[name] = current, cells
            ref_qc[name] = dict(cells=cells, comparisons=comparisons,
                                passed=comparisons[str(cells)]["passed"]["lt12"])
        ref_qc["cross_grid"] = dict(waveforms=wave_qc(case, high, references["truth"], obs, .01),
                                    first_arrivals=arrival_qc(obs, references["truth"], case, high, cfg["dt_s"]),
                                    interpretation="includes medium discretization and time/space sampling differences")
    save_npz(out / f"reference_{high}.npz", **references)
    save_json(out / f"reference_{high}.json", ref_qc)

    candidates = {}
    for cells in ((64,) if fine else (32, 48)):
        rows = {}
        for name, field in (("truth", "vp"), ("start", "start")):
            p = pressure(case, case[field], pulse, cfg, cells, device)
            rows[name] = wave_qc(case, high, p, references[name], .01)
        candidates[cells] = rows
        save_json(out / f"waveform_{high}_{cells}.json", rows)
        print(f"{cfg['dx_m']:g} m {high} Hz split {cells} 波形 "
              f"{[(name, value['passed']) for name, value in rows.items()]}", flush=True)
        if not fine and all(row["passed"]["lt12"] for row in rows.values()):
            break
    return reference_cells["start"], ref_qc, candidates


def loss_vectors(syn, obs, taper, mask, dt, ws):
    """返回 [炮,道] L2 和 WS-dUOT；时间窗作用于波形，整道权重随后作用于损失。"""
    syn, obs = syn*taper, obs*taper
    energy = (syn-obs).square().sum(dim=1)*dt
    active = mask & (energy > 0.)
    l2 = torch.where(active, torch.where(active, energy, 1.).sqrt(), 0.)
    return l2, ws.trace_losses(syn, obs)


def gradient_cases(case, cfg, high, cells, horizons, device, *, reference=False):
    """实际两炮微批和一炮尾批，分离出两个偏移子集的物理 Vp 数据梯度。"""
    dt, t = cfg["dt_s"], case["t"]
    pulse = case[f"pulse_{high}"]
    spectrum_hz = (max(1.5, high*.55), high*.8, float(high))
    ws_params = Misfit_WS_dUOT.calibrate_time_params(dt, len(t), spectrum_hz)
    mask_cpu = case[f"use_{high}"]
    offsets = case["offset"]
    reducer = case[f"weight_{high}"]
    subs = (("lt10", offsets < 10000.), ("10_12km", offsets >= 10000.))
    keys = [(seconds, loss, group) for seconds in horizons for loss in ("l2", "ws_duot") for group, _ in subs]
    arrays = {key: np.zeros(case["start"].shape, dtype=np.float64) for key in keys}
    totals = dict.fromkeys(keys, 0.)
    convergence = {}
    max_nt = int(np.searchsorted(t, max(horizons), side="right"))
    op = make_op(case, case["start"], pulse[:max_nt], cfg, cells, device, trainable=True)
    model = op.model
    taper = torch.as_tensor(case[f"taper_{high}"][:, :max_nt], device=device)
    observed = torch.as_tensor(case[f"obs_{high}"][:, :max_nt], device=device)
    for begin in range(0, len(case["shot_m"]), BATCH):
        ids = np.arange(begin, min(begin+BATCH, len(case["shot_m"])))
        if not mask_cpu[ids].any():
            continue
        mask = torch.as_tensor(mask_cpu[ids], device=device)
        ws = Misfit_WS_dUOT(dt, **ws_params, max_iter=512, tolerance=1.e-5, chunk_size=128,
                            trace_mask=mask, pre_trace_normalize=True, trace_normalize=False, cache_observed=False)
        p = op.forward(shot_index=ids, checkpoint_segments=128 if reference else 64)["p"]
        # 先在压力域计算各目标的伴随源，再独立反传；保留原始 Vp 梯度，避免混入 TV 或照明。
        objectives = []
        for seconds in horizons:
            nt = int(np.searchsorted(t, seconds, side="right"))
            leaf = p[:, :nt].detach().requires_grad_()
            terms = loss_vectors(leaf, observed[ids, :nt], taper[ids, :nt], mask, dt, ws)
            convergence[f"{begin}_{seconds:g}s"] = dict(iterations=ws.last_iterations, residual_s2=ws.last_residual)
            for loss, values in zip(("l2", "ws_duot"), terms):
                for group, subset in subs:
                    weights = torch.as_tensor((reducer*subset)[ids], device=device)
                    if not (weights * mask).any():
                        continue
                    objective = (values * weights).sum()
                    if not torch.isfinite(objective):
                        raise RuntimeError(f"{loss} {high} Hz {group} 目标值非有限")
                    key = seconds, loss, group
                    objectives.append((key, leaf, objective))
        for index, (key, leaf, objective) in enumerate(objectives):
            source, = torch.autograd.grad(objective, leaf, retain_graph=True)
            model.vp.grad = None
            p[:, :source.shape[1]].backward(source, retain_graph=index+1 < len(objectives))
            arrays[key] += model.vp.grad.detach().cpu().numpy()
            totals[key] += float(objective.detach())
        del p, objectives
        print(f"{cfg['dx_m']:g} m {high} Hz {cells} 格梯度 微批 {ids.tolist()} 完成", flush=True)
    for seconds in horizons:
        for loss in ("l2", "ws_duot"):
            keys = [(seconds, loss, group) for group, _ in subs]
            arrays[seconds, loss, "lt12"] = sum(arrays[key] for key in keys)
            totals[seconds, loss, "lt12"] = sum(totals[key] for key in keys)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise RuntimeError("物理 Vp 梯度含非有限值")
    return arrays, dict(ws_params=ws_params, sinkhorn=convergence,
                        losses={f"{s:g}s_{l}_{g}": v for (s,l,g),v in totals.items()})


def check_gradients(case, candidate, reference):
    """评价边界及截断对全域、底部和同物理宽度的左右侧翼梯度的影响。"""
    x, z = np.meshgrid(case["x"], case["z"])
    regions = dict(full=np.ones(x.shape, dtype=bool), bottom500=z >= 3000.,
                   left100=x < 100., right100=x > x.max()-100.)
    tests = {}
    for kind in ("l2", "ws_duot"):
        for group in ("lt10", "10_12km", "lt12"):
            short, long = candidate[10., kind, group], candidate[12., kind, group]
            tests[f"{kind}_{group}"] = dict(boundary_at_10=gradient_metrics(short, reference[10., kind, group], regions),
                                           duration=gradient_metrics(short, long, regions))
    return tests


def run_grid(root, label, device, identity):
    """完成一套物理网格的前两步诊断，无 Adam 更新。"""
    out = root / label
    frozen = json.loads((root / "frozen_config.json").read_text())
    setup = frozen["grids"][label]
    archive = root / f"{label}_inputs.npz"
    if sha256(archive) != setup["archive_sha256"]:
        raise RuntimeError("冻结输入指纹不符")
    with np.load(archive) as packed:
        case = dict(packed)
    dx, dt = setup["dx_m"], setup["dt_s"]
    nz, nx = case["vp"].shape
    cfg = dict(nx=nx, nz=nz, dx_m=dx, dz_m=dx, dt_s=dt, acquisition_z=round(75/dx),
               source_f0_hz=6., free_surface=False, abc_type="split_pml", vp_bound_m_s=[1000., 4800.])
    fine_prior = {}
    if label == "fine":
        save_json(out / "run_status.json", dict(identity, state="running", phase="windowed_reference"))
        fine_prior["truth"] = pressure(case, case["vp"], case["pulse_11"], cfg, 160, device)
        fine_prior["start"] = pressure(case, case["start"], case["pulse_11"], cfg, 224, device)
    work = {}
    for high in PRESET[dx]:
        save_json(out / "run_status.json", dict(identity, state="running", phase="waveform", high_hz=high))
        reference_cells, reference_qc, candidates = wavestep(case, cfg, high, out, frozen, device, fine_prior)
        work[high] = reference_cells, reference_qc, candidates
    del fine_prior
    result = {}
    for high, (reference_cells, reference_qc, candidates) in work.items():
        save_json(out / "run_status.json", dict(identity, state="running", phase="masked_gradient_reference", high_hz=high))
        base, base_info = gradient_cases(case, cfg, high, reference_cells, (10.,), device, reference=True)
        save_npz(out / f"gradient_ref_{high}.npz", **{f"{s:g}s_{l}_{g}": v for (s,l,g),v in base.items()})
        result[high] = {}
        for cells in candidates:
            save_json(out / "run_status.json", dict(identity, state="running", phase="masked_gradient_candidate",
                                                    high_hz=high, cells=cells))
            vals, info = gradient_cases(case, cfg, high, cells, (10., 12.), device)
            tests = check_gradients(case, vals, base)
            save_npz(out / f"gradient_{high}_{cells}.npz", **{f"{s:g}s_{l}_{g}": v for (s,l,g),v in vals.items()})
            save_json(out / f"gradient_{high}_{cells}.json", dict(reference=base_info, candidate=info, tests=tests))
            use = "lt12" if label == "coarse" else "lt10"
            wave_pass = all(model["passed"][use] for model in candidates[cells].values())
            thick_pass = all(reference_qc[k]["passed"][use] if label == "fine" else reference_qc[k]["passed"]
                             for k in ("truth", "start"))
            grad_pass = all(region["passed"] for loss in ("l2", "ws_duot")
                            for check in tests[f"{loss}_{use}"].values() for region in check.values())
            result[high][cells] = dict(thick_reference_passed=thick_pass, waveform_passed=wave_pass,
                                       gradient_and_duration_passed=grad_pass, passed=thick_pass and wave_pass and grad_pass)
            save_json(out / "summary.json", dict(stage="steps_1_2", preferred_scope=use, bands=result))
            if result[high][cells]["passed"]:
                break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "coarse", "fine"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.out.resolve()
    if args.action == "prepare":
        if (root / "frozen_config.json").exists():
            raise FileExistsError("本目录已有冻结配置")
        prepare(root)
        return
    out = root / args.action
    out.mkdir()
    torch.cuda.set_device(args.device)
    identity = dict(pid=os.getpid(), host=os.uname().nodename, visible_gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                    device=args.device)
    started = time.monotonic()
    try:
        result = run_grid(root, args.action, args.device, identity)
        passed = all(any(item["passed"] for item in band.values()) for band in result.values())
        save_json(out / "run_status.json", dict(identity, state="completed", passed=passed,
                                                elapsed_s=time.monotonic()-started))
    except Exception:
        save_json(out / "run_status.json", dict(identity, state="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
