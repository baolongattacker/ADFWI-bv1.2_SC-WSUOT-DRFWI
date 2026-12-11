"""V3-P0 诊断。check_only 回放冻结输入，full 增加区域、事件和梯度诊断。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate, find_peaks, hilbert
import torch

import common as c

OBJECTIVES = ("j_ws", "j_l2", "loss")
EVENT_CODES = {"reliable": 0, "record_boundary": 1, "no_variance": 2, "search_boundary": 3,
               "low_correlation": 4, "ambiguous": 5, "no_band_energy": 6}


def single_event(prediction, reference, offset, dt, f_peak, ntrain, output_path):
    """复算 V2 主包络匹配 [炮,道]，时移单位秒，输出仅写入指定 V3 路径。"""
    observed = np.abs(hilbert(reference, axis=1))
    predicted = np.abs(hilbert(prediction, axis=1))
    max_lag, half_window = round(1 / dt), round(2 / (dt * f_peak))
    lag = np.full(offset.shape, np.nan)
    score = np.full_like(lag, np.nan)
    edge = np.zeros_like(lag, dtype=bool)
    centers = np.empty_like(lag)
    nt = reference.shape[1]
    for s, r in np.ndindex(offset.shape):
        ref, pred = observed[s, :, r], predicted[s, :, r]
        center = int(ref.argmax())
        centers[s, r] = center * dt
        left, right = max(0, center - half_window), min(nt, center + half_window + 1)
        lo, hi = max(0, left - max_lag), min(nt, right + max_lag)
        event, search = ref[left:right].astype(np.float64), pred[lo:hi].astype(np.float64)
        cumulative = np.r_[0.0, np.cumsum(search ** 2)]
        norms = np.sqrt(np.maximum(cumulative[len(event):] - cumulative[:-len(event)], 0.0)) * np.linalg.norm(event)
        if not (norms > 0.0).any():
            continue
        correlation = np.divide(correlate(search, event, mode="valid", method="fft"), norms,
                                out=np.full_like(norms, -np.inf), where=norms > 0.0)
        index = int(correlation.argmax())
        lag[s, r] = (lo + index - left) * dt
        score[s, r] = min(1.0, float(correlation[index]))
        edge[s, r] = index in (0, len(correlation) - 1)
    np.savez(output_path, lag_s=lag, chi=2 * f_peak * np.abs(lag), envelope_correlation=score,
             search_edge=edge, observed_packet_center_s=centers, offset_m=offset)
    return c.v2.summarize_cycle_skip(lag, score, edge, offset, dt, f_peak, ntrain)


def observed_windows(reference, envelope, dt, f_peak, band_hz):
    """从观测 [炮,时间,道] 固定事件窗，中心/边界为样点，有效频率为 Hz。"""
    half = round(1 / (dt * f_peak))
    min_gap = round(2 / (dt * f_peak))
    length = 2 * half + 1
    nfft = 8 * length
    freq = np.fft.rfftfreq(nfft, dt)
    band = (freq >= band_hz[0]) & (freq <= band_hz[1])
    taper = np.hanning(length)
    catalog = []
    for shot, receiver in np.ndindex(reference.shape[0], reference.shape[2]):
        trace = envelope[shot, :, receiver]
        peak = float(trace.max())
        if peak < 1e-12:
            continue
        events, _ = find_peaks(trace, height=0.1 * peak, distance=min_gap)
        for center in events:
            left, right = int(center - half), int(center + half + 1)
            effective_frequency = 0.0
            if left >= 0 and right <= len(trace):
                # 用加窗观测波形的频带内功率谱质心定义局部有效频率。
                window = reference[shot, left:right, receiver].astype(np.float64)
                power = np.abs(np.fft.rfft((window - window.mean()) * taper, nfft)[band]) ** 2
                if power.sum() > 0:
                    effective_frequency = float(np.dot(freq[band], power) / power.sum())
            catalog.append((shot, receiver, int(center), left, right, effective_frequency))
    dtype = [(name, np.int32) for name in ("shot", "receiver", "center", "left", "right")]
    return np.array(catalog, dtype=dtype + [("f_eff_hz", np.float64)])


def match_event(observed, predicted, left, right, dt, f_peak, f_eff, settings=c.DIAG):
    """用包络 Pearson 相关匹配单窗。正时移（秒）表示合成较晚。"""
    def result(reason, lag=None, peak=None, second=None):
        return dict(reason=reason, lag_s=lag, correlation=peak, second_peak=second,
                    chi=2 * f_eff * abs(lag) if reason == "reliable" else None)

    if left < 0 or right > len(observed):
        return result("record_boundary")
    event = observed[left:right].astype(np.float64)
    event -= event.mean()
    if event.std() < 1e-12:
        return result("no_variance")
    if f_eff <= 0:
        return result("no_band_energy")
    max_lag = round(settings["event_max_search_lag_s"] / dt)
    lo, hi = max(0, left - max_lag), min(len(predicted), right + max_lag)
    search = predicted[lo:hi].astype(np.float64)
    length = len(event)
    if len(search) < length:
        return result("record_boundary")
    search -= search.mean()
    sums = np.r_[0.0, np.cumsum(search)]
    squares = np.r_[0.0, np.cumsum(search ** 2)]
    window_sums = sums[length:] - sums[:-length]
    energy = np.maximum(0.0, squares[length:] - squares[:-length] - window_sums ** 2 / length)
    valid = energy >= length * 1e-24
    if not valid.any():
        return result("no_variance")
    numerator = correlate(search, event, mode="valid", method="auto")
    scores = np.divide(numerator, np.sqrt(energy) * np.linalg.norm(event),
                       out=np.full_like(numerator, -np.inf), where=valid)
    index = int(scores.argmax())
    lag = (lo + index - left) * dt
    peak = float(np.clip(scores[index], -1.0, 1.0))
    if index in (0, len(scores) - 1):
        return result("search_boundary" if abs(round(lag / dt)) == max_lag else "record_boundary", lag, peak)
    if peak < settings["event_min_correlation"]:
        return result("low_correlation", lag, peak)
    # 次峰取独立局部极大值（含搜索端点），避免把同一相关峰的肩部算作歧义。
    local_peaks, _ = find_peaks(np.r_[-np.inf, scores, -np.inf])
    local_peaks -= 1
    alternative = local_peaks[(np.abs(local_peaks - index) * dt >= 0.5 / f_peak) & valid[local_peaks]]
    second = float(np.clip(scores[alternative].max(), -1, 1)) if alternative.size else None
    reason = "ambiguous" if second is not None and peak - second < settings["event_min_peak_gap"] else "reliable"
    return result(reason, lag, peak, second)


def bands(values, edges):
    """按半开区间划分坐标或偏移距（m），最后一段闭合。"""
    for index, (lo, hi) in enumerate(zip(edges, edges[1:])):
        yield f"{lo:g}–{hi:g}", (values >= lo) & ((values <= hi) if index == len(edges) - 2 else (values < hi))


def event_summary(codes, chi):
    total = len(codes)
    reliable = codes == EVENT_CODES["reliable"]
    high = int(np.count_nonzero(reliable & (chi > 1)))
    unreliable = int(np.count_nonzero(~reliable))
    return dict(total=total, high=high, unreliable=unreliable,
                R_low=high / total if total else None, R_upper=(high + unreliable) / total if total else None,
                status_counts={name: int(np.count_nonzero(codes == code)) for name, code in EVENT_CODES.items()})


def evaluate_events(catalog, observed_env, prediction, reference, offset, ntrain, dt, f_peak, output):
    """统一窗匹配及原始散射压力残差，按训练/留出和偏移距汇总。"""
    prediction_env = np.abs(hilbert(prediction, axis=1))
    count = len(catalog)
    codes = np.empty(count, dtype=np.uint8)
    lag, chi, peak, second = (np.full(count, np.nan) for _ in range(4))
    for i, (s, r, _, left, right, effective) in enumerate(catalog):
        match = match_event(observed_env[s, :, r], prediction_env[s, :, r], left, right, dt, f_peak, effective)
        codes[i] = EVENT_CODES[match["reason"]]
        for field, key in ((lag, "lag_s"), (chi, "chi"), (peak, "correlation"), (second, "second_peak")):
            if match[key] is not None:
                field[i] = match[key]
    np.savez_compressed(output, status=codes, lag_s=lag, chi=chi, correlation=peak, second_peak=second)
    error = prediction.astype(np.float64) - reference
    error_energy = np.einsum("str,str->sr", error, error)
    obs_energy = np.einsum("str,str->sr", reference, reference, dtype=np.float64)
    source_split = np.broadcast_to(np.arange(offset.shape[0])[:, None] < ntrain, offset.shape)
    groups = [("all", np.ones(offset.shape, dtype=bool)), ("train", source_split), ("holdout", ~source_split)]
    offsets = [("all", np.ones(offset.shape, dtype=bool)), *bands(offset, c.DIAG["offset_edges_m"])]
    rows = []
    for split, split_mask in groups:
        for label, offset_mask in offsets:
            traces = split_mask & offset_mask
            events = traces[catalog["shot"], catalog["receiver"]]
            row = event_summary(codes[events], chi[events])
            matched = events & (codes == EVENT_CODES["reliable"])
            energy = obs_energy[traces].sum()
            rows.append(dict(split=split, offset_m=label, traces=int(traces.sum()),
                             median_abs_lag_s=float(np.median(np.abs(lag[matched]))) if matched.any() else None,
                             data_relative_l2=float(np.sqrt(error_energy[traces].sum() / energy)) if energy else None,
                             **row))
    return rows


def regional_masks(x_m, z_m, sediment):
    """生成沉积层深度×横向块，掩码 [z,x]，边界单位 m。"""
    return {f"{depth}/{lateral}": sediment & z[:, None] & x[None, :]
            for depth, z in bands(z_m, c.DIAG["depth_edges_m"])
            for lateral, x in bands(x_m, c.DIAG["lateral_edges_m"])}


def regional_model_metrics(velocity, truth, initial, x_m, z_m, sediment):
    """统计沉积层各区域的速度误差 [m/s]，另返回逐深度 RMSE。"""
    error = velocity.astype(np.float64) - truth
    baseline = initial.astype(np.float64) - truth
    rows = {}
    regions = {"all_sediment": sediment, **regional_masks(x_m, z_m, sediment)}
    regions.update({f"depth_{name}": sediment & mask[:, None] for name, mask in bands(z_m, c.DIAG["depth_edges_m"])})
    regions.update({f"lateral_{name}": sediment & mask[None, :] for name, mask in bands(x_m, c.DIAG["lateral_edges_m"])})
    for name, mask in regions.items():
        e = error[mask]
        reference = truth[mask].astype(np.float64)
        prediction = velocity[mask].astype(np.float64)
        rms = float(np.sqrt(np.mean(e ** 2)))
        start = float(np.sqrt(np.mean(baseline[mask] ** 2)))
        rows[name] = dict(samples=int(mask.sum()), rmse_m_s=rms, bias_m_s=float(e.mean()), mae_m_s=float(np.abs(e).mean()),
                          p95_absolute_error_m_s=float(np.quantile(np.abs(e), .95)),
                          correlation=float(np.corrcoef(prediction, reference)[0, 1])
                          if np.std(prediction) and np.std(reference) else None,
                          relative_rmse_change_from_initial=(rms - start) / start if start else None)
    return dict(regions=rows, depth_m=z_m[sediment.any(axis=1)].tolist(),
                rmse_by_depth_m_s=np.sqrt((error[sediment.any(axis=1)] ** 2).mean(axis=1)).tolist())


def split_model_error(velocity, truth, water_rows, dz_m, dx_m, sigma_m):
    """在沉积层对误差 [m/s] 做低通与互补高通，输出网格和非正交交叉项。"""
    error = velocity[water_rows:].astype(np.float64) - truth[water_rows:]
    low = gaussian_filter(error, (sigma_m / dz_m, sigma_m / dx_m), mode="reflect")
    high = error - low
    energy = np.vdot(error, error)
    return low, high, dict(low_rmse_m_s=float(np.sqrt(np.mean(low ** 2))),
                           high_rmse_m_s=float(np.sqrt(np.mean(high ** 2))),
                           cross_energy_fraction=float(2 * np.vdot(low, high) / energy) if energy else None)


def update_cosine(before, after, update):
    """三个 RMS [m/s] 须使用同一掩码，从平方范数恒等式恢复真值方向余弦。"""
    return (before**2 + update**2 - after**2) / (2 * before * update) if before > 0 and update > 0 else None


def historical_alignment():
    results = {}
    for arm in c.v2.ARMS:
        path = c.V2_DIR / "results" / arm / "history.jsonl"
        history = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
        rows = []
        for previous, current in zip(history, history[1:]):
            guard = current["step_guard"]
            sediment = update_cosine(previous["sediment_rmse_m_s"], current["sediment_rmse_m_s"], guard["rms_m_s"])
            deep = update_cosine(previous["deep_rmse_m_s"], current["deep_rmse_m_s"], guard["regional_rms_m_s"]["deep"])
            rows.append(dict(step=current["step"], sediment_cosine=sediment, deep_cosine=deep))
        results[arm] = rows
    return results


def validate_frozen_inputs(data, output, runtime):
    """校验 V2 模型、回放损失与单事件基线，返回共享炮集与起点梯度。"""
    sediment, deep = c.masks(data)
    truth = data.model["vp_true"]
    reference = data.models["initial"]
    bounds = c.v2.CONFIG["model"]["inversion_clip_m_s"]
    for name, field in {**data.models, "true": truth, "rho": data.model["rho"]}.items():
        if field.shape != tuple(data.manifest["shape_zx"]) or not np.isfinite(field).all():
            raise ValueError(f"{name} 形状或有限性异常")
        if name == "rho":
            if field.min() <= 0 or not np.all(field[~sediment] == data.manifest["water_density_kg_m3"]):
                raise ValueError("冻结密度不符合 V2 模型")
        elif (field.min() < bounds[0] or field.max() > bounds[1]
              or not np.array_equal(field[~sediment], reference[~sediment])):
            raise ValueError(f"{name} 水层或速度边界异常")
    if not np.all(reference[~sediment] == c.v2.CONFIG["model"]["water_velocity_m_s"]):
        raise ValueError("冻结水层速度与 V2 配置不一致")
    archive = c.read_json(c.V2_DIR / "comparison_summary.json")["arms"][c.HYBRID]
    last = archive["history"][-1]
    if last["lambda_l2"] != c.WEIGHT or last["step"] != c.CONFIG["source_v2"]["start_step"]:
        raise ValueError("固定权重或迭代起点与 V2 终模日志不符")
    velocity = data.models[c.HYBRID]
    error = velocity.astype(np.float64) - truth
    actual = {name: float(np.sqrt(np.mean(error[mask] ** 2)))
              for name, mask in (("sediment_rmse_m_s", sediment), ("deep_rmse_m_s", deep))}
    rmse = {name: dict(actual=value, expected=archive["final_metrics"][name],
                       absolute_error=abs(value - archive["final_metrics"][name])) for name, value in actual.items()}
    obs, direct, initial = c.load_pressure(data)
    dt, f_peak = c.v2.EFFECTIVE["dt_s"], data.manifest["wavelet"]["f_peak_hz"]
    single = single_event(initial, obs, data.offset_m, dt, f_peak, data.ntrain, output / "step0_single_event.npz")
    expected = data.manifest["step0_cycle_skip"]
    counts = {name: dict(actual=group["over_half_period_traces"],
                         expected=expected[name]["over_half_period_traces"], total=group["total_traces"],
                         ratio=group["over_half_period_ratio"]) for name, group in single.items() if isinstance(group, dict)}
    obs_t, direct_t = (torch.as_tensor(field, device=c.v2.DEVICE) for field in (obs, direct))
    op, ws = c.make_operator(data, velocity, trainable=True), c.make_ws(data)
    replay, _ = c.hybrid_loss(op, data, ws, obs_t, direct_t)
    loss = {name: dict(actual=replay[name], expected=archive["final_objective"][name],
                       relative_error=abs(replay[name] / archive["final_objective"][name] - 1)) for name in OBJECTIVES}
    _, gradients = c.hybrid_loss(op, data, ws, obs_t, direct_t, backward=True, split=True)
    _, _ = c.hybrid_loss(op, data, ws, obs_t, direct_t, backward=True)
    combined = gradients[0] + c.WEIGHT * gradients[1]
    direct_grad = op.model.vp.grad.detach().double()
    gradient_error = float((combined.double() - direct_grad).norm() / direct_grad.norm())
    passed = (all(row["absolute_error"] <= .01 for row in rmse.values())
              and all(row["relative_error"] <= 1e-4 for row in loss.values())
              and all(row["actual"] == row["expected"] and single[name]["matched_traces"] == expected[name]["matched_traces"]
                      for name, row in counts.items())
              and gradient_error < 1e-4)
    result = dict(passed=passed, rmse=rmse, loss=loss, step0=counts, gradient_relative_l2=gradient_error,
                  runtime=runtime, lambda_l2=c.WEIGHT)
    c.v2.save_json(output / "input_validation.json", result)
    if not passed:
        raise RuntimeError(f"冻结回放验收未通过，查看 {output / 'input_validation.json'}")
    return obs, direct, initial, gradients


def gradient_regions(output, data, obs, direct, gradients, illumination, regions):
    """离线对比训练炮原始/平滑梯度、深部方向导数与总场压力平方累积。"""
    kernels = c.v2_run.smoother(c.OPT["smoothing_sigma_zx_grid"])
    raw = tuple(g.detach().cpu().numpy() for g in gradients)
    smoothed = tuple(c.v2_run.smooth_gradient(g, kernels).cpu().numpy() for g in gradients)
    truth_direction = data.model["vp_true"].astype(np.float64) - data.models[c.HYBRID]
    sediment, deep = c.masks(data)
    illum = illumination.astype(np.float64) * c.v2.EFFECTIVE["dt_s"]
    rows = {}
    for label, fields in (("raw", raw), ("smoothed", smoothed)):
        for name, mask in {"sediment": sediment, "deep": deep, **regions}.items():
            a, b = (g[mask].astype(np.float64) for g in fields)
            target = truth_direction[mask]
            combined = a + c.WEIGHT * b
            na, nb, nc, nt = (np.linalg.norm(g) for g in (a, b, combined, target))
            rows[f"{label}/{name}"] = dict(
                r_R=float(c.WEIGHT * nb / na) if na else None,
                c_R=float(np.dot(a, b) / (na * nb)) if na and nb else None,
                q_R=float(nc / (na + c.WEIGHT * nb)) if na + c.WEIGHT * nb else None,
                a_R=float(np.dot(-combined, target) / (nc * nt)) if nc and nt else None,
                mean_pressure_squared_time=float(illum[mask].mean()),
                mean_pressure_squared_time_relative_to_sediment=float(illum[mask].mean() / illum[sediment].mean()),
            )
    velocity = data.models[c.HYBRID]
    bounds = c.v2.CONFIG["model"]["inversion_clip_m_s"]
    h = 1.0  # 在深层对真值方向作 ±1 m/s RMS 的中心差分，固定水层。
    direction = np.where(deep, truth_direction, 0.0)
    scale = np.sqrt(np.mean(direction[deep] ** 2))
    if scale:
        direction /= scale
    if not scale or not np.all((velocity - h * np.abs(direction) >= bounds[0])
                               & (velocity + h * np.abs(direction) <= bounds[1])):
        derivative = dict(evaluated=False, reason="zero_or_infeasible_symmetric_direction")
    else:
        # 方向导数使用实际 FP32 模型的对称差，消除速度投影或量化误差的混淆。
        minus, plus = ((velocity + sign * h * direction).astype(np.float32) for sign in (-1, 1))
        actual_direction = (plus.astype(np.float64) - minus) / (2 * h)
        op = c.make_operator(data, velocity)
        ws = c.make_ws(data)
        obs_t, direct_t = (torch.as_tensor(field, device=c.v2.DEVICE) for field in (obs, direct))
        evaluations = []
        for field in (minus, plus):
            with torch.no_grad():
                op.model.vp.copy_(torch.as_tensor(field, device=c.v2.DEVICE))
            evaluations.append(c.hybrid_loss(op, data, ws, obs_t, direct_t)[0])
        dw, dl = [float(np.sum(g * actual_direction)) for g in raw]
        derivative = dict(evaluated=True, perturbation_rms_m_s=h, losses_minus=evaluations[0],
                          losses_plus=evaluations[1], gradient=dict(j_ws=dw, j_l2=dl, loss=dw + c.WEIGHT * dl),
                          central_difference={key: (evaluations[1][key] - evaluations[0][key]) / (2 * h)
                                              for key in OBJECTIVES})
    np.savez_compressed(output / "hybrid_terminal_gradients.npz", grad_ws=raw[0], grad_l2=raw[1],
                        smooth_ws=smoothed[0], smooth_l2=smoothed[1], pressure_squared_time=illum,
                        x_m=data.model["x_m"], z_m=data.model["z_m"])
    c.v2.save_json(output / "regional_gradients.json", dict(regions=rows, deep_directional_derivative=derivative))
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    extent = [0, data.model["x_m"][-1] / 1000, data.model["z_m"][-1] / 1000, 0]
    panels = [(a, c.WEIGHT * b, a + c.WEIGHT * b) for a, b in (raw, smoothed)]
    limit = max(float(np.quantile(np.abs(g[sediment]), .99)) for row in panels for g in row)
    for index, (axs, fields) in enumerate(zip(axes, panels)):
        for ax, field, name in zip(axs, fields, ("WS", "Weighted L2", "Hybrid")):
            image = ax.imshow(field, extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set(title=f"{'Raw' if index == 0 else 'Smoothed'} {name}", xlabel="Distance (km)", ylabel="Depth (km)")
    fig.colorbar(image, ax=axes, extend="both", label="Objective gradient per m/s")
    fig.savefig(output / "hybrid_terminal_gradients.png", dpi=180)
    plt.close(fig)


def full_diagnostics(data, obs, direct, initial, gradients, output):
    event_dir, model_dir, gradient_dir = (output / name for name in ("event_matching", "model_error", "gradient"))
    for directory in (event_dir, model_dir, gradient_dir):
        directory.mkdir()
    dt, f_peak = c.v2.EFFECTIVE["dt_s"], data.manifest["wavelet"]["f_peak_hz"]
    env = np.abs(hilbert(obs, axis=1))
    catalog = observed_windows(obs, env, dt, f_peak, c.v2.CONFIG["wavelet"]["bandpass_hz"])
    np.savez(event_dir / "observed_windows.npz", windows=catalog, dt_s=dt, f_peak_hz=f_peak)
    event_report = dict(status_codes=EVENT_CODES, models={})
    regional, spectra = {}, {}
    model, mcfg = data.model, c.v2.CONFIG["model"]
    sediment, _ = c.masks(data)
    illumination = None
    for name, velocity in data.models.items():
        regional[name] = regional_model_metrics(velocity, model["vp_true"], model["vp_init"],
                                                 model["x_m"], model["z_m"], sediment)
        low, high, spectra[name] = split_model_error(velocity, model["vp_true"], mcfg["water_rows"],
                                                    mcfg["dz_m"], mcfg["dx_m"], c.DIAG["spectral_separation_sigma_m"])
        np.savez_compressed(model_dir / f"{name}_wavenumber_errors.npz", low_m_s=low, high_m_s=high)
        if name == "initial":
            prediction = initial
        else:
            with torch.no_grad():
                op = c.make_operator(data, velocity)
                if name == c.HYBRID:
                    # 每炮只正演一次，拆出训练炮以取得纯训练照明。
                    train = op.forward(shot_index=np.arange(data.ntrain), checkpoint_segments=0)
                    holdout = c.v2.pressure(op, "V2 Hybrid 留出炮", np.arange(data.ntrain, len(obs)))
                    illumination = train["forward_wavefield_p"].cpu().numpy()
                    prediction = np.concatenate((train["p"].cpu().numpy(), holdout.cpu().numpy())) - direct
                else:
                    prediction = c.v2.pressure(op, name).cpu().numpy() - direct
            if not np.isfinite(prediction).all():
                raise FloatingPointError(f"{name} 正演散射场非有限")
            np.save(event_dir / f"{name}_scattered.npy", prediction)
        one = single_event(prediction, obs, data.offset_m, dt, f_peak, data.ntrain, event_dir / f"{name}_single_event.npz")
        many = evaluate_events(catalog, env, prediction, obs, data.offset_m, data.ntrain, dt, f_peak,
                               event_dir / f"{name}_multi_event.npz")
        event_report["models"][name] = dict(single_event=one, multi_event=many)
        print(f"completed P0 model {name}", flush=True)
    c.v2.save_json(event_dir / "summary.json", event_report)
    c.v2.save_json(model_dir / "regional_metrics.json", regional)
    c.v2.save_json(model_dir / "spectral_metrics.json", spectra)
    c.v2.save_json(gradient_dir / "v2_update_alignment.json", historical_alignment())
    regions = regional_masks(model["x_m"], model["z_m"], sediment)
    gradient_regions(gradient_dir, data, obs, direct, gradients, illumination, regions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "check_only"), default="full")
    parser.add_argument("--output-dir", type=Path, default=c.ROOT / "diagnostics")
    args = parser.parse_args()
    with c.new_output(args.output_dir) as output:
        runtime = c.init_device()
        data = c.load_frozen()
        c.v2.save_json(output / "input_provenance.json", c.provenance(data, runtime))
        fields = validate_frozen_inputs(data, output, runtime)
        if args.mode == "full":
            full_diagnostics(data, *fields, output)


if __name__ == "__main__":
    main()
