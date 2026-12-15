"""独立留出炮、区域速度误差和固定事件复测。"""

from datetime import datetime
import json
import math
import os
import socket

import numpy as np

from .config import resolve, resolve_backend
from .data_io import BOUNDS, DT, HOLDOUT, NT, PML_CELLS, REFERENCE_CELLS, load_221, read_json, require, save_json, save_npz, sha256
from .model_loss import effective_observation, pressure
from marmousi_working_window_common import make_taper_10s, rel_l2_fp64, rms_fp64


QC_SHOTS = (1, 15, 30)
FORWARD_BATCH = 3


def paper_masks(x, z, sediment):
    """V4-DW 同口径区域掩码 [z,x]，坐标单位 m。"""
    x, z = x[None, :], z[:, None]
    deep = sediment & (z >= 2000.) & (z <= 2750.)
    return dict(sediment=sediment, deep=deep,
                core=sediment & (z >= 475.) & (z <= 2000.) & (x >= 1500.) & (x <= 6000.),
                deep_left=deep & (x < 1500.), deep_right=deep & (x > 6000.),
                deep_corners=deep & ((x < 1500.) | (x > 6000.)))


def paper_model_metrics(vp, truth, x, z, sediment, *, spectrum=True):
    """计算模型误差 (m/s)。正交 DCT-II 使用物理波数 (cycles/m)，谱能量单位 m²/s²。"""
    error = vp.astype(np.float64) - truth
    regions = {name: dict(rmse_m_s=rms_fp64(error[mask]), bias_m_s=float(error[mask].mean()),
                          nodes=int(mask.sum())) for name, mask in paper_masks(x, z, sediment).items()
               if mask.any()}
    result = dict(regions=regions)
    if not spectrum:
        return result

    from scipy.fft import dctn

    rows = np.flatnonzero(sediment.all(axis=1))
    if not rows.size or sediment.sum() != rows.size * error.shape[1] or np.any(np.diff(rows) != 1):
        raise ValueError("DCT 波数分解要求连续矩形沉积域")
    dx, dz = np.diff(x), np.diff(z)
    if not dx.size or not dz.size or min(dx[0], dz[0]) <= 0 or not (
            np.allclose(dx, dx[0]) and np.allclose(dz, dz[0])):
        raise ValueError("DCT 波数分解要求规则物理网格")
    rectangle = error[rows]
    power = dctn(rectangle, type=2, norm="ortho") ** 2
    nz, nx = rectangle.shape
    radial = np.hypot(np.arange(nz)[:, None] / (2 * nz * dz[0]),
                      np.arange(nx)[None, :] / (2 * nx * dx[0]))
    edges = [0, 1/800, 1/400, 1/200, 1/100, 1/50, np.inf]
    labels = [">800", "400–800", "200–400", "100–200", "50–100", "<50"]
    energies = [float(power[(radial >= lo) & (radial < hi)].sum() / rectangle.size)
                for lo, hi in zip(edges, edges[1:])]
    difference = sum(energies) - regions["sediment"]["rmse_m_s"] ** 2
    if not abs(difference) < 1e-8:
        raise AssertionError(f"DCT Parseval 误差 {difference:g} m²/s²")
    return dict(result, wavelength_rmse_m_s=dict(zip(labels, map(math.sqrt, energies))),
                parseval_difference_m2_s2=difference)


def region_masks(x, z, sediment):
    """构造相同的 [z,x] 分区掩码，坐标单位 m。"""
    x, z = x[None, :], z[:, None]
    center = (x >= 1000.) & (x <= 6500.)
    deep = z >= 1800.
    return dict(sediment=sediment, center_shallow=center & sediment & (z < 1000.),
                   center_middle=center & (z >= 1000.) & ~deep, center_deep=center & deep,
                   left_deep=(x < 1000.) & deep, right_deep=(x > 6500.) & deep)


def update_regions(model, start, truth, x, z, sediment):
    """按交接记录的分区报告实际更新 RMS、真值 RMSE 和有符号偏差，单位 m/s。"""
    regions = region_masks(x, z, sediment)
    rows = {}
    for name, region in regions.items():
        if not bool(region.any()):
            continue
        initial, updated = start[region], model[region]
        error_before, error_after = initial - truth[region], updated - truth[region]
        rows[name] = dict(update_rms_m_s=rms_fp64(updated - initial),
                          initial_rmse_m_s=rms_fp64(error_before), updated_rmse_m_s=rms_fp64(error_after),
                          initial_bias_m_s=float(np.mean(error_before, dtype=np.float64)),
                          updated_bias_m_s=float(np.mean(error_after, dtype=np.float64)))
    return rows


def status(out, phase, state="running", **fields):
    """原子更新当前阶段，避免读到不完整状态。"""
    payload = dict(pid=os.getpid(), host=socket.gethostname(), phase=phase, state=state,
                   updated=datetime.now().astimezone().isoformat(timespec="seconds"), **fields)
    save_json(out / "run_status.json", payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def spectrum(pulse):
    """返回峰频、99%能量频率及最低速度对应采样点数。"""
    frequency = np.fft.rfftfreq(32768, DT)
    energy = np.abs(np.fft.rfft(pulse, 32768)) ** 2
    f99 = float(frequency[np.searchsorted(np.cumsum(energy), .99 * energy.sum())])
    return dict(peak_hz=float(frequency[energy.argmax()]), f99_hz=f99, ppw=BOUNDS[0] / (12.5 * f99))


def correlate_event(reference, candidate, center, half_width, max_shift):
    """局部归一互相关，返回采样时移、相关系数和局部能量中值频率。"""
    from scipy.signal import correlate

    left, right = center - half_width, center + half_width + 1
    lo, hi = max(0, left - max_shift), min(len(candidate), right + max_shift)
    if left < 0 or right > len(reference) or hi-lo < right-left:
        return None
    event = reference[left:right].astype(np.float64)
    segment = candidate[lo:hi].astype(np.float64)
    scale = np.linalg.norm(event) * np.sqrt(np.convolve(segment**2, np.ones(len(event)), "valid"))
    numer = correlate(segment, event, mode="valid")
    scores = np.divide(numer, scale, out=np.zeros_like(numer), where=scale > 0.)
    best = int(scores.argmax())
    energy = np.abs(np.fft.rfft(event * np.hanning(len(event)), 4096))**2
    freq = np.fft.rfftfreq(4096, DT)
    f_eff = float(freq[np.searchsorted(np.cumsum(energy), .5 * energy.sum())])
    lag = lo + best - left
    if scores[best] < .7 or abs(lag) == max_shift or f_eff <= 0.:
        return None
    return int(lag), float(scores[best]), f_eff


def waveform_diagnostics(obs, start, pulse, offsets, taper):
    """以参考压力检查近偏移晚到相干性，以及初模首波和晚到事件的时移。"""
    rows = []
    near_coherent = 0
    half_width = round(.60 / spectrum(pulse)["peak_hz"] / DT)
    t_source = int(np.argmax(np.abs(pulse)))
    for s, r in np.argwhere(offsets > 0.):
        ref, syn = obs[s, :, r], start[s, :, r]
        guide = t_source + round(offsets[s, r] / 1500. / DT)
        lo = max(0, min(guide, int(np.argmax(np.abs(ref) >= .05 * np.max(np.abs(ref))))))
        energy = np.max(np.abs(ref))
        direct_section = np.abs(ref[lo:min(lo + 2*half_width + 1, NT)])
        direct = lo + int(direct_section.argmax())
        # 与估计的水层直达波保持间隔，晚到高能窗为待追踪反射候选。
        late_begin = max(direct, guide) + 3 * half_width
        late_end = NT - half_width
        late = None
        if late_begin < late_end:
            candidate = late_begin + int(np.argmax(np.abs(ref[late_begin:late_end])))
            if abs(ref[candidate]) >= .03 * energy and energy > 0.:
                late = candidate
        offset = float(offsets[s, r])
        for kind, center in (("first", direct), ("late_candidate", late)):
            if center is None:
                continue
            result = correlate_event(ref, syn, center, half_width, 250)
            row = dict(shot_id=QC_SHOTS[s], receiver_m=50. * int(r), offset_m=offset,
                       event=kind, center_s=center * DT, matched=result is not None)
            if result is not None:
                lag, score, frequency = result
                row.update(lag_s=lag * DT, score=score, f_eff_hz=frequency,
                           chi=2 * frequency * abs(lag) * DT)
            rows.append(row)
        if late is None or offset >= 500. or not (0 < r < obs.shape[2]-1):
            continue
        if all(0. < offsets[s, j] < 500. and
               correlate_event(ref, obs[s, :, j], late, half_width, 50) is not None
               for j in (r-1, r+1)):
            near_coherent += 1
    summary = {}
    for kind in ("first", "late_candidate"):
        for low, high in ((0, 500), (500, 2000), (2000, 4000), (4000, 7501)):
            values = [row.get("chi") for row in rows if row["event"] == kind and low <= row["offset_m"] < high]
            summary[f"{kind}_{low}_{high}m"] = dict(
                unmatched=sum(v is None for v in values), low=sum(v is not None and v < .5 for v in values),
                intermediate=sum(v is not None and .5 <= v < 1. for v in values),
                risk=sum(v is not None and v >= 1. for v in values))
    late = np.transpose(obs, (0, 2, 1))
    excess = (late**2 * (1-taper.ravel()**2)).sum(axis=-1)
    total = (late**2).sum(axis=-1)
    tail_loss = np.divide(excess, total, out=np.zeros_like(excess), where=total > 0)
    return dict(near_coherent_centers=near_coherent, stats=summary, events=rows), tail_loss


def evaluate_holdout(out, case, data, final, pulse, t, device):
    """独立评估五炮的共同压力误差及配对事件时移，压力数组为 [炮, 时间, 道]。"""
    offsets = 12.5 * np.abs(case["source_x"][:, None] - case["receiver_x"][None, :])
    taper = make_taper_10s(t, offsets[:1, :1], begin_s=5.75, end_s=6.)
    pressures = {"reference": pressure(case, data["truth"], pulse, REFERENCE_CELLS, device),
                 "initial": pressure(case, data["start"], pulse, PML_CELLS, device),
                 "final": pressure(case, final, pulse, PML_CELLS, device)}
    reference = pressures["reference"]
    # 幅度门槛仅由留出参考压力确定，首末模型在同一留出道和时间窗上评估。
    geometry = offsets > 0.
    peak = np.max(np.abs(reference * taper), axis=1)
    floor = np.array([.01 * np.median(row[keep]) for row, keep in zip(peak, geometry)])
    mask = geometry & (peak > floor[:, None])
    require(mask.any(axis=1).all(), "留出炮存在零有效道")
    weight = taper * mask[:, None, :]
    residuals = {name: dict(all_shots=rel_l2_fp64(pressures[name] * weight, reference * weight),
                            by_shot={int(shot): rel_l2_fp64(pressures[name][i] * weight[i], reference[i] * weight[i])
                                     for i, shot in enumerate(HOLDOUT)}) for name in ("initial", "final")}
    paired = []
    for i, shot in enumerate(HOLDOUT):
        section = slice(i, i + 1)
        events = {name: waveform_diagnostics(reference[section], pressures[name][section], pulse,
                                                offsets[section], taper)[0]["events"]
                  for name in ("initial", "final")}
        require(len(events["initial"]) == len(events["final"]), "留出事件数量变化")
        for before, after in zip(events["initial"], events["final"]):
            key = ("receiver_m", "event", "center_s")
            require(all(before[k] == after[k] for k in key), "留出事件窗不匹配")
            if mask[i, round(before["receiver_m"] / 50.)]:
                paired.append(dict(shot_id=shot, receiver_m=before["receiver_m"], offset_m=before["offset_m"],
                                   event=before["event"], center_s=before["center_s"],
                                   initial_chi=before.get("chi"), final_chi=after.get("chi"),
                                   initial_lag_s=before.get("lag_s"), final_lag_s=after.get("lag_s")))
    save_json(out / "holdout_metrics.json", dict(shot_ids=HOLDOUT, active_traces=mask.sum(axis=1).tolist(),
                                                  pressure_relative_l2=residuals, paired_events=paired))
    save_npz(out / "holdout_pressure.npz", shot_ids=HOLDOUT, mask=mask, taper=taper,
               offset_m=offsets, **pressures)


def lag_statistics(rows):
    """统计匹配后 χ≥1 的失败首波有符号时移（ms），未匹配事件单独计数。"""
    stats = {}
    intervals = {"5_to_6_km": lambda offset: 5000. <= offset <= 6000.,
                 "over_6_km": lambda offset: offset > 6000.}
    for key, within in intervals.items():
        section = [row for row in rows if row["event"] == "first" and within(row["offset_m"])]
        require(bool(section), f"{key} 参考道为空")
        lag = np.asarray([row["lag_s"] * 1000. for row in section if row["matched"] and row["chi"] >= 1.])

        def distribution(values):
            return dict(count=int(values.size), mean_ms=float(values.mean()) if values.size else None,
                        median_ms=float(np.median(values)) if values.size else None,
                        p10_p90_ms=np.percentile(values, [10, 90]).tolist() if values.size else None)

        unmatched = sum(not row["matched"] for row in section)
        stats[key] = dict(total=len(section), failures=int(lag.size) + unmatched, unmatched=unmatched,
                          matched_failures=distribution(lag), positive=distribution(lag[lag > 0]),
                          negative=distribution(lag[lag < 0]), zero=int((lag == 0).sum()))
    return stats


def event_key(row):
    return (row["shot_id"], round(row["receiver_m"] / 50.), row["event"], row["center_s"])


def events_for_shot(obs, prediction, pulse, offset, taper, mask, shot_id):
    """参考压力固定事件位置；单炮复用旧算法后写回原炮号。"""
    result, _ = waveform_diagnostics(obs[None], prediction[None], pulse, offset[None], taper)
    rows = {}
    for event in result["events"]:
        receiver = round(event["receiver_m"] / 50.)
        if mask[receiver]:
            event["shot_id"] = int(shot_id)
            key = (int(shot_id), receiver, event["event"], event["center_s"])
            rows[key] = event
    return rows


def collect_events(obs, pred, bundle, selected):
    rows = {}
    for j, position in enumerate(selected):
        rows.update(events_for_shot(obs[j], pred[j], bundle["pulse"], bundle["offsets"][position],
                                    bundle["taper"], bundle["mask"][position], bundle["ids"][position]))
    return rows


def event_stats(events, *, require_all=True):
    """固定事件分母，保留匹配失败与 χ≥1 两部分。"""
    stats = {}
    for group, kind, offset_min in (("first_far", "first", 4000.), ("first_all", "first", 0.),
                                    ("late_all", "late_candidate", 0.)):
        rows = [row for row in events if row["event"] == kind and row["offset_m"] >= offset_min]
        n = len(rows)
        require(n > 0 or not require_all, f"{group} 无参考事件")
        unmatched = sum(not row["matched"] for row in rows)
        risk = sum(row.get("chi", -1.) >= 1. for row in rows)
        stats[group] = dict(total=n, matched=n - unmatched, unmatched=unmatched, risk=risk,
                            failed=unmatched + risk, failure_rate=(unmatched + risk) / n if n else None)
    return stats


def cutover_gates(start, final):
    """在同一参考事件分母和训练炮压力上执行固定门槛。"""
    before, after = start["events"], final["events"]
    require(all(before[key]["total"] == after[key]["total"] for key in before), "切频比较的事件分母不同")
    far_limit = min(.10, .5 * before["first_far"]["failure_rate"])
    return dict(pressure=final["pressure_relative_l2"] <= .90 * start["pressure_relative_l2"],
                first_far=after["first_far"]["failure_rate"] <= far_limit,
                late_all=after["late_all"]["failure_rate"] <= .90 * before["late_all"]["failure_rate"])


def forward(out, label, case, vp, pulse, device):
    """三炮无梯度微批生成压力，保持原始炮号顺序。"""
    predictions = []
    for begin in range(0, len(case["source_x"]), FORWARD_BATCH):
        status(out, "forward", model=label, completed_shots=begin, total_shots=len(case["source_x"]))
        batch_case = dict(case, source_x=case["source_x"][begin:begin + FORWARD_BATCH])
        predictions.append(pressure(batch_case, vp, pulse, PML_CELLS, device))
    return np.concatenate(predictions)


def regional_metrics(cfg, bundle, vp, initial=None):
    """以历史分区口径统计 [z,x] Vp 的 RMSE 和偏差（m/s）。"""
    data = bundle["data"]
    x, z, _ = bundle["coords"]
    if cfg["dataset"] in ("marmousi_221x601", "custom_acoustic"):
        return update_regions(vp, data["start"] if initial is None else initial,
                              data["truth"], x, z, bundle["sediment"])
    from ._marmousi_25m import regional_errors
    return regional_errors(vp, bundle["case"])


def event_retest(cfg, out, bundle, vp, device):
    """用配置给定的参考事件复测 10 Hz 远偏移首波及晚到事件。"""
    anchor = resolve(cfg["event_reference"])
    if cfg["band_hz"] != 10:
        bundle = load_221(resolve(cfg["observations"]), 10)
    frozen = read_json(anchor / "readiness_10hz_summary.json")
    require(frozen["fingerprints"] == bundle["fingerprints"] and
              frozen["training_shots"] == bundle["ids"].tolist(), "固定事件与训练观测不匹配")
    pred = forward(out, "10hz_retest", bundle["case"], vp, bundle["pulse"], device)
    events = collect_events(bundle["obs"], pred, bundle, np.arange(len(bundle["ids"])))
    require(set(events) == {event_key(row) for row in read_json(anchor / "events_initial.json")},
              "参考事件键不同")
    rows = list(events.values())
    weight = bundle["mask"][:, None, :] * bundle["taper"]
    metrics = dict(events=event_stats(rows), pressure_relative_l2=rel_l2_fp64(
        pred * weight, bundle["obs"] * weight))
    require(metrics["events"]["first_far"]["total"] == 845, "远偏移首波事件分母不同")
    gates = cutover_gates(frozen["train_diagnostics"]["initial"], metrics)
    failures = {}
    intervals = {"4_to_5_km": lambda x: 4000. <= x < 5000.,
                 "5_to_6_km": lambda x: 5000. <= x <= 6000.,
                 "over_6_km": lambda x: x > 6000.}
    for label, contains in intervals.items():
        section = [row for row in rows if row["event"] == "first" and contains(row["offset_m"])]
        counts = {"by_shot": {}, "by_receiver_m": {}}
        selected = []
        for row in section:
            failed = not row["matched"] or row.get("chi", -1.) >= 1.
            for name, field in (("by_shot", "shot_id"), ("by_receiver_m", "receiver_m")):
                counter = counts[name].setdefault(str(row[field]), {"total": 0, "failed": 0})
                counter["total"] += 1
                counter["failed"] += int(failed)
            if failed:
                selected.append(row)
        failures[label] = dict(**counts, rows=selected)
    save_json(out / "events_10hz.json", rows)
    save_json(out / "failure_locations.json", failures)
    result = dict(fixed_event_keys_verified=True, input_fingerprints=bundle["fingerprints"],
                  **metrics, gates=gates, ready=all(gates.values()), signed_failed_first_arrivals=lag_statistics(rows))
    save_json(out / "retest_10hz.json", result)
    return result


def model_figure(out, bundle, vp, initial):
    """同一真值速度色标，并以统一对称色标显示初末模型残差。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, z, _ = bundle["coords"]
    truth = bundle["data"]["truth"]
    extent = (x[0] / 1000, x[-1] / 1000, z[-1] / 1000, z[0] / 1000)
    delta_before, delta_after = initial - truth, vp - truth
    limit = max(float(np.abs(delta_before).max()), float(np.abs(delta_after).max()), 1.)
    fig, axes = plt.subplots(2, 3, figsize=(13, 5), layout="constrained")
    for ax, value, title in zip(axes[0], (truth, initial, vp), ("Truth", "Start", "Checkpoint")):
        speed = ax.imshow(value, vmin=float(truth.min()), vmax=float(truth.max()),
                          extent=extent, aspect="auto", cmap="viridis")
        ax.set_title(title)
    fig.colorbar(speed, ax=list(axes[0]), label="Vp (m/s)")
    axes[1, 0].set_axis_off()
    for ax, value, title in zip(axes[1, 1:], (delta_before, delta_after), ("Start − truth", "Checkpoint − truth")):
        error = ax.imshow(value, vmin=-limit, vmax=limit, extent=extent, aspect="auto", cmap="RdBu_r")
        ax.set_title(title)
    fig.colorbar(error, ax=list(axes[1, 1:]), label="Error (m/s)")
    for ax in [*axes[0], *axes[1, 1:]]:
        ax.set(xlabel="x (km)", ylabel="z (km)")
    fig.savefig(out / "velocity_comparison.png", dpi=150)
    plt.close(fig)


def holdout_fields(cfg, bundle, device, *, stage=None):
    """返回固定参考压力和 Vp (m/s) 到同频带留出压力 [炮,时间,道] 的预测函数。"""
    holdout_case = bundle.get("holdout")
    if holdout_case is None:
        from ._marmousi_25m import load_band, make_fast_propagator, make_model, make_survey

        band = stage["band_hz"] if stage else cfg["band_hz"]
        case = load_band(bundle["root"], bundle["manifest"], band, bundle["holdout_ids"] - 1)
        weight = case["taper"] * case["mask"][:, None, :]

        def predict(vp):
            survey = make_survey(case, case["config"], case["pulse"])
            model = make_model(vp, case["rho"], case["config"], device)
            prop = make_fast_propagator(model, survey, device, case["config"])
            import torch
            with torch.no_grad():
                pieces = [prop.forward(shot_index=ids, checkpoint_segments=0)["p"].cpu().numpy()
                          for ids in np.array_split(np.arange(len(weight)), (len(weight) + 1) // 2)]
            return np.concatenate(pieces) * weight

        return case["obs"] * weight, predict
    if not len(holdout_case["source_x"]):
        raise ValueError("观测归档没有独立留出炮")

    cells = int(cfg["pml"]["cells"])
    prep = cfg.get("preprocessing", {})
    direct = bundle.get("holdout_direct") if prep.get("subtract_direct") else None
    taper = bundle.get("holdout_taper", bundle["taper"])
    legacy = cfg["dataset"] == "marmousi_221x601" and "manifest" not in bundle

    def raw(vp, width=cells):
        return pressure(holdout_case, vp, bundle["pulse"], width, device,
                        cfg=cfg, stage=stage, bounds=bundle["bounds"])

    ref = bundle.get("holdout_obs")
    if legacy:
        ref = raw(bundle["data"]["truth"], REFERENCE_CELLS)
        offsets = 12.5 * np.abs(holdout_case["source_x"][:, None] - holdout_case["receiver_x"][None, :])
        taper = make_taper_10s(bundle["coords"][2], offsets[:1, :1], begin_s=5.75, end_s=6.)
        peak = np.max(np.abs(ref * taper), axis=1)
        geometry = offsets > 0
        floor = np.array([.01 * np.median(row[keep]) for row, keep in zip(peak, geometry)])
        taper = taper * (geometry & (peak > floor[:, None]))[:, None, :]
        ref = ref * taper
    elif ref is None:
        ref = raw(bundle["data"]["truth"])
        ref = (ref if direct is None else ref - direct) * taper
    else:
        ref = effective_observation(ref, direct, taper, bundle.get("obs_preprocessed", False))

    valid = bundle.get("holdout_mask")
    if valid is not None:
        ref = ref * valid[:, None, :]

    def predict(vp):
        prediction = effective_observation(raw(vp), direct, taper, False)
        return prediction if valid is None else prediction * valid[:, None, :]

    return ref, predict


def _evaluate_custom_holdout(cfg, bundle, out, vp, device, *, stage=None, initial=None):
    """双后端自定义归档的留出炮相对 L2 评估。"""
    if not len(bundle["holdout_ids"]):
        return None
    ref, predict = holdout_fields(cfg, bundle, device, stage=stage)
    start = bundle["data"]["start"] if initial is None else initial
    initial_l2 = rel_l2_fp64(predict(start), ref)
    prediction = predict(vp)
    metrics = dict(
        backend=resolve_backend(cfg),
        shot_ids=bundle["holdout_ids"].tolist(),
        pressure_relative_l2=dict(
            initial=initial_l2,
            final=rel_l2_fp64(prediction, ref),
        ),
    )
    if cfg.get("diagnostics", {}).get("save_waveforms"):
        # 复用终模留出正演，不额外传播，也不重复保存冻结观测。
        path = out / "holdout_prediction.npz"
        save_npz(path, prediction=prediction, vp=vp, shot_ids=bundle["holdout_ids"],
                 band_hz=(stage or cfg)["band_hz"], time_s=bundle["coords"][2])
        metrics["prediction_sha256"] = sha256(path)
    save_json(out / "holdout_metrics.json", metrics)
    return metrics


def evaluate(cfg, bundle, out, vp, device, *, initial=None, events_only=False, stage=None):
    """保存留出残差、指定事件口径和速度图。events_only 用于单独重放历史事件。"""
    data = bundle["data"]
    initial = data["start"] if initial is None else initial
    summary = dict(model_error=regional_metrics(cfg, bundle, vp, initial),
                   input_fingerprints=bundle["fingerprints"], holdout_shots=bundle["holdout_ids"].tolist())
    if cfg.get("event_reference"):
        summary["event_retest"] = event_retest(cfg, out, bundle, vp, device)
    if not events_only:
        if cfg["dataset"] == "custom_acoustic" or (
                resolve_backend(cfg) == "deepwave" and bundle.get("manifest", {}).get("format") == "dual_backend_observation_v1"):
            holdout_res = _evaluate_custom_holdout(cfg, bundle, out, vp, device, stage=stage, initial=initial)
            if holdout_res is not None:
                summary["holdout"] = holdout_res
        elif cfg["dataset"] == "marmousi_221x601":
            evaluate_holdout(out, bundle["holdout"], data, vp, bundle["pulse"], bundle["coords"][2], device)
        else:
            from ._marmousi_25m import evaluate_holdout as evaluate_holdout_25m, load_band
            band = cfg.get("holdout_band_hz", cfg["band_hz"])
            holdout = load_band(bundle["root"], bundle["manifest"], band, bundle["holdout_ids"] - 1)
            # 8/11 Hz 在细网格上用旧入口一致的物理坐标插值，保留旧留出指标。
            if vp.shape != holdout["vp"].shape:
                from scipy.interpolate import RegularGridInterpolator
                x, z, _ = bundle["coords"]
                points = np.meshgrid(holdout["z"], holdout["x"], indexing="ij")
                np.testing.assert_array_equal(holdout["x"][::2], x)
                np.testing.assert_array_equal(holdout["z"][::2], z)
                vp_holdout = RegularGridInterpolator((z, x), vp, bounds_error=True)(tuple(points)).astype(np.float32)
                np.testing.assert_array_equal(vp_holdout[::2, ::2], vp)
            else:
                vp_holdout = vp
            evaluate_holdout_25m(holdout, vp_holdout, out, device)
        try:
            model_figure(out, bundle, vp, initial)
        except ImportError:
            summary["figure_skipped"] = "matplotlib not installed"
    save_json(out / "evaluation.json", summary)
    return summary


def compare_runs(input_dirs, output_dir, **kwargs):
    """从工作流或 V4-DW 归档重算科研指标和标准图件。"""
    from ._comparison import compare_runs as compare
    return compare(input_dirs, output_dir, **kwargs)


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="按统一科研口径比较 DR-FWI 实验目录")
    parser.add_argument("--input-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--broadband-hz", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument("--v4-frozen", type=Path)
    args = parser.parse_args()
    compare_runs(args.input_dirs, args.output_dir, partial=args.partial, device=args.device,
                 broadband_hz=args.broadband_hz, v4_frozen=args.v4_frozen)


if __name__ == "__main__":
    main()
