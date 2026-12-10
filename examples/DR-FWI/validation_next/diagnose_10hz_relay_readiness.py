"""10 Hz 零更新诊断，仅 25 个训练炮参与切频判断。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dctn, idctn

from p0_common import device_name, load_training, p, read_json, region_masks, repair_models, training
from marmousi_working_window_common import ws_duot_params


BAND = 10
SMOKE_IDS = (1, 15)
REPLAY_LIMIT = 1.e-5


def replay_start(bundle, selected, device):
    """在 64 格 PML 重放两炮，分别核对原始压力和加窗有效道。"""
    case = dict(bundle["case"], source_x=bundle["case"]["source_x"][selected])
    replay = p.pressure(case, bundle["data"]["start"], bundle["pulse"], training.PML_CELLS, device)
    reference = bundle["initial"][selected]
    p.require(replay.shape == reference.shape, "原初模重放与存档尺寸不同")
    rows = []
    for j, position in enumerate(selected):
        weight = bundle["taper"] * bundle["mask"][position][None, :]
        raw_rel = p.rel_l2_fp64(replay[j], reference[j])
        window_rel = p.rel_l2_fp64(replay[j] * weight, reference[j] * weight)
        rows.append(dict(shot_id=int(bundle["ids"][position]), raw_relative_l2=raw_rel,
                         masked_tapered_relative_l2=window_rel,
                         maximum_absolute_difference=float(np.max(np.abs(replay[j] - reference[j]))),
                         passed=bool(max(raw_rel, window_rel) <= REPLAY_LIMIT)))
    return dict(passed=all(row["passed"] for row in rows), tolerance=REPLAY_LIMIT, shots=rows,
                nt=p.NT, dt_s=p.DT, pml_cells=training.PML_CELLS,
                reference_fingerprints=bundle["fingerprints"])


def events_for_shot(obs, prediction, pulse, offset, taper, mask, shot_id):
    """参考压力固定事件位置；单炮复用旧算法后写回原炮号。"""
    result, _ = p.waveform_diagnostics(obs[None], prediction[None], pulse, offset[None], taper)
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
        p.require(n > 0 or not require_all, f"{group} 无参考事件")
        unmatched = sum(not row["matched"] for row in rows)
        risk = sum(row.get("chi", -1.) >= 1. for row in rows)
        stats[group] = dict(total=n, matched=n - unmatched, unmatched=unmatched, risk=risk,
                            failed=unmatched + risk, failure_rate=(unmatched + risk) / n if n else None)
    return stats


def cutover_gates(start, final):
    """在同一参考事件分母和训练炮压力上执行固定门槛。"""
    before, after = start["events"], final["events"]
    p.require(all(before[key]["total"] == after[key]["total"] for key in before), "切频比较的事件分母不同")
    far_limit = min(.10, .5 * before["first_far"]["failure_rate"])
    return dict(pressure=final["pressure_relative_l2"] <= .90 * start["pressure_relative_l2"],
                first_far=after["first_far"]["failure_rate"] <= far_limit,
                late_all=after["late_all"]["failure_rate"] <= .90 * before["late_all"]["failure_rate"])


def gradient_report(gradient, regions, target_remaining, target_total):
    """同一 Vp 网格上的原始梯度幅度、频谱和真值方向投影。"""
    sediment = gradient[p.WATER_ROWS:]
    fluctuation = sediment - sediment.mean()
    power = np.abs(np.fft.fft2(fluctuation)) ** 2
    fx = np.fft.fftfreq(sediment.shape[1], 12.5)
    fz = np.fft.fftfreq(sediment.shape[0], 12.5)
    radial = np.hypot(fx[None, :], fz[:, None])
    band = (radial >= 1 / 400.) & (radial <= 1 / 200.)
    total = power.sum()
    p.require(total > 0, "梯度波数能量为空")
    shallow_mask = regions["center_shallow"]
    deep_mask = regions["center_deep"] | regions["left_deep"] | regions["right_deep"]
    shallow_energy = np.square(gradient[shallow_mask]).sum()
    stats = dict(rms_by_region={key: p.rms_fp64(gradient[mask]) for key, mask in regions.items()},
                 max_abs=float(np.abs(sediment).max()),
                 energy_deep_to_center_shallow=float(np.square(gradient[deep_mask]).sum() / shallow_energy)
                 if shallow_energy else None, band_200_400_energy_fraction=float(power[band].sum() / total))
    projections = {}
    for key in ("center_deep", "left_deep", "right_deep"):
        mask = regions[key]
        direction = -gradient[mask]
        norm_direction = np.linalg.norm(direction)
        projections[key] = {}
        for label, target in (("remaining", target_remaining), ("total", target_total)):
            delta = target[mask].astype(np.float64)
            energy = np.dot(delta, delta)
            dot = np.dot(direction, delta)
            projections[key][label] = dict(
                cosine=float(dot / (norm_direction * np.sqrt(energy))) if energy and norm_direction else None,
                coefficient_gradient_on_target=float(dot / energy) if energy else None)
    return stats, projections, power, fx, fz


def slow_error(vp, truth, regions):
    """以反射边界 DCT 低通沉积层慢度误差，波长 >150 m，输出 s/m。"""
    change = 1. / vp[p.WATER_ROWS:].astype(np.float64) - 1. / truth[p.WATER_ROWS:].astype(np.float64)
    nz, nx = change.shape
    radial = np.hypot(np.arange(nx)[None, :] / (2 * nx * 12.5),
                      np.arange(nz)[:, None] / (2 * nz * 12.5))
    spectrum = dctn(change, norm="ortho")
    spectrum[radial >= 1 / 150.] = 0.
    low = idctn(spectrum, norm="ortho")
    return {key: p.rms_fp64(low[mask[p.WATER_ROWS:]]) for key, mask in regions.items()}


def forward(out, label, case, vp, pulse, device):
    """三炮无梯度微批生成压力，保持原始炮号顺序。"""
    predictions = []
    for begin in range(0, len(case["source_x"]), training.FORWARD_BATCH):
        p.status(out, "forward", model=label, completed_shots=begin, total_shots=len(case["source_x"]))
        batch_case = dict(case, source_x=case["source_x"][begin:begin + training.FORWARD_BATCH])
        predictions.append(p.pressure(batch_case, vp, pulse, training.PML_CELLS, device))
    return np.concatenate(predictions)


def figures(out, reports, gradients, spacing):
    models = list(reports)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, category, title in zip(axes, ("first", "late_candidate"), ("First arrivals", "Late candidates")):
        for model in models:
            rows = reports[model].values()
            lags = [row["lag_s"] * 1000 for row in rows if row["event"] == category and row["matched"]
                    and (category != "first" or row["offset_m"] >= 4000)]
            axis.hist(lags, bins=np.arange(-250, 261, 10), histtype="step", label=model)
        axis.set(title=title, xlabel="Lag (ms)", ylabel="Matched events")
        axis.legend()
    fig.savefig(out / "event_lags.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(len(models), 2, figsize=(10, 2.8 * len(models)), layout="constrained", squeeze=False)
    for row, model in zip(axes, models):
        for axis, arm in zip(row, training.ARMS):
            grad = gradients[model][arm]
            rms = p.rms_fp64(grad[p.WATER_ROWS:])
            image = axis.imshow(grad / rms, cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto",
                                extent=(0., spacing * (grad.shape[1] - 1) / 1000,
                                        spacing * (grad.shape[0] - 1) / 1000, 0.))
            axis.set(title=f"{model} · {arm}", xlabel="x (km)", ylabel="z (km)")
    fig.colorbar(image, ax=axes, label="Gradient / sediment RMS")
    fig.savefig(out / "physical_gradients.png", dpi=150)
    plt.close(fig)


def run(out, smoke):
    device = device_name()
    p.status(out, "inputs", band_hz=BAND)
    bundle = load_training(BAND)
    data = bundle["data"]
    v0, truth = data["start"], data["truth"]
    models, archived = repair_models(data)
    models = dict(initial=v0, **models)
    x, z, t = bundle["coords"]
    regions = region_masks(x, z)
    pulse = bundle["pulse"]
    selected = np.flatnonzero(np.isin(bundle["ids"], SMOKE_IDS)) if smoke else np.arange(bundle["ids"].size)
    if smoke:
        p.require(tuple(bundle["ids"][selected]) == SMOKE_IDS, "两炮预检炮号不一致")
        p.status(out, "replay_start", shot_ids=list(SMOKE_IDS))
        replay = replay_start(bundle, selected, device)
        p.save_json(out / "replay_start.json", replay)
        p.require(replay["passed"], "两炮原初模 10 Hz 压力重放失败")
    else:
        smoke_dir = out.parent / "a_smoke"
        replay = read_json(smoke_dir / "replay_start.json")
        p.require(read_json(smoke_dir / "run_status.json")["state"] == "passed"
                  and replay["passed"] and replay["reference_fingerprints"] == bundle["fingerprints"],
                  "25 炮诊断需要同一冻结输入的完整两炮预检")
    case = dict(bundle["case"], source_x=bundle["case"]["source_x"][selected])
    obs = bundle["obs"][selected]
    mask = bundle["mask"][selected]
    taper = bundle["taper"]
    weight = mask[:, None, :] * taper
    reference = obs * weight
    losses = {arm: p.WindowLoss(arm, BAND, taper, mask, device) for arm in training.ARMS}
    metrics, reports, gradient_arrays, eval_only = {}, {}, {}, {}
    for label, vp in models.items():
        pred = bundle["initial"][selected] if label == "initial" else forward(out, label, case, vp, pulse, device)
        pressure_error = p.rel_l2_fp64(pred * weight, reference)
        reports[label] = collect_events(obs, pred, bundle, selected)
        rows = reports[label]
        if label != "initial":
            p.require(rows.keys() == reports["initial"].keys(), f"{label} 参考事件键发生变化")
        metrics[label] = dict(pressure_relative_l2=pressure_error, events=event_stats(list(rows.values())),
                              by_shot={int(shot): dict(
                                  pressure_relative_l2=p.rel_l2_fp64(pred[j] * weight[j], reference[j]),
                                  events=event_stats([row for row in rows.values() if row["shot_id"] == shot],
                                                     require_all=False))
                                       for j, shot in enumerate(bundle["ids"][selected])})
        p.status(out, "adjoints", model=label)
        objectives, adjoints, sinkhorn = {}, {}, {}
        for arm, loss in losses.items():
            loss.sinkhorn.clear()
            objectives[arm], adjoints[arm] = p.loss_adjoint(loss, pred, obs, device, split=True)
            sinkhorn[arm] = list(loss.sinkhorn)
        p.status(out, "physical_gradients", model=label, shots=int(selected.size))
        grads = p.physical_gradients(case, vp, pulse, training.PML_CELLS, adjoints, device)
        del adjoints
        gradient_arrays[label] = grads
        eval_only[label] = dict(lowpass_slowness_rms_s_m=slow_error(vp, truth, regions), gradient_projection={})
        metrics[label].update(objectives=objectives, sinkhorn=sinkhorn, physical_gradient={})
        arrays = {}
        for arm, grad in grads.items():
            grad[:p.WATER_ROWS] = 0.
            stats, projection, spectrum, fx, fz = gradient_report(grad, regions, truth - vp, truth - v0)
            metrics[label]["physical_gradient"][arm] = stats
            eval_only[label]["gradient_projection"][arm] = projection
            arrays.update({f"{arm}_spectrum_power": spectrum, arm: grad})
        p.save_npz(out / f"gradients_{label}.npz", **arrays, kx_cycles_m=fx, kz_cycles_m=fz)
        p.save_json(out / f"events_{label}.json", list(rows.values()))

    common = [key for key in reports["initial"] if all(rows[key]["matched"] for rows in reports.values())]
    common_stats = {label: event_stats([rows[key] for key in common], require_all=False)
                    for label, rows in reports.items()}
    gates = {label: cutover_gates(metrics["initial"], metrics[label]) for label in training.ARMS}
    if not smoke:
        p.status(out, "holdout_eval_only")
        holdout = bundle["holdout"]
        obs_h = p.pressure(holdout, truth, pulse, training.REFERENCE_CELLS, device)
        geometry = holdout["source_x"][:, None] != holdout["receiver_x"][None, :]
        peaks = np.max(np.abs(obs_h * taper), axis=1)
        thresholds = np.array([.01 * np.median(row[keep]) for row, keep in zip(peaks, geometry)])
        weight_h = (geometry & (peaks > thresholds[:, None]))[:, None, :] * taper
        reference_h = obs_h * weight_h
        for label, vp in models.items():
            predicted = forward(out, f"holdout_{label}", holdout, vp, pulse, device)
            eval_only[label]["holdout_pressure_relative_l2"] = dict(
                all_shots=p.rel_l2_fp64(predicted * weight_h, reference_h),
                by_shot={shot: p.rel_l2_fp64(predicted[j] * weight_h[j], reference_h[j])
                         for j, shot in enumerate(p.HOLDOUT)})
    ready = all(all(arm.values()) for arm in gates.values())
    decision = "SMOKE_ONLY" if smoke else ("READY_FOR_10HZ_RELAY" if ready else "EXTEND_6HZ_FIRST")
    p.save_json(out / "readiness_10hz_summary.json", dict(
        decision=decision, band_hz=BAND, training_shots=bundle["ids"][selected].tolist(),
        ws_config=dict(ws_duot_params(p.DT, p.NT, BAND), **p.WS_CONFIG),
        fingerprints=bundle["fingerprints"], archived_6hz=archived,
        train_diagnostics=metrics, common_matched_events=common_stats, gates=gates, eval_only=eval_only))
    figures(out, reports, gradient_arrays, spacing=x[1] - x[0])
    p.status(out, "readiness", "passed" if smoke or ready else "stopped_by_gate", decision=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-shots", type=int, choices=(2, 25), default=25)
    args = parser.parse_args()
    p.require(args.out.is_dir() and not (args.out / "run_status.json").exists(), "须使用新的试验目录")
    try:
        run(args.out.resolve(), smoke=args.max_shots == 2)
    except Exception as error:
        p.status(args.out, "exception", "failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
