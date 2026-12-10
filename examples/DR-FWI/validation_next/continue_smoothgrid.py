"""从第 20 步完整状态延续 6 Hz，并在冻结参考事件上复测切频。"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from diagnose_10hz_relay_readiness import collect_events, cutover_gates, event_stats, forward
from diagnose_cnn_drift import STOP1
from p0_common import REPAIR, device_name, load_training, original, p, read_json, region_masks, repair, repair_models, training


END_UPDATE = 40


def restore_grid(kind, device, initial, archived):
    """恢复原平滑参数、完整 Adam、调度器与计数，再核对物理 Vp（m/s）。"""
    path = REPAIR / f"smooth_grid_{kind}"
    recipe = read_json(path / "recipe.json")
    p.require(recipe["method"] == "smooth_grid" and recipe["arm"] == kind
              and recipe["seed"] == p.SEED and recipe["sediment_mean_centered_before_clipping"]
              and recipe["grid_sigma_cells"] == repair.SIGMA and recipe["checkpoints"] == p.CHECKPOINTS
              and recipe["pml_cells"] == training.PML_CELLS and recipe["batch_size"] == 25,
              f"{kind} 冻结配置不一致")
    saved = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=True)
    network = repair.make_network("smooth_grid", device)
    network.load_state_dict(saved["network"])
    optimizer = torch.optim.Adam(network.parameters(), lr=recipe["lr"], eps=recipe["adam_eps"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1.)
    optimizer.load_state_dict(saved["adam"])
    scheduler.load_state_dict(saved["scheduler"])
    epoch = saved["update"]
    steps = [int(state["step"]) for state in optimizer.state.values()]
    p.require(epoch == recipe["updates"] == scheduler.last_epoch == 20 and steps == [20]
              and scheduler.gamma == scheduler.step_size == 1
              and scheduler.get_last_lr() == [group["lr"] for group in optimizer.param_groups] == [recipe["lr"]]
              and all(group["eps"] == recipe["adam_eps"] for group in optimizer.param_groups),
              "Adam 或调度器恢复的状态与第 20 步配方不一致")
    rebuilt = repair.constrained_model(network, torch.as_tensor(initial, device=device))
    difference = float(np.max(np.abs(rebuilt - archived)))
    # GPU 原设备要求逐点复现。CPU 预检允许卷积后端舍入，实际续跑仍用原卡。
    limit = 1.e-6 if device != "cpu" else 1.e-3
    p.require(difference <= limit, f"{kind} 重建 Vp 与第 20 步存档不同: {difference:.6g} m/s")
    evidence = dict(update=epoch, adam_steps=steps, scheduler_last_epoch=scheduler.last_epoch,
                    lr=scheduler.get_last_lr(), reconstruction_max_abs_m_s=difference)
    return network, optimizer, scheduler, recipe, evidence


def continue_grid(out, kind, device):
    """从第 21 步执行冻结的 6 Hz L2 或 WS-dUOT 更新，单位 m/s。"""
    p.status(out, "restore_step20", arm=kind)
    bundle = load_training(6)
    data = bundle["data"]
    start, truth = data["start"], data["truth"]
    archived, fingerprints = repair_models(data)
    network, optimizer, scheduler, recipe, evidence = restore_grid(kind, device, start, archived[kind])
    p.require(recipe["torch"] == str(torch.__version__)
              and recipe["visible_gpu"] == os.environ.get("CUDA_VISIBLE_DEVICES"),
              "续跑需使用原 GPU 和 Torch")
    pressure_rms = p.rms_fp64(np.transpose(bundle["obs"] * bundle["taper"], (0, 2, 1))[bundle["mask"]])
    p.require(pressure_rms == recipe["reference_pressure_rms"]
              and recipe["training_shots"] == bundle["ids"].tolist() and recipe["holdout_shots"] == list(p.HOLDOUT),
              "训练压力尺度或炮集与原配置不符")
    x, z, t = bundle["coords"]
    sediment = region_masks(x, z)["sediment"]
    prop, survey = p.operator(bundle["case"], start, bundle["pulse"], recipe["pml_cells"], device, network=network)
    prop.model.forward()
    p.require(np.array_equal(prop.model.get_model("vp"), archived[kind]), "传播模型与归档第 20 步 Vp 不一致")
    observation = p.imaging.SeismicData(survey)
    observation.data = {"p": bundle["obs"]}
    loss = repair.ScaledLoss(kind, 6, bundle["taper"], bundle["mask"], device, recipe["l2_scale"])
    fwi = p.imaging.DIP_AcousticFWI(prop, prop.model, loss, observation, optimizer=optimizer,
                                    scheduler=scheduler, waveform_normalize=False)
    p.save_json(out / "resume_manifest.json", dict(archived_recipe=recipe, archived_sha256=fingerprints[kind],
                                                   input_fingerprints=bundle["fingerprints"], **evidence))
    previous = archived[kind]
    history = []
    for step in range(evidence["update"] + 1, END_UPDATE + 1):
        p.status(out, "6hz_training", arm=kind, completed_updates=step - 1, total_updates=END_UPDATE)
        loss.sinkhorn.clear()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        fwi.forward(iteration=1, start_iter=step - 1, batch_size=recipe["batch_size"],
                    checkpoint_segments=recipe["checkpoints"])
        torch.cuda.synchronize()
        vp, objective = fwi.iter_vp[-1], float(fwi.iter_loss[-1])
        p.require(np.isfinite(objective) and np.isfinite(vp).all() and vp.min() >= p.BOUNDS[0] and vp.max() <= p.BOUNDS[1]
                  and np.array_equal(vp[:p.WATER_ROWS], start[:p.WATER_ROWS])
                  and np.array_equal(fwi.iter_rho[-1], data["rho"]), f"第 {step} 步物性或数值约束失败")
        with torch.no_grad():
            raw_mean = float(network()[p.WATER_ROWS:].double().mean())
        history.append(dict(update=step, objective_before_update=objective,
                            elapsed_s=time.monotonic() - tick, rms_step_m_s=p.rms_fp64((vp - previous)[sediment]),
                            preclip_increment_mean_m_s=raw_mean, cumulative_update=repair.structure(vp, start, truth),
                            model_after_update=training.update_regions(vp, start, truth, x, z, sediment),
                            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                            sinkhorn_stats=list(loss.sinkhorn)))
        previous = vp
        p.save_json(out / "history.json", history)
        p.save_npz(out / "history.npz", update=np.arange(21, step + 1), vp=np.stack(fwi.iter_vp),
                   initial_vp=start, resumed_vp=archived[kind])
        if step % 5 == 0:
            temporary = out / "checkpoint.pt.tmp"
            torch.save(dict(update=step, network=network.state_dict(), adam=optimizer.state_dict(),
                            scheduler=scheduler.state_dict()), temporary)
            temporary.replace(out / "checkpoint.pt")
    p.require(scheduler.last_epoch == END_UPDATE and all(int(state["step"]) == END_UPDATE
              for state in optimizer.state.values()), "第 40 步计数核验失败")
    p.save_npz(out / "final_model.npz", vp=vp, delta_vp=vp - start, rho=data["rho"])
    p.status(out, "holdout_6hz", arm=kind, completed_updates=END_UPDATE)
    original.evaluate_holdout(out, bundle["holdout"], data, vp, bundle["pulse"], t, device)
    return vp


def lag_statistics(rows):
    """统计匹配后 χ≥1 的失败首波有符号时移（ms），未匹配事件单独计数。"""
    stats = {}
    intervals = {"5_to_6_km": lambda offset: 5000. <= offset <= 6000.,
                 "over_6_km": lambda offset: offset > 6000.}
    for key, within in intervals.items():
        section = [row for row in rows if row["event"] == "first" and within(row["offset_m"])]
        p.require(bool(section), f"{key} 参考道为空")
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


def retest(out, arm, vp, device):
    """只复测 10 Hz 三项切频指标；复用 P0 原初模和第 20 步存档。"""
    bundle = load_training(10)
    stop = STOP1 / "a_training"
    saved = read_json(stop / "readiness_10hz_summary.json")
    p.require(saved["fingerprints"] == bundle["fingerprints"]
              and saved["training_shots"] == bundle["ids"].tolist(), "复测与停靠点 1 的输入不同")
    initial = read_json(stop / "events_initial.json")
    old = read_json(stop / f"events_{arm}.json")
    pred = forward(out, "10hz_step40", bundle["case"], vp, bundle["pulse"], device)
    current = collect_events(bundle["obs"], pred, bundle, np.arange(len(bundle["ids"])))
    p.require(set(current) == {event_key(row) for row in initial} == {event_key(row) for row in old},
              "第 40 步与历史的参考事件身份不一致")
    rows = list(current.values())
    metrics = event_stats(rows)
    p.require(metrics["first_far"]["total"] == 845, "复测远偏移固定样本数异常")
    weight = bundle["mask"][:, None, :] * bundle["taper"]
    rel = p.rel_l2_fp64(pred * weight, bundle["obs"] * weight)
    train = {label: {key: saved["train_diagnostics"][name][key] for key in ("pressure_relative_l2", "events")}
             for label, name in (("initial", "initial"), ("step20", arm))}
    train["step40"] = dict(pressure_relative_l2=rel, events=metrics)
    gates = cutover_gates(train["initial"], train["step40"])
    p.save_json(out / "events_10hz_step40.json", rows)
    p.save_json(out / "retest_10hz.json", dict(
        arm=arm, fixed_event_keys_verified=True, train_diagnostics=train, gates=gates, ready=all(gates.values()),
        lag_sign="synthetic_minus_reference; positive means synthetic arrives later",
        signed_failed_first_arrivals={key: lag_statistics(rows) for key, rows in
                                      (("initial", initial), ("step20", old), ("step40", rows))},
        bias_does_not_identify_centering_causality=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=training.ARMS, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    p.require(out.is_dir() and not (out / "run_status.json").exists(), "须使用新结果目录")
    try:
        device = device_name()
        final = continue_grid(out, args.arm, device)
        retest(out, args.arm, final, device)
        p.status(out, "retest_10hz", "completed", arm=args.arm, completed_updates=END_UPDATE,
                 ready_for_10hz=read_json(out / "retest_10hz.json")["ready"])
    except Exception as error:
        p.status(out, "exception", "failed", arm=args.arm, error=f"{type(error).__name__}: {error}")
        raise
