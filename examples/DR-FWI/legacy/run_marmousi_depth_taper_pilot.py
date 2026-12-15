"""复用冻结 9 炮双臂预演，复核深度增量衰减和 5 Hz 实际起点标定。"""

import argparse
from copy import deepcopy
import gc
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import run_marmousi_working_inversion as inversion
from prepare_marmousi_observations import HOLDOUT, read_json, sha256
from run_marmousi_working_inversion import DepthTaperedCNN
from run_sc_wsuot_small import save_json, save_npz
from run_sc_wsuot_wide import validate_recipe
from supervise_marmousi_formal import publish, require, run_child


DEPTH = dict(inversion.DEFAULT_DEPTH_TAPER)
LIMITS = dict(min_half_cycle_fraction=.80, max_bottom500_increase_m_s=10., slowness_sigma_m=150.,
              max_sinkhorn_residual_s2=1.e-5, first_step_rms_tolerance=.05)
TARGET_RMS_M_S = dict(inversion.DEFAULT_TARGET_RMS)


def make_fwi(case, band, kind, start, spec, world, device):
    """沿用冻结目标和传播器，为 CNN 增量接入单层固定深度倍率。"""
    merged = spec if "depth_taper" in spec else dict(spec, depth_taper=DEPTH)
    fwi, optimizer, scheduler = inversion.make_fwi(case, band, kind, start, merged, world, device)
    fwi.model.forward()
    np.testing.assert_array_equal(fwi.model.get_model("vp"), start)
    return fwi, optimizer, scheduler


def calibrate(case, band, kind, start, spec, world, device):
    """以实测首步全炮梯度标定 Adam 学习率，全部 RMS 用物理 m/s 计算。"""
    target = TARGET_RMS_M_S[band]
    fwi, _, _ = make_fwi(case, band, kind, start, spec, world, device)
    model = fwi.model
    initial = deepcopy(model.state_dict())
    vp, objective, residual = inversion.update(fwi, spec, 0, device)
    rate = spec["lr"]
    trials = []
    for trial in range(3):
        rms = inversion.rms_fp64(vp - start)
        require(np.isfinite(rms) and rms > 0., f"{band} Hz {kind} 首步更新为零或非有限")
        trials.append(dict(lr=rate, rms_m_s=rms))
        if abs(rms / target - 1.) <= .02 or trial == 2:
            break
        rate *= target / rms
        # 第一轮微批已汇总全局梯度。重置权重和 Adam 记忆，复用该梯度改变首步步长。
        model.load_state_dict(initial)
        torch.optim.Adam(model.parameters(), lr=rate).step()
        model.forward()
        vp = model.get_model("vp")
    best = min(trials, key=lambda row: abs(row["rms_m_s"] - target))
    start_hash = hashlib.sha256(start.tobytes()).hexdigest()
    return dict(target_rms_m_s=target, native_loss=objective, max_sinkhorn_residual_s2=residual,
                trials=trials, selected=best, start_sha256=start_hash)


def train_arm(case, band, kind, start, recipe, output, rank, world, device):
    """在已冻结学习率下训练并记录每步整体与底部增量（m/s），原子保存断点。"""
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        validate_recipe(output / "recipe.json", recipe)
    inversion.coarse.dist_barrier()
    spec = recipe["recipe"]
    fwi, optimizer, scheduler = make_fwi(case, band, kind, start, spec, world, device)
    history, models, vp = [], [], start
    path = output / "checkpoint.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu")
        fwi.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, models = state["history"], state["models"]
        vp = models[-1]
        fwi.model.forward()
        np.testing.assert_allclose(fwi.model.get_model("vp"), vp, atol=1.e-3, rtol=0.)
    for step in range(len(history), spec["updates"]):
        previous = vp
        t0 = time.perf_counter()
        vp, loss, residual = inversion.update(fwi, spec, step, device)
        inversion.synchronize(device)
        delta = vp - previous
        delta_deep = delta[case["z"] >= 3000.]
        rms = inversion.rms_fp64(delta)
        row = dict(update=step + 1, wall_s=time.perf_counter() - t0, native_loss=loss,
                   update_rms_m_s=rms, update_mean_m_s=float(delta.mean(dtype=np.float64)),
                   bottom500_update_rms_m_s=inversion.rms_fp64(delta_deep),
                   bottom500_update_mean_m_s=float(delta_deep.mean(dtype=np.float64)),
                   max_sinkhorn_residual_s2=residual, model_error=inversion.regional_errors(vp, case))
        history.append(row)
        models.append(vp)
        if rank == 0:
            temporary = output / "checkpoint.pt.tmp"
            torch.save(dict(model=fwi.model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), history=history, models=models), temporary)
            temporary.replace(path)
            save_json(output / "history.json", history)
            print(f"{output} {step + 1}/{spec['updates']}，全域更新 {rms:.3f} m/s，"
                  f"深部更新 {row['bottom500_update_rms_m_s']:.3f} m/s", flush=True)
        inversion.coarse.dist_barrier()
        if step == 0:
            calibrated = recipe["first_step"]["selected"]["rms_m_s"]
            require(abs(rms / calibrated - 1.) <= LIMITS["first_step_rms_tolerance"],
                    f"{band} Hz {kind} 重跑首步与标定不一致")
        require(residual < LIMITS["max_sinkhorn_residual_s2"], f"{band} Hz {kind} Sinkhorn 残差超限 {residual}")
    if rank == 0:
        save_json(output / "history.json", history)
        save_npz(output / "final.npz", vp=vp, x=case["x"], z=case["z"], history_vp=np.asarray(models))
    inversion.coarse.dist_barrier()
    return vp


def frozen_inputs(pilot):
    """核对冻结炮集及预演两臂方案，返回同一 9 个训练炮。"""
    data = pilot / "observations"
    digest = sha256(data / "manifest.json")
    manifest = read_json(data / "manifest.json")
    pilot_recipe = read_json(pilot / "calibration/pilot_recipe.json")
    indices = np.asarray(pilot_recipe["shot_indices"], dtype=int)
    require(pilot_recipe["data_manifest_sha256"] == digest, "旧预演炮集指纹不符")
    require(len(indices) == 9 and len(np.unique(indices)) == 9 and
            np.isin(indices, manifest["train_shot_indices"]).all() and not np.isin(indices, HOLDOUT).any(),
            "复核需要原始的 9 个训练炮")
    return data, manifest, digest, pilot_recipe, indices


def train(pilot, out):
    """双卡按炮并行，先完成两臂 3 Hz，再各自从实际终模进入 5 Hz。"""
    data, manifest, digest, pilot_recipe, indices = frozen_inputs(pilot)
    controls = read_json(out / "recipe.json")
    depth_taper = inversion.validate_depth_taper(controls["depth_taper"])
    require(controls["data_manifest_sha256"] == digest and depth_taper is not None,
            "复核输入或深度衰减和冻结方案不一致")
    stages = controls["pilot_control"]
    torch.set_num_threads(2)
    rank, world, device = inversion.coarse.init_distributed("cuda:0")
    try:
        require(world == 2, "复核使用与原预演一致的双卡按炮并行")
        local = indices[inversion.coarse.shot_shard(len(indices), rank, world)]
        starts = {}
        for band in (3, 5):
            case = inversion.load_band(data, manifest, band, local)
            if band == 3:
                starts = {arm: case["start"] for arm in inversion.ARMS}
            rates = {}
            for arm, kind in inversion.ARMS.items():
                initial = dict(stages[arm][str(band)], depth_taper=depth_taper)
                rates[arm] = calibrate(case, band, kind, starts[arm], initial, world, device)
                gc.collect()
                torch.cuda.empty_cache()
            rms = [record["selected"]["rms_m_s"] for record in rates.values()]
            tolerance = LIMITS["first_step_rms_tolerance"]
            ratio = max(rms) / min(rms)
            passed = ratio <= 1. + tolerance and all(abs(row["selected"]["rms_m_s"] / TARGET_RMS_M_S[band] - 1.)
                                                     <= tolerance for row in rates.values())
            passed &= all(row["max_sinkhorn_residual_s2"] < LIMITS["max_sinkhorn_residual_s2"]
                          for row in rates.values())
            if rank == 0:
                save_json(out / f"calibration_{band}hz.json", dict(arms=rates, rms_ratio=ratio, passed=passed))
            inversion.coarse.dist_barrier()
            require(passed, f"{band} Hz 标定未通过，实测首步 RMS {rms} m/s")
            for arm, kind in inversion.ARMS.items():
                spec = dict(stages[arm][str(band)], lr=rates[arm]["selected"]["lr"], depth_taper=depth_taper)
                output = out / "coarse" / arm / f"band_{band}hz"
                recipe = dict(recipe=spec, band=band, kind=kind, shots=indices.tolist(),
                              data_manifest_sha256=digest, model_config=case["config"], first_step=rates[arm],
                              depth_taper=depth_taper, ranks=world, code=controls["code"])
                starts[arm] = train_arm(case, band, kind, starts[arm], recipe, output, rank, world, device)
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        inversion.coarse.cleanup_distributed()


def model_metrics(velocity, truth, z, dx):
    """12.5 m 真值口径下计算原始速度、去均值结构及低波数慢度误差。"""
    return inversion.model_metrics(velocity, truth, z, dx, slowness_sigma_m=LIMITS["slowness_sigma_m"])


def evaluate(pilot, baseline_root, out):
    """比较初模、旧预演与修正版，冻结门槛在读取修正版波形前已写入。"""
    data, manifest, digest, _, _ = frozen_inputs(pilot)
    baseline_summary = baseline_root / "holdout.json"
    controls = read_json(out / "recipe.json")
    for path, expected in controls["baseline_sha256"].items():
        require(sha256(Path(path)) == expected, "8 Hz 基线归档指纹变化")
    with np.load(data / "fine.npz") as grid:
        truth, start, x, z = (grid[key] for key in ("vp", "start", "x", "z"))
    with np.load(baseline_root / "holdout.npz") as archive:
        np.testing.assert_array_equal(archive["vp"], start)
        np.testing.assert_array_equal(archive["shot_indices"], HOLDOUT)
    torch.set_num_threads(2)
    device = "cuda:0"
    for arm in inversion.ARMS:
        folder = out / "handoff" / arm
        folder.mkdir(parents=True)
        inversion.handoff(data, manifest, out / "coarse", folder, arm, device, None)
    fine_dx = float(x[1] - x[0])
    baseline = read_json(baseline_summary)
    b_model = model_metrics(start, truth, z, fine_dx)
    revised, old = {}, {}
    for arm in inversion.ARMS:
        for root, table in ((pilot, old), (out, revised)):
            folder = root / "handoff" / arm
            with np.load(folder / "holdout.npz") as archive:
                np.testing.assert_array_equal(archive["x"], x)
                np.testing.assert_array_equal(archive["z"], z)
                model = model_metrics(archive["vp"], truth, z, fine_dx)
            result = read_json(folder / "handoff.json")
            require(result["data_manifest_sha256"] == digest, "交接炮集指纹不符")
            deep_increase = result["model_error"]["bottom500"]["rmse_m_s"] - baseline["model_error"]["bottom500"]["rmse_m_s"]
            tests = dict(holdout_half_cycle=result["pass_fraction"] >= LIMITS["min_half_cycle_fraction"] and
                         result["pass_fraction"] > baseline["pass_fraction"],
                         waveform_rms=result["pressure_relative_rms"] < baseline["pressure_relative_rms"],
                         slowness_rmse=model["low_wavenumber_slowness_rmse_us_m"] < b_model["low_wavenumber_slowness_rmse_us_m"],
                         structure_rmse=model["structure_rmse_m_s"] < b_model["structure_rmse_m_s"],
                         bottom500_guard=deep_increase <= LIMITS["max_bottom500_increase_m_s"])
            table[arm] = dict(holdout=result, model=model, bottom500_rmse_increase_m_s=deep_increase, tests=tests)
    actual_rms, objectives = {}, {}
    for band in (3, 5):
        histories = {arm: read_json(out / "coarse" / arm / f"band_{band}hz/history.json") for arm in inversion.ARMS}
        rms = {arm: history[0]["update_rms_m_s"] for arm, history in histories.items()}
        actual_rms[str(band)] = dict(rms_m_s=rms, ratio=max(rms.values()) / min(rms.values()))
        for arm, history in histories.items():
            losses = np.asarray([row["native_loss"] for row in history])
            early, late = float(np.median(losses[:5])), float(np.median(losses[-5:]))
            objectives[f"{arm}_{band}hz"] = dict(early_median=early, late_median=late, decreased=late < early)
    passed = (all(all(result["tests"].values()) for result in revised.values()) and
              all(row["decreased"] for row in objectives.values()) and
              all(row["ratio"] <= 1. + LIMITS["first_step_rms_tolerance"] for row in actual_rms.values()))
    save_json(out / "pilot_gate.json", dict(passed=passed, limits=LIMITS, actual_first_step=actual_rms, objectives=objectives,
              baseline=dict(holdout=baseline, model=b_model), previous=old, revised=revised,
              data_manifest_sha256=digest))


def launch(pilot, baseline, out, *, depth_taper=None, micro_batch=None, checkpoint_segments=None):
    """提交本轮唯一 9 炮复核，独立归档全部数值检查和可放行判据。"""
    _, _, digest, old_recipe, indices = frozen_inputs(pilot)
    gpu = [card[1] for card in read_json(pilot / "job.json")["gpu"]]
    require(len(gpu) == 2, "原预演需有两张已验证 GPU")
    baseline_files = tuple(baseline / name for name in ("holdout.json", "holdout.npz"))
    baseline_recipe = read_json(baseline.with_suffix(".json"))
    require(baseline_recipe["data_manifest_sha256"] == digest and baseline_recipe["band"] == 8,
            "复用的 8 Hz 平滑初模基线与观测归档不符")
    taper = inversion.validate_depth_taper(DEPTH if depth_taper is None else depth_taper)
    stages = deepcopy(old_recipe["stages"])
    for arm in inversion.ARMS:
        for band in ("3", "5"):
            if micro_batch is not None:
                stages[arm][band]["micro_batch"] = int(micro_batch)
            if checkpoint_segments is not None:
                stages[arm][band]["checkpoint_segments"] = int(checkpoint_segments)
            stages[arm][band]["depth_taper"] = taper
    out.mkdir(parents=True)
    code = inversion.code_identity()
    code["files"][str(Path(__file__).resolve())] = sha256(Path(__file__))
    save_json(out / "recipe.json", dict(pilot=str(pilot), data_manifest_sha256=digest, shots=indices.tolist(),
              depth_taper=taper, limits=LIMITS, pilot_control=stages,
              targets_m_s={str(band): rms for band, rms in TARGET_RMS_M_S.items()},
              baseline_sha256={str(path): sha256(path) for path in baseline_files}, gpu=gpu, code=code))
    args = [str(Path(__file__).resolve()), "--pilot", str(pilot), "--baseline", str(baseline), "--out", str(out)]
    try:
        run_child(out, "train", [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
                  "--nproc_per_node=2", *args, "--worker", "train"], gpu)
        run_child(out, "handoff", [sys.executable, "-u", *args, "--worker", "evaluate"], gpu[:1])
        result = out / "pilot_gate.json"
        status = "passed" if read_json(result)["passed"] else "stopped_by_gate"
        publish(out, status, "pilot_gate", result=str(result))
    except Exception as exc:
        publish(out, "failed", "pilot", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--micro-batch", type=int, default=5, help="25 m 复核微批大小（默认 5）")
    parser.add_argument("--checkpoint-segments", type=int, default=32, help="25 m 检查点分段（默认 32）")
    parser.add_argument("--depth-taper-start", type=float, default=DEPTH["start_m"])
    parser.add_argument("--depth-taper-end", type=float, default=DEPTH["end_m"])
    parser.add_argument("--depth-taper-min", type=float, default=DEPTH["minimum_multiplier"])
    parser.add_argument("--worker", choices=("train", "evaluate"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    pilot, baseline, out = args.pilot.resolve(), args.baseline.resolve(), args.out.resolve()
    if args.worker == "train":
        train(pilot, out)
    elif args.worker == "evaluate":
        evaluate(pilot, baseline, out)
    else:
        taper = dict(start_m=args.depth_taper_start, end_m=args.depth_taper_end, minimum_multiplier=args.depth_taper_min)
        launch(pilot, baseline, out, depth_taper=taper, micro_batch=args.micro_batch,
               checkpoint_segments=args.checkpoint_segments)


if __name__ == "__main__":
    main()
