"""监督已启动的 Marmousi-2 预演，通过实测门槛后接力全 78 炮双臂反演。"""

import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import run_marmousi_working_inversion as inversion
from prepare_marmousi_observations import HOLDOUT, REPO, read_json, sha256
from run_sc_wsuot_small import save_json


ARMS = ("A", "B")
REGIONS = ("full", "bottom500", "left", "right")
INTERVAL_S = 1800
TARGET_RMS_BY_BAND = {3: 10., 5: 7., 8: 10., 11: 10.}
COARSE_MICRO_BATCH = 5
COARSE_CHECKPOINT_SEGMENTS = 32
DEFAULT_DEPTH_TAPER = dict(inversion.DEFAULT_DEPTH_TAPER)
MIN_HALF_CYCLE_FRACTION = .80
MAX_BOTTOM500_INCREASE_M_S = 10.
SLOWNESS_SIGMA_M = 150.
RMS_TOLERANCE = .05
SINKHORN_TOLERANCE = 1.e-5


class GateFailed(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise GateFailed(message)


def velocity_at(path):
    """从已发布模型归档读取 [z,x] 速度（m/s）。"""
    with np.load(path) as archive:
        return archive["vp" if "vp" in archive and "start" not in archive else "start"]


def rmse(summary, section, region):
    return summary[section][region]["rmse_m_s"]


def resolve_pilot_dirs(pilot):
    """兼容原始预演目录与深度衰减复核目录，返回 (base_pilot, eval_pilot, revised_recipe)。"""
    recipe_path = pilot / "recipe.json"
    if recipe_path.is_file():
        meta = read_json(recipe_path)
        if "pilot" in meta:
            return Path(meta["pilot"]).resolve(), pilot, meta
    return pilot, pilot, None


def resolve_throughput(throughput_path, micro_batch, checkpoint_segments):
    """优先从已通过的测速 summary.json 读取共同微批与分段，否则使用显式/默认 5/32。"""
    if throughput_path is None:
        require(micro_batch >= 1 and checkpoint_segments >= 1, "25 m 微批与检查点分段必须为正")
        return int(micro_batch), int(checkpoint_segments), None
    summary = read_json(throughput_path)
    selected = summary.get("selected_common")
    require(summary.get("both_arms_numerically_passed") and selected is not None,
            f"测速汇总未双臂数值通过：{throughput_path}")
    return int(selected["micro_batch"]), int(selected["checkpoint_segments"]), str(throughput_path)


def pilot_decision(pilot, baseline, *, base_pilot=None, targets_by_band=None):
    """用预演轨迹、原始细网格真值及相同留出炮初模基线决定是否进入全炮。"""
    resolved_base, eval_pilot, revised_meta = resolve_pilot_dirs(pilot)
    if base_pilot is not None:
        resolved_base = Path(base_pilot).resolve()
    targets = dict(TARGET_RMS_BY_BAND)
    if revised_meta is not None and "targets_m_s" in revised_meta:
        targets.update({int(k): float(v) for k, v in revised_meta["targets_m_s"].items()})
    if targets_by_band is not None:
        targets.update({int(k): float(v) for k, v in targets_by_band.items()})

    data = resolved_base / "observations"
    digest = sha256(data / "manifest.json")
    if revised_meta is not None:
        require(revised_meta["data_manifest_sha256"] == digest, "深度衰减复核与观测归档指纹不符")
    else:
        comparison = read_json(eval_pilot / "comparison/comparison.json")
        require(comparison["data_manifest_sha256"] == digest, "预演汇总与归档指纹不符")
    bench = read_json(resolved_base / "benchmark/benchmark.json")
    require(bench["passed"] and bench["pml_cells"] == 64 and bench["shots"] == 85, "双卡 85 炮测速未通过")

    with np.load(data / "fine.npz") as grid:
        truth, start, x, z = (grid[key] for key in ("vp", "start", "x", "z"))
    fine_dx = float(x[1] - x[0])
    baseline_model = inversion.model_metrics(start, truth, z, fine_dx, slowness_sigma_m=SLOWNESS_SIGMA_M)

    failures, tracks, transfers, models, tests_by_arm, deep_increases = [], {}, {}, {}, {}, {}
    first_steps = {str(band): {} for band in (3, 5)}
    for arm in ARMS:
        handoff_dir = eval_pilot / "handoff" / arm
        handoff = read_json(handoff_dir / "handoff.json")
        transfers[arm] = handoff
        if handoff["data_manifest_sha256"] != digest or handoff["arm"] != arm:
            failures.append(f"{arm} 臂交接与归档不匹配")
        with np.load(handoff_dir / "holdout.npz") as archive:
            np.testing.assert_array_equal(archive["x"], x)
            np.testing.assert_array_equal(archive["z"], z)
            arm_model = inversion.model_metrics(archive["vp"], truth, z, fine_dx, slowness_sigma_m=SLOWNESS_SIGMA_M)
        models[arm] = arm_model
        deep_increase = rmse(handoff, "model_error", "bottom500") - rmse(baseline, "model_error", "bottom500")
        deep_increases[arm] = deep_increase
        tests = dict(
            holdout_half_cycle=(handoff["pass_fraction"] >= MIN_HALF_CYCLE_FRACTION and
                                handoff["pass_fraction"] > baseline["pass_fraction"]),
            waveform_rms=handoff["pressure_relative_rms"] < baseline["pressure_relative_rms"],
            slowness_rmse=(arm_model["low_wavenumber_slowness_rmse_us_m"] <
                           baseline_model["low_wavenumber_slowness_rmse_us_m"]),
            structure_rmse=arm_model["structure_rmse_m_s"] < baseline_model["structure_rmse_m_s"],
            bottom500_guard=deep_increase <= MAX_BOTTOM500_INCREASE_M_S,
        )
        tests_by_arm[arm] = tests
        if not tests["holdout_half_cycle"]:
            failures.append(f"{arm} 臂 8 Hz 留出炮半周期达标率 {handoff['pass_fraction']:.4f} "
                            f"低于门槛 {MIN_HALF_CYCLE_FRACTION:.2f} 或未优于初模 {baseline['pass_fraction']:.4f}")
        if not tests["waveform_rms"]:
            failures.append(f"{arm} 臂波形相对 RMS {handoff['pressure_relative_rms']:.4f} 未优于初模 "
                            f"{baseline['pressure_relative_rms']:.4f}")
        if not tests["slowness_rmse"]:
            failures.append(f"{arm} 臂低波数慢度 RMSE {arm_model['low_wavenumber_slowness_rmse_us_m']:.2f} 未优于初模 "
                            f"{baseline_model['low_wavenumber_slowness_rmse_us_m']:.2f} μs/m")
        if not tests["structure_rmse"]:
            failures.append(f"{arm} 臂去均值结构 RMSE {arm_model['structure_rmse_m_s']:.2f} 未优于初模 "
                            f"{baseline_model['structure_rmse_m_s']:.2f} m/s")
        if not tests["bottom500_guard"]:
            failures.append(f"{arm} 臂底部 500 m RMSE 增幅 {deep_increase:+.2f} m/s 超过护栏 +{MAX_BOTTOM500_INCREASE_M_S:.1f} m/s")

        for band in (3, 5):
            history = read_json(eval_pilot / "coarse" / arm / f"band_{band}hz/history.json")
            losses = np.array([row["native_loss"] for row in history])
            residual = max(row["max_sinkhorn_residual_s2"] for row in history)
            first_rms = float(history[0]["update_rms_m_s"])
            first_steps[str(band)][arm] = first_rms
            if len(history) != 20 or not np.isfinite(losses).all():
                failures.append(f"{arm} 臂 {band} Hz 缺少 20 个有限迭代")
            if np.median(losses[-5:]) >= np.median(losses[:5]):
                failures.append(f"{arm} 臂 {band} Hz 末五轮的目标中位数未下降")
            if arm == "B" and not residual < SINKHORN_TOLERANCE:
                failures.append(f"B 臂 {band} Hz 最大 Sinkhorn 残差 {residual:.6g} s²")
            target = targets[band]
            if abs(first_rms / target - 1.) > RMS_TOLERANCE:
                failures.append(f"{arm} 臂 {band} Hz 首步更新 {first_rms:.3f} m/s 偏离目标 {target:.1f} m/s 超过 5%")
            tracked_error = np.array([np.mean([rmse(row, "model_error", region) for region in REGIONS[1:]])
                                      for row in history])
            physical_error_increased = bool(np.median(tracked_error[-5:]) > np.median(tracked_error[-10:-5]))
            late_loss_decreased = bool(np.median(losses[-5:]) < np.median(losses[-10:-5]))
            tracks[f"{arm}_{band}"] = dict(first_update_rms_m_s=first_rms,
                                           target_rms_m_s=target,
                                           first5_loss_median=float(np.median(losses[:5])),
                                           last5_loss_median=float(np.median(losses[-5:])),
                                           max_sinkhorn_residual_s2=residual,
                                           late_model_error_increased=physical_error_increased,
                                           late_loss_decreased=late_loss_decreased)
    first_step_summary = {}
    for band in (3, 5):
        vals = first_steps[str(band)]
        ratio = max(vals.values()) / min(vals.values())
        first_step_summary[str(band)] = dict(rms_m_s=vals, ratio=ratio, target_rms_m_s=targets[band])
        if ratio > 1. + RMS_TOLERANCE:
            failures.append(f"{band} Hz 双臂首步更新比值 {ratio:.4f} 超过 1.05")
    # 以已实测的 20 步为上界。末五步若目标继续降而区域误差升，两臂共同冻结到 15 步。
    budgets = {str(band): 15 if any(tracks[f"{arm}_{band}"]["late_model_error_increased"] and
                                   tracks[f"{arm}_{band}"]["late_loss_decreased"] for arm in ARMS) else 20
               for band in (3, 5)}
    limits = dict(min_half_cycle_fraction=MIN_HALF_CYCLE_FRACTION,
                  max_bottom500_increase_m_s=MAX_BOTTOM500_INCREASE_M_S,
                  slowness_sigma_m=SLOWNESS_SIGMA_M,
                  max_sinkhorn_residual_s2=SINKHORN_TOLERANCE,
                  first_step_rms_tolerance=RMS_TOLERANCE)
    return dict(passed=not failures, failures=failures, limits=limits, coarse_updates=budgets, tracks=tracks,
                actual_first_step=first_step_summary, baseline=baseline, baseline_model=baseline_model,
                transfers=transfers, models=models, bottom500_rmse_increase_m_s=deep_increases,
                tests=tests_by_arm, benchmark=bench, base_pilot=str(resolved_base), eval_pilot=str(eval_pilot),
                data_manifest_sha256=digest)


def adam_trials(model, initial, rate, velocity, *, grid, target_rms):
    """复用一次实测全炮梯度，从空 Adam 状态实测最多三种首步步长与物理 Vp RMS。"""
    trials = []
    physical_grad = model.vp.grad if grid else None
    for _ in range(3):
        model.load_state_dict(initial)
        model.forward()
        optimizer = torch.optim.Adam(model.parameters(), lr=rate)
        if grid:
            model.vp.grad = physical_grad
            optimizer.register_step_post_hook(model.after_update)
        optimizer.step()
        model.forward()
        rms = inversion.rms_fp64(model.get_model("vp") - velocity)
        require(np.isfinite(rms) and rms > 0., "首步速度更新非有限或为零")
        trials.append(dict(lr=rate, update_rms_m_s=rms))
        if abs(rms / target_rms - 1.) <= .02:
            break
        rate *= target_rms / rms
    best = min(trials, key=lambda row: abs(row["update_rms_m_s"] - target_rms))
    return best, trials


def measure_pair(plan, manifest, rank, world, device):
    """按实际频档起点使用全部 78 炮标定学习率，细网格另实测单位 TV 梯度。"""
    data = Path(plan["data"])
    band = plan["band"]
    grid = band >= 8
    target_rms = float(plan.get("target_rms_m_s", TARGET_RMS_BY_BAND[band]))
    train = np.asarray(manifest["train_shot_indices"])
    local = train[inversion.coarse.shot_shard(len(train), rank, world)]
    case = inversion.load_band(data, manifest, band, local)
    measurements, diagnostics, tv_ratios = {}, {}, {}
    for arm in ARMS:
        velocity = velocity_at(Path(plan["start"][arm]))
        spec = dict(plan["spec"][arm])
        if grid:
            spec["tv_coefficient"] = 0.
        kind = "l2" if grid else inversion.ARMS[arm]
        fwi, optimizer, scheduler = inversion.make_fwi(case, band, kind, velocity, spec, world, device)
        captured = {}
        if grid:
            processor_forward = fwi.gradient_processor.forward

            def capture(nx, nz, vmax, grad, forw=None):
                # 此接口接收已按炮全局求和的物理 Vp 梯度与照明。
                captured.update(grad=grad.copy(), illumination=forw.copy())
                return processor_forward(nx, nz, vmax, grad, forw)

            fwi.gradient_processor.forward = capture
        initial = deepcopy(fwi.model.state_dict())
        _, loss, residual = inversion.update(fwi, spec, 0, device)
        diagnostics[arm] = dict(native_loss=loss, max_sinkhorn_residual_s2=residual)
        if kind == "ws_duot":
            require(residual < SINKHORN_TOLERANCE, f"{band} Hz 全 78 炮首步 Sinkhorn 残差 {residual:.6g} s²")
        if grid:
            _, unit_tv = inversion.fine.tv_gradient(velocity, case["config"], 1.)
            raw = captured["grad"]
            unit_ratio = inversion.fine.ratios(raw, unit_tv, dict(x_m=case["x"], z_m=case["z"]))["deep"]
            require(np.isfinite(unit_ratio) and unit_ratio > 0. and np.linalg.norm(raw) > 0.,
                    f"{arm} 臂真实数据或单位 TV 深部梯度无法标定")
            tv_ratios[arm] = unit_ratio
            measurements[arm] = (velocity, raw, unit_tv, captured["illumination"], processor_forward)
        else:
            best, trials = adam_trials(fwi.model, initial, spec["lr"], velocity, grid=False, target_rms=target_rms)
            diagnostics[arm].update(selected=best, trials=trials)
        del fwi, optimizer, scheduler, initial
        gc.collect()
        torch.cuda.empty_cache()
    coefficient = None
    if grid:
        # 沿用既有深区 TV/数据 RMS 标定比例和上限，两个正式组共用 TV 系数。
        target_tv_ratio, cap = .0125, 1.5
        coefficient = min(cap, target_tv_ratio / max(tv_ratios.values()))
        for arm, (velocity, raw, unit_tv, illumination, processor) in measurements.items():
            cfg = case["config"]
            model = inversion.fine.ScaledGrid(velocity, case["rho"], cfg, inversion.fine.depth_scale(cfg), device)
            total = raw + (coefficient * unit_tv).astype(np.float32)
            processed = processor(cfg["nx"], cfg["nz"], float(velocity.max()), total, illumination)
            model.u.grad = model.scale * torch.as_tensor(processed, dtype=model.u.dtype, device=device)
            # ScaledGrid步后投影钩子需要物理梯度，用于继承原有投影及诊断语义。
            model.vp.grad = torch.as_tensor(processed, dtype=model.u.dtype, device=device)
            best, trials = adam_trials(model, deepcopy(model.state_dict()), plan["spec"][arm]["lr"],
                                       velocity, grid=True, target_rms=target_rms)
            diagnostics[arm].update(selected=best, trials=trials, raw_tv_to_data_rms_deep=coefficient * tv_ratios[arm])
    rms = [diagnostics[arm]["selected"]["update_rms_m_s"] for arm in ARMS]
    ratio = max(rms) / min(rms)
    passed = all(abs(value / target_rms - 1.) <= RMS_TOLERANCE for value in rms)
    passed &= ratio <= 1. + RMS_TOLERANCE
    if rank == 0:
        save_json(Path(plan["result"]), dict(band=band, shots=int(len(train)), passed=passed, arms=diagnostics,
                  first_step_ratio_A_over_B=rms[0] / rms[1], first_step_ratio_max_over_min=ratio,
                  tv_coefficient=coefficient, target_rms_m_s=target_rms,
                  start_sha256={arm: sha256(Path(plan["start"][arm])) for arm in ARMS},
                  data_manifest_sha256=sha256(data / "manifest.json")))
    inversion.coarse.dist_barrier()


def worker(plan_path):
    """执行一次冻结的单频档标定、反演或七炮评价。"""
    plan = read_json(plan_path)
    root = Path(plan["data"])
    manifest = read_json(root / "manifest.json")
    require(sha256(root / "manifest.json") == plan["data_manifest_sha256"], "观测归档指纹变化")
    torch.set_num_threads(2)
    rank, world, device = inversion.coarse.init_distributed("cuda:0")
    try:
        if plan["action"] == "measure":
            measure_pair(plan, manifest, rank, world, device)
        elif plan["action"] == "train":
            arm, band = plan["arm"], plan["band"]
            start = Path(plan["start"])
            require(sha256(start) == plan["start_sha256"], "正式频档起始模型与标定不一致")
            kind = inversion.ARMS[arm] if band <= 5 else "l2"
            inversion.run_band(root, manifest, band, kind, velocity_at(start),
                               np.asarray(manifest["train_shot_indices"]), plan["spec"],
                               Path(plan["output"]), rank, world, device)
        else:
            case = inversion.load_band(root, manifest, plan["band"], np.asarray(HOLDOUT))
            output = Path(plan["output"])
            output.mkdir(parents=True, exist_ok=True)
            inversion.evaluate_holdout(case, velocity_at(Path(plan["start"])), output, device)
    finally:
        inversion.coarse.cleanup_distributed()


def publish(out, state, stage, **extra):
    """原子写状态，供半小时监督和独立查询。"""
    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    row = dict(time=now, pid=os.getpid(), host=os.uname().nodename, state=state, stage=stage, **extra)
    save_json(out / "run_status.json", row)
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def latest_updates(root):
    """汇总当前已有频档步数、最新目标和耗时。"""
    result = {}
    for path in sorted(root.glob("*/[AB]/band_*hz/history.json")):
        last = read_json(path)[-1]
        result[str(path.parent.relative_to(root))] = {key: last[key] for key in
                                                     ("update", "native_loss", "wall_s", "max_sinkhorn_residual_s2")}
    return result


def run_child(out, stage, argv, gpu):
    """单/双卡独立子进程。候卡和运行状态按 30 分钟记录，退出后立即交接。"""
    while True:
        raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                       "--format=csv,noheader,nounits"], text=True)
        busy = [line for line in raw.splitlines() if line.split(",", 1)[0].strip() in gpu]
        if not busy:
            break
        publish(out, "waiting_for_gpu", stage, busy=busy)
        time.sleep(INTERVAL_S)
    env = dict(os.environ, PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES=",".join(gpu),
               NCCL_P2P_DISABLE="1", NCCL_IB_DISABLE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    log = out / f"{stage}.log"
    with log.open("xb") as stream:
        child = subprocess.Popen(argv, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT)
        while True:
            publish(out, "running", stage, child_pid=child.pid, gpu=gpu, log=str(log),
                    progress=latest_updates(out))
            try:
                result = child.wait(timeout=INTERVAL_S)
                if result:
                    raise RuntimeError(f"{stage} 子进程退出码 {result}，日志 {log}")
                return
            except subprocess.TimeoutExpired:
                continue


def run_plan(out, stage, plan, gpu):
    """把一项数值操作的输入冻结至独立目录后执行。"""
    plan_path = out / f"{stage}.json"
    save_json(plan_path, plan)
    argv = [sys.executable, "-u"]
    if len(gpu) == 2:
        argv += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    argv += [str(Path(__file__).resolve()), "--worker", str(plan_path)]
    run_child(out, stage, argv, gpu)


def run_bands(out, data, digest, train, gpu, label, bands, starts, specs, *, target_rms_by_band=None):
    """每频档按真实起点标定双臂，并以同一轮数、炮集和衰减推进。"""
    targets = dict(TARGET_RMS_BY_BAND)
    if target_rms_by_band is not None:
        targets.update({int(k): float(v) for k, v in target_rms_by_band.items()})
    complete = dict(data_manifest_sha256=digest, shot_indices=train,
                    target_rms_by_band={str(b): targets[b] for b in bands}, stages={arm: {} for arm in ARMS})
    for band in bands:
        base = dict(data=str(data), data_manifest_sha256=digest, band=band)
        tag = f"{label}_{band}hz"
        measured = out / f"{tag}_first_step_result.json"
        arm_specs = {arm: specs[arm][str(band)] for arm in ARMS}
        run_plan(out, f"{tag}_first_step", dict(base, action="measure", start=starts, spec=arm_specs,
                                                 target_rms_m_s=targets[band], result=str(measured)), gpu)
        result = read_json(measured)
        require(result["passed"] and result["shots"] == 78,
                f"{label} {band} Hz 全炮首步 RMS 未对齐（目标 {targets[band]:.1f} m/s），详见 {measured}")
        for arm in ARMS:
            spec = dict(arm_specs[arm], lr=result["arms"][arm]["selected"]["lr"])
            if band >= 8:
                spec["tv_coefficient"] = result["tv_coefficient"]
            complete["stages"][arm][str(band)] = spec
        save_json(out / f"{label}_formal_recipe.json", complete)
        for arm in ARMS:
            band_out = out / label / arm / f"band_{band}hz"
            spec = complete["stages"][arm][str(band)]
            run_plan(out, f"{tag}_{arm}", dict(base, action="train", arm=arm, start=starts[arm], spec=spec,
                     start_sha256=result["start_sha256"][arm], output=str(band_out)), gpu)
            history = read_json(band_out / "history.json")
            require(len(history) == spec["updates"], f"{arm} 臂 {band} Hz 未完成冻结轮数")
            require(abs(history[0]["update_rms_m_s"] / result["arms"][arm]["selected"]["update_rms_m_s"] - 1.)
                    <= RMS_TOLERANCE, f"{arm} 臂正式 {band} Hz 首步与标定相差超过 5%")
            if label == "25m" and arm == "B":
                require(max(row["max_sinkhorn_residual_s2"] for row in history) < SINKHORN_TOLERANCE,
                        f"正式 B 臂 {band} Hz 有迭代的 Sinkhorn 残差超限")
            starts[arm] = str(band_out / "final.npz")
    return starts


def wait_for_pilot_completion(base_pilot, eval_pilot, revised_meta, out):
    """兼容等待旧接力预演或深度衰减复核完成。"""
    if revised_meta is not None:
        while True:
            status = read_json(eval_pilot / "run_status.json")
            if status["state"] in ("passed", "stopped_by_gate"):
                return
            require(status["state"] in ("starting", "running", "waiting_for_gpu"),
                    f"深度衰减复核以 {status['state']} 结束：{status.get('error', '')}")
            pid = status["pid"]
            require(Path(f"/proc/{pid}/cmdline").is_file(), "深度衰减复核未完成且后台进程已退出")
            publish(out, "waiting_for_pilot", status.get("stage", "starting"), pilot=str(eval_pilot),
                    progress=latest_updates(eval_pilot))
            time.sleep(INTERVAL_S)
    while True:
        status = read_json(base_pilot / "relay_status.json")
        if status["state"] == "completed":
            return
        require(status["state"] in ("starting", "running", "waiting_for_gpu"),
                f"预演以 {status['state']} 结束：{status.get('error', '')}")
        command = Path(f"/proc/{status['relay_pid']}/cmdline")
        require(command.exists() and str(base_pilot / "relay.py").encode() in command.read_bytes(),
                "预演未完成且原接力进程已退出")
        publish(out, "waiting_for_pilot", status.get("stage", "starting"), pilot=str(base_pilot),
                progress=latest_updates(base_pilot))
        time.sleep(INTERVAL_S)


def supervise(pilot, out, *, throughput=None, coarse_micro_batch=COARSE_MICRO_BATCH,
              coarse_checkpoint_segments=COARSE_CHECKPOINT_SEGMENTS, depth_taper=None,
              stop_after_handoff=False):
    """等待既有预演结束，监督全炮 25 m、交接验收、细网格标定和精修。"""
    out.mkdir(parents=True, exist_ok=False)
    base_pilot, eval_pilot, revised_meta = resolve_pilot_dirs(pilot)
    publish(out, "starting", "pilot", pilot=str(eval_pilot), base_pilot=str(base_pilot), check_interval_s=INTERVAL_S)
    try:
        gpu = [card[1] for card in read_json(base_pilot / "job.json")["gpu"]]
        require(len(gpu) == 2, "预演未记录两张已验证 A10")
        wait_for_pilot_completion(base_pilot, eval_pilot, revised_meta, out)

        mb, ckpt, throughput_src = resolve_throughput(throughput, coarse_micro_batch, coarse_checkpoint_segments)
        resolved_taper = inversion.validate_depth_taper(
            depth_taper if depth_taper is not None else
            (revised_meta["depth_taper"] if revised_meta is not None and "depth_taper" in revised_meta
             else DEFAULT_DEPTH_TAPER)
        )
        targets = dict(TARGET_RMS_BY_BAND)
        if revised_meta is not None and "targets_m_s" in revised_meta:
            targets.update({int(k): float(v) for k, v in revised_meta["targets_m_s"].items()})

        data = base_pilot / "observations"
        digest = sha256(data / "manifest.json")
        train = read_json(data / "manifest.json")["train_shot_indices"]
        require(train == np.setdiff1d(np.arange(85), HOLDOUT).tolist(), "正式训练集与冻结炮号不一致")
        save_json(out / "provenance.json", dict(pilot=str(eval_pilot), base_pilot=str(base_pilot),
                  throughput_summary=throughput_src, coarse_micro_batch=mb, coarse_checkpoint_segments=ckpt,
                  depth_taper=resolved_taper, target_rms_by_band={str(k): v for k, v in targets.items()},
                  stop_after_handoff=bool(stop_after_handoff), data_manifest_sha256=digest, gpu=gpu,
                  supervisor_sha256=sha256(Path(__file__)), code=inversion.code_identity()))
        base = dict(data=str(data), data_manifest_sha256=digest)
        baseline = out / "baseline_8hz"
        run_plan(out, "baseline_8hz", dict(base, action="holdout", band=8, start=str(data / "fine.npz"),
                                           output=str(baseline)), gpu[:1])
        baseline_summary = read_json(baseline / "holdout.json")
        decision = pilot_decision(eval_pilot, baseline_summary, base_pilot=base_pilot, targets_by_band=targets)
        save_json(out / "pilot_gate.json", decision)
        require(decision["passed"], "；".join(decision["failures"]))

        coarse_specs = deepcopy(read_json(base_pilot / "calibration/pilot_recipe.json")["stages"])
        for arm in ARMS:
            for band, updates in decision["coarse_updates"].items():
                coarse_specs[arm][band]["updates"] = updates
                coarse_specs[arm][band]["micro_batch"] = mb
                coarse_specs[arm][band]["checkpoint_segments"] = ckpt
                coarse_specs[arm][band]["depth_taper"] = resolved_taper
        run_bands(out, data, digest, train, gpu, "25m", (3, 5),
                  {arm: str(data / "coarse.npz") for arm in ARMS}, coarse_specs,
                  target_rms_by_band=targets)

        # 共用交接护栏：半周期达标率 >= 80% 且优于初模，底部 500 m 增幅 <= +10 m/s，波形/慢度/结构误差优于初模。
        gate_recipe = out / "gate_recipe.json"
        save_json(gate_recipe, dict(
            min_half_cycle_pass_fraction=max(MIN_HALF_CYCLE_FRACTION, baseline_summary["pass_fraction"]),
            max_bottom500_rmse_m_s=rmse(baseline_summary, "model_error", "bottom500") + MAX_BOTTOM500_INCREASE_M_S,
            max_pressure_relative_rms=baseline_summary["pressure_relative_rms"],
            max_structure_rmse_m_s=decision["baseline_model"]["structure_rmse_m_s"],
            max_low_wavenumber_slowness_rmse_us_m=decision["baseline_model"]["low_wavenumber_slowness_rmse_us_m"],
        ))
        starts, gates = {}, {}
        for arm in ARMS:
            transfer = out / "handoff" / arm
            run_child(out, f"handoff_{arm}", [sys.executable, "-u", inversion.__file__, "handoff", "--data", str(data),
                      "--out", str(transfer), "--arm", arm, "--input", str(out / "25m"), "--gate-recipe",
                      str(gate_recipe)], gpu[:1])
            gate = read_json(transfer / "handoff.json")
            model = transfer / "holdout.npz"
            require(gate["training_shot_indices"] == train and gate["data_manifest_sha256"] == digest and
                    sha256(model) == gate["handoff_sha256"], f"{arm} 臂全炮交接指纹不符")
            gates[arm], starts[arm] = gate, str(model)
        require(all(row["passed"] for row in gates.values()), "全 78 炮交接未达到冻结护栏，见 handoff/A 与 handoff/B")
        if stop_after_handoff:
            publish(out, "completed", "handoff", handoffs={arm: str(out / "handoff" / arm / "handoff.json") for arm in ARMS})
            return

        bench = decision["benchmark"]
        fine_spec = dict(lr=8., updates=20, micro_batch=bench["micro_batch"],
                         checkpoint_segments=bench["checkpoint_segments"], decay_every=50, decay=.75,
                         illumination_smoothing_m=1600.)
        final = run_bands(out, data, digest, train, gpu, "12p5m", (8, 11), starts,
                          {arm: {str(band): dict(fine_spec) for band in (8, 11)} for arm in ARMS},
                          target_rms_by_band=targets)
        scores = {}
        for arm in ARMS:
            target = out / "12p5m" / arm
            run_plan(out, f"final_holdout_{arm}", dict(base, action="holdout", band=11,
                     start=final[arm], output=str(target)), gpu[:1])
            scores[arm] = read_json(target / "holdout.json")
        save_json(out / "formal_comparison.json", dict(data_manifest_sha256=digest, handoffs=gates, final_holdout=scores,
                  pass_fraction_B_minus_A=scores["B"]["pass_fraction"] - scores["A"]["pass_fraction"],
                  rmse_B_minus_A_m_s={region: rmse(scores["B"], "model_error", region) -
                                      rmse(scores["A"], "model_error", region) for region in REGIONS}))
        publish(out, "completed", "formal_comparison", result=str(out / "formal_comparison.json"))
    except GateFailed as exc:
        status = read_json(out / "run_status.json")
        publish(out, "stopped_by_gate", status["stage"], reason=str(exc))
    except Exception as exc:
        status = read_json(out / "run_status.json")
        publish(out, "failed", status["stage"], reason=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, help="原预演目录或深度衰减复核目录")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--throughput", type=Path, help="25 m 测速 summary.json（可选，自动读取通过的微批/分段）")
    parser.add_argument("--coarse-micro-batch", type=int, default=COARSE_MICRO_BATCH)
    parser.add_argument("--coarse-checkpoint-segments", type=int, default=COARSE_CHECKPOINT_SEGMENTS)
    parser.add_argument("--depth-taper-start", type=float, default=None)
    parser.add_argument("--depth-taper-end", type=float, default=None)
    parser.add_argument("--depth-taper-min", type=float, default=None)
    parser.add_argument("--stop-after-handoff", action="store_true", help="完成 78 炮 25 m 与 8 Hz 交接验收后停止")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.pilot and args.out:
        taper_flags = (args.depth_taper_start, args.depth_taper_end, args.depth_taper_min)
        if any(v is not None for v in taper_flags) and not all(v is not None for v in taper_flags):
            parser.error("--depth-taper-start/end/min 需同时给出或同时省略")
        depth_taper = (dict(start_m=args.depth_taper_start, end_m=args.depth_taper_end,
                            minimum_multiplier=args.depth_taper_min)
                       if all(v is not None for v in taper_flags) else None)
        supervise(args.pilot.resolve(), args.out.resolve(),
                  throughput=None if args.throughput is None else args.throughput.resolve(),
                  coarse_micro_batch=args.coarse_micro_batch,
                  coarse_checkpoint_segments=args.coarse_checkpoint_segments,
                  depth_taper=depth_taper,
                  stop_after_handoff=args.stop_after_handoff)
    else:
        parser.error("需给出 --pilot 和 --out")


if __name__ == "__main__":
    main()
