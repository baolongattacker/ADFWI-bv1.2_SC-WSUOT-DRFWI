"""独立运行 221×601 闭环 1，所有新结果写入指定的新目录。"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from p0_common import (DATA, REPAIR, ROOT, device_name, load_training, original, p, read_json,
                       region_masks, repair, repair_models, sha256, training)


ARCHIVE = DATA / "overnight-batch-20261210-002212-GZcEks"
sys.path.append(str(ARCHIVE))

from inversion import check_model, grid_record, save_grid_results
from overnight_common import (GPUS, WindowLoss, checkpoint, load_checkpoint, objective,
                              pressure_scale, require_gradients, retest, training_state, velocity)
from run_cnn_stability_check import calibrate


TARGETS = {6: (6., 3., 1.5), 10: (4., 2., 1.)}
CHECKPOINTS = {"N3_A_fixed": 80, "N3_B": 80, "N3_C": 80,
               "early_40": 40, "early_60": 60, "early_80": 80}


class FirstStepRejected(RuntimeError):
    """所有预先定义的试步均未通过首步硬门控。"""


def first_gradient(prop, loss, observations, recipe):
    """对冻结的整批炮反传一次，返回 L2 标量和物理 Vp 梯度 [z,x]。"""
    ids = np.arange(len(observations))
    p.require(len(ids) == recipe["batch_size"], "首步须使用与历史对照相同的 25 炮整批")
    pred = prop.forward(shot_index=ids, checkpoint_segments=recipe["checkpoints"])["p"]
    physical_vp = prop.model.vp
    physical_vp.retain_grad()
    cost = loss.forward(pred, observations, ids)
    cost.backward()
    gradient = physical_vp.grad.detach()
    before = float(cost.detach())
    p.require(np.isfinite(before) and before > 0 and bool(torch.isfinite(gradient).all()),
              "首步 L2 目标或物理速度梯度异常")
    return before, gradient


def guarded_first_step(out, network, get_vp, get_loss, previous, mask, gradient, before, targets):
    """固定同一梯度，试探空 Adam；以沉积层实际 ΔVp RMS（m/s）和严格 L2 下降验收。"""
    weights = {key: value.detach().clone() for key, value in network.state_dict().items()}
    grad = gradient[mask].double()
    grad_norm = float(grad.norm())
    attempts = []
    accepted = False
    last_lr = None
    try:
        for target in targets:
            calibration = []
            if last_lr is not None:
                lr = .5 * last_lr
                optimizer, scheduler = training_state(network, lr, repair.EPS)
                optimizer.step()
                rms = float((get_vp() - previous)[mask].double().square().mean().sqrt())
                network.load_state_dict(weights)
                calibration.append(dict(lr=lr, rms_m_s=rms))
            if not calibration or abs(calibration[0]["rms_m_s"] / target - 1.) > .02:
                best, trials = calibrate(network, get_vp, previous, mask, target)
                calibration.extend(trials)
                lr = best["lr"]
            optimizer, scheduler = training_state(network, lr, repair.EPS)
            p.require(not optimizer.state and scheduler.last_epoch == 0, "新阶段 Adam 或 scheduler 状态非空")
            optimizer.step()
            current = get_vp()
            delta = (current - previous)[mask].double()
            delta_norm = float(delta.norm())
            rms = float(delta.square().mean().sqrt())
            dot = float(torch.dot(grad, delta))
            calibrated = np.isfinite(rms) and abs(rms / target - 1.) <= .05
            after = get_loss() if calibrated else None
            accepted = bool(calibrated and after < before)
            row = dict(target_rms_m_s=target, rms_m_s=rms, max_abs_delta_vp_m_s=float(delta.abs().max()),
                       g_dot_delta_vp=dot, cos_delta_vp_minus_grad=-dot / (grad_norm * delta_norm)
                       if grad_norm and delta_norm else None, physical_gradient_l2=grad_norm,
                       lr=lr, loss_before=before, loss_after=after, accepted=accepted, calibration=calibration)
            attempts.append(row)
            p.save_json(out / "first_step_gate.json", dict(passed=accepted, attempts=attempts))
            print({key: value for key, value in row.items() if key != "calibration"}, flush=True)
            if accepted:
                scheduler.step()
                return optimizer, scheduler, current, row
            last_lr = lr
            network.load_state_dict(weights)
    finally:
        if not accepted:
            network.load_state_dict(weights)
    raise FirstStepRejected(f"首步目标下降及 RMS ±5% 门控未通过: {out / 'first_step_gate.json'}")


def read_source(folder, expected_update, data):
    """核对检查点与终模，返回权重存档和 SI 单位物理 Vp [z,x]。"""
    saved = load_checkpoint(folder / "checkpoint.pt")
    offset = saved.get("recipe", {}).get("global_update_offset", 0)
    p.require(saved["update"] + offset == expected_update, f"检查点步号不符: {folder}")
    with np.load(folder / "final_model.npz") as arrays:
        vp = arrays["vp"]
        p.require(np.array_equal(arrays["rho"], data["rho"]), f"检查点密度不符: {folder}")
    if "vp" in saved:
        p.require(np.array_equal(saved["vp"].numpy(), vp), f"检查点与终模不符: {folder}")
    check_model(vp, data)
    return saved, vp


def train(out, lane, source, band, begin, ends, exit_mode, bundle, device):
    """只热启动 SmoothGrid 权重，在同一频段连续执行各停靠点间的 L2 更新。"""
    data = bundle["data"]
    x, z, _ = bundle["coords"]
    sediment = region_masks(x, z)["sediment"]
    mask = torch.as_tensor(sediment, device=device)
    start = torch.as_tensor(data["start"], device=device)
    saved, expected = read_source(source, begin, data)
    if band == 6:
        archived, _ = repair_models(data)
        p.require(np.array_equal(expected, archived["ws_duot"]), "WS@20 与冻结参考不一致")
    else:
        p.require(saved["recipe"]["input_fingerprints"]["training_mask.npz"]
                  == bundle["fingerprints"]["training_mask.npz"], "切频训练掩码不同")
    network = repair.make_network("smooth_grid", device)
    network.load_state_dict(saved["network"])
    previous = velocity(network, start)
    prop, _ = p.operator(bundle["case"], data["start"], bundle["pulse"], training.PML_CELLS, device, network=network)
    with torch.no_grad():
        prop.model.forward()
    continuity = max(float(np.max(np.abs(previous.cpu().numpy() - expected))),
                     float(np.max(np.abs(prop.model.get_model("vp") - expected))))
    p.save_json(out / "continuity.json", dict(max_abs_m_s=continuity, passed=continuity == 0.))
    p.require(continuity == 0., f"频段 {band} 初始 Vp 连续性失败: {continuity} m/s")
    scale = pressure_scale(bundle) ** -2
    recipe = dict(arm="l2", band_hz=band, l2_scale=scale, grid_sigma_cells=repair.SIGMA,
                  center_sediment=True, batch_size=25, checkpoints=p.CHECKPOINTS,
                  pml_cells=training.PML_CELLS, adam_eps=repair.EPS, seed=p.SEED,
                  torch=str(torch.__version__), gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                  training_shots=bundle["ids"].tolist(), holdout_shots=list(p.HOLDOUT),
                  input_fingerprints=bundle["fingerprints"], global_update_offset=begin,
                  source_checkpoint=str(source / "checkpoint.pt"),
                  source_checkpoint_sha256=sha256(source / "checkpoint.pt"),
                  optimizer_reset=True, first_step_rms_targets_m_s=TARGETS[band],
                  first_step_rms_relative_tolerance=.05, relay_mode=exit_mode)
    if band == 10:
        c = read_json(ARCHIVE / "N3_C/recipe.json")
        keys = ("arm", "band_hz", "l2_scale", "grid_sigma_cells", "center_sediment", "batch_size",
                "checkpoints", "pml_cells", "adam_eps", "input_fingerprints", "training_shots", "torch", "seed")
        p.require(all(recipe[key] == c[key] for key in keys), "10 Hz 共享配方偏离冻结 N3_C")
    p.save_json(out / "recipe.json", recipe)
    loss = WindowLoss("l2", band, bundle["taper"], bundle["mask"], device, scale)
    observations = torch.as_tensor(bundle["obs"], device=device)

    def cost(backward=False):
        return objective(prop, loss, observations, recipe["batch_size"], recipe["checkpoints"], backward)

    history, snapshots = [], []
    for step in range(begin + 1, ends[-1] + 1):
        p.status(lane, f"training_{band}hz", completed_updates=step - 1, target_updates=ends[-1])
        tick = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        if step == begin + 1:
            before, gradient = first_gradient(prop, loss, observations, recipe)
            require_gradients(network)
            optimizer, scheduler, current, first = guarded_first_step(
                out, network, lambda: velocity(network, start), cost, previous, mask, gradient, before, TARGETS[band])
            recipe["lr"] = first["lr"]
            p.save_json(out / "recipe.json", recipe)
        else:
            optimizer.zero_grad(set_to_none=True)
            before = cost(True)
            require_gradients(network)
            optimizer.step()
            scheduler.step()
            current = velocity(network, start)
        vp = current.cpu().numpy()
        check_model(vp, data)
        p.require(np.array_equal(prop.model.get_model("rho"), data["rho"]), "固定密度发生变化")
        row = grid_record(step, before, previous.cpu().numpy(), vp, bundle, sediment, tick)
        if step == begin + 1:
            row["objective_after_update"] = first["loss_after"]
        history.append(row)
        snapshots.append(vp)
        p.save_json(out / "history.json", history)
        checkpoint(out, network, optimizer, scheduler, vp, step - begin, recipe)
        previous = current
        if step in ends:
            label = f"early_{step}" if lane.name == "early" else "N3_A_fixed"
            stop = lane.parent / label
            stop.mkdir()
            checkpoint(stop, network, optimizer, scheduler, vp, step - begin, dict(recipe, global_update=step))
            p.save_npz(stop / "final_model.npz", vp=vp, rho=data["rho"], delta_vp=vp - data["start"])
            yield label, vp
            torch.cuda.empty_cache()
    terminal = cost()
    p.save_json(out / "terminal_objective.json", dict(objective=terminal, relative_to_start=terminal / history[0]["objective_before_update"]))
    save_grid_results(out, history, snapshots, data["start"], expected)


def evaluate(root, lane, label, vp, bundle10, device, bundle6=None):
    """统一复测 10 Hz 五炮、冻结训练事件及模型误差，早切换节点额外复测 6 Hz 五炮。"""
    out = root / label
    out.mkdir(exist_ok=True)
    p.status(lane, "evaluation", model=label, completed_updates=CHECKPOINTS[label])
    data = bundle10["data"]
    x, z, _ = bundle10["coords"]
    sediment = region_masks(x, z)["sediment"]
    retest(out, vp, device, label)
    readiness = read_json(out / "retest_10hz.json")
    far = readiness["events"]["first_far"]
    report = dict(model=label, global_update=CHECKPOINTS[label], first_far_10hz=far,
                  far_gate_10_percent=far["failure_rate"] <= .10,
                  original_readiness_gates=readiness["gates"],
                  regions=training.update_regions(vp, data["start"], data["truth"], x, z, sediment),
                  sediment_vp_truth_pearson=float(np.corrcoef(vp[sediment], data["truth"][sediment])[0, 1]),
                  centered_update=repair.structure(vp, data["start"], data["truth"]),
                  lag_sign="synthetic_minus_reference; negative=early; positive=late",
                  signed_failed_first_arrivals=readiness["signed_failed_first_arrivals"])
    for band, bundle in [(10, bundle10), (6, bundle6)]:
        if bundle is None:
            continue
        holdout = out / f"holdout_{band}hz"
        holdout.mkdir()
        original.evaluate_holdout(holdout, bundle["holdout"], data, vp, bundle["pulse"], bundle["coords"][2], device)
        metrics = read_json(holdout / "holdout_metrics.json")
        report[f"holdout_{band}hz"] = {key: metrics[key] for key in ("shot_ids", "active_traces", "pressure_relative_l2")}
    p.save_json(out / "evaluation.json", report)
    return report


def worker(root, name):
    """每组单独占用一张 A10，独立记录失败和已完成的复测。"""
    lane = root / name
    device = device_name()
    p.status(lane, "inputs")
    bundle10 = load_training(10)
    if name == "early":
        bundle6 = load_training(6)
        stage6 = lane / "6hz"
        stage6.mkdir()
        source = REPAIR / "smooth_grid_ws_duot"
        for label, vp in train(stage6, lane, source, 6, 20, (40, 60), None, bundle6, device):
            report = evaluate(root, lane, label, vp, bundle10, device, bundle6)
        rate = report["first_far_10hz"]["failure_rate"]
        # 复用夜间接力的原阈值，超过 10% 仅在原 16% 上限内进行诊断接力。
        mode = "FULL_RELAY" if rate <= .10 else "DIAGNOSTIC_RELAY" if rate <= .16 else "STOPPED_BY_GATE"
        p.save_json(lane / "cutover.json", dict(mode=mode, full_gate=.10, diagnostic_ceiling=.16,
                                               first_far_10hz=report["first_far_10hz"]))
        if mode == "STOPPED_BY_GATE":
            p.status(lane, "cutover_10hz", "stopped_by_gate", completed_updates=60, first_far_10hz=report["first_far_10hz"])
            return
        stage10 = lane / "10hz"
        stage10.mkdir()
        for label, vp in train(stage10, lane, root / "early_60", 10, 60, (80,), mode, bundle10, device):
            evaluate(root, lane, label, vp, bundle10, device, bundle6)
    else:
        stage10 = lane / "10hz"
        stage10.mkdir()
        source = ARCHIVE / "N2_l2"
        n2 = read_json(source / "retest_10hz.json")
        p.require(n2["input_fingerprints"] == bundle10["fingerprints"]
                  and n2["events"]["first_far"]["total"] == 845
                  and n2["events"]["first_far"]["failure_rate"] <= .10, "冻结 N2 L2 切频门槛不通过")
        rejection = None
        try:
            for label, vp in train(stage10, lane, source, 10, 60, (80,), "FULL_RELAY", bundle10, device):
                evaluate(root, lane, label, vp, bundle10, device)
        except FirstStepRejected as error:
            rejection = error
            print(str(error), flush=True)
        # 历史 B/C 即使 A 的首步被硬门控拒绝，也要统一补测。
        for label in ("N3_B", "N3_C"):
            source = ARCHIVE / label
            saved, vp = read_source(source, 20, bundle10["data"])
            p.require(saved["recipe"]["input_fingerprints"] == bundle10["fingerprints"]
                      and read_json(source / "run_status.json")["state"] == "completed", f"{label} 存档未通过核对")
            evaluate(root, lane, label, vp, bundle10, device)
            p.save_json(root / label / "source.json", dict(model=str(source / "final_model.npz"),
                                                          sha256=sha256(source / "final_model.npz")))
        if rejection is not None:
            raise rejection
    p.status(lane, "done", "completed", completed_updates=80)


def supervise(out):
    """启动两个独立 GPU 子进程，收集退出状态与统一评价表。"""
    p.require(out.is_dir() and {item.name for item in out.iterdir()} <= {"supervisor.log", ".mpl"},
              "须用全新的结果目录")
    active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                                     text=True).splitlines()
    p.require(not set(GPUS).intersection(line.strip() for line in active), "指定 A10 已有计算进程")
    sources = (Path(__file__).resolve(), ARCHIVE / "inversion.py", ARCHIVE / "overnight_common.py",
               Path(__file__).with_name("diagnose_10hz_relay_readiness.py"),
               ROOT / "ADFWI/fwi/misfit/ws_duot.py")
    p.save_json(out / "provenance.json", dict(git_head=subprocess.check_output(["git", "rev-parse", "HEAD"],
                cwd=ROOT, text=True).strip(), code_sha256={str(path): sha256(path) for path in sources},
                python=sys.executable, torch=str(torch.__version__), seed=p.SEED, gpu_uuids=GPUS,
                first_step_rms_targets_m_s=TARGETS))
    children = {}
    for name, gpu in zip(("baseline", "early"), GPUS):
        lane = out / name
        lane.mkdir()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1",
                   MPLCONFIGDIR=str(lane / ".mpl"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TZ="Asia/Shanghai")
        command = [sys.executable, "-u", str(sources[0]), "--out", str(out), "--lane", name]
        with (lane / "run.log").open("x", encoding="utf-8") as log:
            children[name] = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                              stdout=log, stderr=subprocess.STDOUT)
    p.status(out, "workers_started", workers={name: dict(pid=proc.pid, gpu_uuid=gpu)
                                              for (name, proc), gpu in zip(children.items(), GPUS)})
    exits = {name: child.wait() for name, child in children.items()}
    statuses = {name: read_json(out / name / "run_status.json") if (out / name / "run_status.json").is_file()
                else dict(state="failed_before_status") for name in children}
    reports = {}
    for label in CHECKPOINTS:
        report = out / label / "evaluation.json"
        if report.is_file():
            reports[label] = read_json(report)
    p.save_json(out / "comparison.json", dict(workers=statuses, exit_codes=exits, evaluations=reports,
                                               missing_evaluations=sorted(set(CHECKPOINTS) - reports.keys())))
    state = "completed" if len(reports) == len(CHECKPOINTS) and not any(exits.values()) else "incomplete"
    p.status(out, "done", state, exit_codes=exits, workers=statuses)
    return int(state != "completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lane", choices=("baseline", "early"))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.lane is None:
        return supervise(out)
    lane = out / args.lane
    try:
        worker(out, args.lane)
    except FirstStepRejected as error:
        p.status(lane, "first_step_gate", "stopped_by_gate", error=str(error))
        return 2
    except Exception as error:
        p.status(lane, "exception", "failed", error=f"{type(error).__name__}: {error}")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
