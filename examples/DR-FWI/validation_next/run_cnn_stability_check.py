"""6 Hz CNN 物理更新验收，接受第 5 步后从完整状态续至第 10 步。"""

import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from p0_common import device_name, load_training, p, read_json, region_masks, repair, training
from step_guard import PhysicalStepGuard, StepRejected


BAND = 6
INIT_STEP_RMS = 5.
LOSS_LIMIT = 1.25


def gradient_norms(network, before):
    """逐层报告参数梯度和真实参数更新的 L2 范数。"""
    return {name: dict(gradient_l2=float(param.grad.detach().double().norm()),
                       update_l2=float((param.detach() - before[name]).double().norm()))
            for name, param in network.named_parameters()}


@torch.no_grad()
def calibrate(network, velocity, initial, sediment, target):
    """同一首轮梯度试探空 Adam，按实际沉积层速度增量 RMS（m/s）定 LR。"""
    weights = deepcopy(network.state_dict())
    trials = []
    lr, lower, upper = .001, None, None
    for _ in range(14):
        try:
            torch.optim.Adam(network.parameters(), lr=lr, eps=repair.EPS).step()
            change = (velocity() - initial)[sediment].double()
            rms = float(change.square().mean().sqrt())
        finally:
            network.load_state_dict(weights)
        p.require(np.isfinite(rms), "首步试探速度增量非有限")
        trials.append(dict(lr=lr, rms_m_s=rms))
        if abs(rms / target - 1.) <= .02:
            break
        if rms < target:
            lower = lr
        else:
            upper = lr
        if lower is not None and upper is not None:
            lr = float(np.sqrt(lower * upper))
        else:
            lr *= float(np.clip(target / max(rms, 1.e-12), .2, 30.))
    return min(trials, key=lambda row: abs(row["rms_m_s"] - target)), trials


def save_checkpoint(path, network, optimizer, scheduler, history, models, recipe):
    """完整保存每个接受步；历史和模型随优化器原子发布。"""
    temporary = path.with_suffix(".pt.tmp")
    torch.save(dict(update=len(history), network=network.state_dict(), adam=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), history=history, models=models, recipe=recipe), temporary)
    temporary.replace(path)


def write_diagnostics(out, history):
    destination = out / "cnn_step_diagnostics.jsonl"
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in history:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(destination)


def summarize(history, models, initial, sediment, final_objective, recipe):
    """物理步长单位 m/s；净变化和累计步幅分别衡量进展及反复振荡。"""
    objective0 = history[0]["objective_before_update"]
    ratios = [row["objective_before_update"] / objective0 for row in history]
    ratios.append(final_objective / objective0)
    steps = [row["rms_m_s"] for row in history]
    net = p.rms_fp64((models[-1].numpy() - initial)[sediment])
    median = float(np.median(steps[1:]))
    active = median >= .1 * recipe["init_step_rms"] and net >= recipe["init_step_rms"]
    return dict(updates=len(history), finite_and_objective_passed=max(ratios) < LOSS_LIMIT,
                activity_qualified=bool(active), maximum_objective_ratio=max(ratios),
                final_objective_ratio=ratios[-1], objective_by_model=ratios,
                minimum_step_2_to_end_rms_m_s=min(steps[1:]), median_step_2_to_end_rms_m_s=median,
                maximum_step_rms_m_s=max(steps), maximum_clip_ratio=max(row["clip_ratio"] for row in history),
                lr_halvings=sum(row["retry"] for row in history),
                first_accepted_lr=history[0]["lr"][0], last_accepted_lr=history[-1]["lr"][0],
                net_vp_rms_m_s=net, cumulative_step_rms_m_s=sum(steps),
                final_regions=history[-1]["model_after_update"])


def run(args):
    out = args.out
    device = device_name()
    p.status(out, "inputs", arm=args.arm, requested_updates=args.n_epochs)
    bundle = load_training(BAND)
    data = bundle["data"]
    x, z, _ = bundle["coords"]
    region_np = region_masks(x, z)
    region_torch = {name: torch.as_tensor(mask, device=device) for name, mask in region_np.items()}
    sediment = region_torch["sediment"]
    start = torch.as_tensor(data["start"], device=device)
    mask, taper = bundle["mask"], bundle["taper"]
    reference_rms = p.rms_fp64(np.transpose(bundle["obs"] * taper, (0, 2, 1))[mask])
    p.require(reference_rms > 0. and np.isfinite(reference_rms), "参考压力 RMS 无效")
    scale = reference_rms ** -2 if args.arm == "l2" else 1.
    centered = repair.make_network("deep_cnn", device)
    network = centered if args.center_sediment else p.FreezeWater(centered.network, region_np["sediment"], device)
    prop, _ = p.operator(bundle["case"], data["start"], bundle["pulse"], training.PML_CELLS, device, network=network)
    loss = repair.ScaledLoss(args.arm, BAND, taper, mask, device, scale)
    observations = torch.as_tensor(bundle["obs"], device=device)
    indices = np.arange(len(bundle["ids"]))
    source_groups = [indices[begin:begin + args.batch_size] for begin in range(0, len(indices), args.batch_size)]
    guard = PhysicalStepGuard(sediment, region_torch, p.BOUNDS, max_rms=args.max_step_rms)
    recipe = dict(arm=args.arm, band_hz=BAND, training_shots=bundle["ids"].tolist(), pml=training.PML_CELLS,
                  seed=p.SEED, channels=list(repair.CHANNELS), init_step_rms=args.init_step_rms,
                  max_step_rms=args.max_step_rms, max_step_p99=guard.max_p99, max_clip_ratio=guard.max_clip,
                  backoff_factor=guard.backoff, max_retries=guard.max_retries,
                  center_sediment=args.center_sediment, loss_guard=args.loss_guard, batch_size=args.batch_size,
                  checkpoints=p.CHECKPOINTS, adam_eps=repair.EPS, l2_loss_scale=scale,
                  input_fingerprints=bundle["fingerprints"], gpu_uuid=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  torch=str(torch.__version__))

    @torch.no_grad()
    def velocity():
        # 先检查原始增量，避免 clip 将无穷值变成一个合法速度。
        raw = start + network()
        return torch.where(torch.isfinite(raw), raw.clamp(*p.BOUNDS), raw)

    def objective(backward):
        total = 0.
        loss.sinkhorn.clear()
        with torch.set_grad_enabled(backward):
            for shots in source_groups:
                segments = p.CHECKPOINTS if backward else 0
                pressure = prop.forward(shot_index=shots, checkpoint_segments=segments)["p"]
                cost = loss.forward(pressure, observations[shots], shots)
                if backward:
                    cost.backward()
                total += float(cost.detach())
        p.require(np.isfinite(total), "目标值非有限")
        return total

    checkpoint_path = out / "checkpoint.pt"
    history, models = [], []
    p.require(torch.equal(velocity(), start), "水层包装后的 CNN 初始速度不等于原配初模")
    if args.resume:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        p.require(saved["recipe"] == recipe and saved["update"] == 5
                  and len(saved["history"]) == len(saved["models"]) == 5,
                  "10 步验收须恢复同配方第 5 步检查点")
        p.require(read_json(out / "summary_05.json")["stage_passed"], "第 5 步验收未通过")
        history, models = saved["history"], saved["models"]
        network.load_state_dict(saved["network"])
        optimizer = torch.optim.Adam(network.parameters(), lr=1., eps=repair.EPS)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1.)
        optimizer.load_state_dict(saved["adam"])
        scheduler.load_state_dict(saved["scheduler"])
        previous = velocity()
        p.require(torch.equal(previous.cpu(), models[-1]) and scheduler.last_epoch == 5
                  and all(int(state["step"]) == 5 for state in optimizer.state.values())
                  and scheduler.get_last_lr() == [group["lr"] for group in optimizer.param_groups],
                  "CNN 接续的速度、Adam 或调度器计数不一致")
    else:
        previous = start
        p.save_json(out / "recipe.json", recipe)
        p.status(out, "calibrate_from_real_gradient", arm=args.arm, batch_size=args.batch_size)
        initial_objective = objective(backward=True)
        p.require(initial_objective > 0. and all(param.grad is not None and bool(torch.isfinite(param.grad).all())
                                                 for param in network.parameters()), "初始目标或参数梯度无效")
        best, trials = calibrate(network, velocity, start, sediment, args.init_step_rms)
        p.save_json(out / "calibration.json", dict(best=best, trials=trials))
        p.require(abs(best["rms_m_s"] / args.init_step_rms - 1.) <= .05, "首步 RMS 标定失败")
        optimizer = torch.optim.Adam(network.parameters(), lr=best["lr"], eps=repair.EPS)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1.)

    get_loss = (lambda: objective(backward=False)) if args.loss_guard else None
    for index in range(len(history), args.n_epochs):
        p.status(out, "training", arm=args.arm, completed_updates=index, requested_updates=args.n_epochs)
        tick = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        if index == 0:
            objective_before = initial_objective
        else:
            optimizer.zero_grad(set_to_none=True)
            objective_before = objective(backward=True)
            if objective_before >= LOSS_LIMIT * history[0]["objective_before_update"]:
                p.save_json(out / "failure.json", dict(update=index, objective=objective_before,
                                                       reason="objective_above_limit"))
                p.status(out, "training", "stopped_by_gate", arm=args.arm, completed_updates=index)
                return False
        solver = list(loss.sinkhorn)
        before = {name: param.detach().clone() for name, param in network.named_parameters()}
        try:
            current, attempts = guard.step(network, optimizer, scheduler, previous, velocity,
                                           evaluate=get_loss, current_loss=objective_before)
        except StepRejected as error:
            p.save_json(out / "failure.json", dict(update=index + 1, attempts=error.attempts))
            p.status(out, "step_guard", "stopped_by_gate", arm=args.arm, completed_updates=index)
            return False
        accepted = attempts[-1]
        if index == 0:
            p.require(abs(accepted["rms_m_s"] / args.init_step_rms - 1.) <= .05, "接受的首步未达到 RMS 标定值")
        vp = current.cpu().numpy()
        modules = gradient_norms(network, before)
        theta_norm = np.sqrt(sum(item["update_l2"] ** 2 for item in modules.values()))
        history.append(dict(update=index + 1, **accepted, rejected_attempts=attempts[:-1],
                            objective_before_update=objective_before, sinkhorn=solver, modules=modules,
                            vp_rms_per_parameter_l2=float(accepted["rms_m_s"] / theta_norm) if theta_norm else None,
                            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                            elapsed_s=time.monotonic() - tick,
                            model_after_update=training.update_regions(
                                vp, data["start"], data["truth"], x, z, region_np["sediment"])))
        models.append(current.detach().cpu())
        save_checkpoint(checkpoint_path, network, optimizer, scheduler, history, models, recipe)
        write_diagnostics(out, history)
        previous = current
    p.status(out, "terminal_objective", arm=args.arm, completed_updates=args.n_epochs)
    final_objective = objective(backward=False)
    summary = summarize(history, models, data["start"], region_np["sediment"], final_objective, recipe)
    summary["terminal_objective"] = final_objective
    summary["stage_passed"] = summary["finite_and_objective_passed"] and (args.n_epochs == 5 or summary["activity_qualified"])
    p.save_json(out / f"summary_{args.n_epochs:02}.json", summary)
    p.save_npz(out / "history.npz", update=np.arange(1, len(history) + 1), vp=torch.stack(models).numpy(),
               initial_vp=data["start"])
    p.status(out, "stability", "passed" if summary["stage_passed"] else "stopped_by_gate",
             arm=args.arm, completed_updates=args.n_epochs, activity_qualified=summary["activity_qualified"])
    return summary["stage_passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=training.ARMS, required=True)
    parser.add_argument("--n-epochs", type=int, choices=(5, 10), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-step-rms", type=float, default=INIT_STEP_RMS)
    parser.add_argument("--max-step-rms", type=float, default=15.)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--loss-guard", action="store_true")
    center = parser.add_mutually_exclusive_group()
    center.add_argument("--center-sediment", dest="center_sediment", action="store_true")
    center.add_argument("--no-center-sediment", dest="center_sediment", action="store_false")
    parser.set_defaults(center_sediment=False)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if (not args.out.is_dir() or args.resume != (args.n_epochs == 10)
            or (not args.resume and (args.out / "run_status.json").exists())
            or (args.resume and (args.out / "summary_10.json").exists())
            or not 0 < args.init_step_rms <= args.max_step_rms <= 20
            or not 1 <= args.batch_size <= 25):
        parser.error("须使用新结果目录执行 5 步，或从通过的第 5 步检查点续至 10 步")
    try:
        return 0 if run(args) else 2
    except Exception as error:
        p.status(args.out, "exception", "failed", arm=args.arm, error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
