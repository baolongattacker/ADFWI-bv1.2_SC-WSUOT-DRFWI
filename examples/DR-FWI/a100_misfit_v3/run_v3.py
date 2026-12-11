"""从 V2 Hybrid 第 120 步终模重新初始化 Adam，运行固定权重接力。"""

import argparse
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

import common as c

OBJECTIVES = ("j_ws", "j_l2", "loss")


def calibrate(vp, guard, bounds, gradient_rms):
    """在独立 [z,x] 参数及 Adam 上标定沉积层真实更新 RMS，单位 m/s。"""
    old_opt = c.v2_run.OPT
    epsilon = max(old_opt["adam_epsilon"], old_opt["adam_epsilon_rms_factor"] * gradient_rms)
    scratch = torch.nn.Parameter(vp.detach().clone())
    scratch.grad = vp.grad.detach().clone()
    trial_adam = torch.optim.Adam([scratch], lr=1.0, betas=tuple(c.OPT["adam_betas"]), eps=epsilon)
    rate = c.v2.calibrate_learning_rate(scratch, trial_adam, guard, bounds, c.OPT["start_rms_m_s"],
                                       old_opt["start_rms_tolerance_m_s"])
    if trial_adam.state or not torch.equal(scratch, vp) or not torch.equal(scratch.grad, vp.grad):
        raise RuntimeError("首步标定的独立参数或 Adam 未还原")
    return dict(lr_cal_m_s=rate, adam_epsilon=epsilon, gradient_rms=gradient_rms,
                eta_min_m_s=c.OPT["eta_min_fraction"] * rate,
                target_first_update_rms_m_s=c.OPT["start_rms_m_s"])


def guarded_update(guard, parameters, vp, adam, schedule, current, evaluate, bounds, *, first_step):
    """保存原模型对应损失，接受时仅采用对应试探的实际分项损失。"""
    previous = vp.detach().clone()
    trial_metrics = None

    def evaluate_trial():
        nonlocal trial_metrics
        trial_metrics = evaluate()
        return trial_metrics["loss"]

    retries = guard.max_retries
    try:
        # 沿用 V2 首步语义。标定更新若被拒绝，保留原模型及原学习率。
        if first_step:
            guard.max_retries = 0
        candidate, attempts = guard.step(parameters, adam, schedule, previous,
                                         lambda: c.v2.project_velocity(vp, bounds),
                                         evaluate=evaluate_trial, current_loss=current["loss"])
    except c.v2.StepRejected as error:
        if not torch.equal(vp, previous):
            raise RuntimeError("护栏拒绝后速度未正确回滚") from error
        return False, dict(current), vp.detach() - previous, error.attempts
    finally:
        guard.max_retries = retries
    if trial_metrics is None or attempts[-1]["objective_candidate"] != trial_metrics["loss"]:
        raise RuntimeError("接受的试探缺少匹配的分项损失")
    return True, trial_metrics, candidate - previous, attempts


def direction_diagnostics(raw_gradients, delta, sediment, deep):
    """原始物理梯度与真实更新在各掩码内的 FP64 内积及沉积层真值外的更新检查。"""
    if bool(torch.count_nonzero(delta[~sediment])):
        raise RuntimeError("水层发生非零更新")
    values = {}
    for region, mask in (("sediment", sediment), ("deep", deep)):
        dw, dl = [float(torch.dot(grad[mask].double(), delta[mask].double())) for grad in raw_gradients]
        values[region] = dict(D_W=dw, D_L=dl, D_total=dw + c.WEIGHT * dl)
    return values


def make_optimizer(parameters, calibration, steps):
    adam = torch.optim.Adam(parameters, lr=calibration["lr_cal_m_s"], betas=tuple(c.OPT["adam_betas"]),
                            eps=calibration["adam_epsilon"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        adam, T_max=steps, eta_min=calibration["eta_min_m_s"]
    )
    return adam, schedule


def restore_rng(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    torch.cuda.set_rng_state_all(states["cuda"])


def save_checkpoint(output, step, vp, adam, schedule, budget, settings, provenance, calibration, history, gradients):
    """原子写入所有接力状态及历史前缀，供从任意有效检查点分支续跑。"""
    directory = output / "checkpoints"
    directory.mkdir(exist_ok=True)
    path = directory / f"step_{step:04d}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(dict(step=step, vp=vp.detach().cpu(), optimizer_state=adam.state_dict(),
                    scheduler_state=schedule.state_dict(), lambda_l2=c.WEIGHT, cumulative_rms=budget,
                    rng_states=dict(python=random.getstate(), numpy=np.random.get_state(),
                                    torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()),
                    config=settings, provenance=provenance, calibration=calibration,
                    history=history, gradient_diagnostics=gradients), temporary)
    temporary.replace(path)


def holdout_misfit(op, data, obs, direct):
    indices = np.arange(data.ntrain, len(obs))
    scattered = c.v2.pressure(op, "V3 留出炮", indices) - direct[data.ntrain:]
    return c.v2.raw_relative_l2(scattered, obs[data.ntrain:])


def run(output, args, runtime):
    started = perf_counter()
    data = c.load_frozen()
    provenance = c.provenance(data, runtime)
    c.v2.save_json(output / "input_provenance.json", provenance)
    config = dict(steps=args.steps, diagnostics=args.diagnostic_interval, checkpoints=args.checkpoint_interval,
                  v3=c.CONFIG, v2_effective=c.v2.EFFECTIVE)
    resume = None
    if args.resume:
        # 自己生成的检查点含 NumPy/Python 随机数状态，需完整反序列化。
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (resume["config"] != config or resume["lambda_l2"] != c.WEIGHT
                or resume["provenance"]["sha256"] != provenance["sha256"]
                or resume["provenance"]["runtime"] != runtime
                or not 1 <= resume["step"] < args.steps
                or [row["step"] for row in resume["history"]] != list(range(resume["step"] + 1))
                or not resume["history"][-1]["accepted"]):
            raise ValueError("检查点与当前计划、冻结来源、设备或历史不一致")

    obs, direct, _ = c.load_pressure(data)
    device = c.v2.DEVICE
    obs, direct = (torch.as_tensor(field, device=device) for field in (obs, direct))
    sediment, deep = (torch.as_tensor(mask, device=device) for mask in c.masks(data))
    vp_true = torch.as_tensor(data.model["vp_true"], device=device)
    bounds = tuple(c.v2.CONFIG["model"]["inversion_clip_m_s"])
    velocity = resume["vp"].numpy() if resume else data.models[c.HYBRID]
    water = data.model["vp_init"][~sediment.cpu().numpy()]
    if (velocity.shape != data.models[c.HYBRID].shape or not np.isfinite(velocity).all()
            or not np.all((velocity >= bounds[0]) & (velocity <= bounds[1]))
            or not np.array_equal(velocity[~sediment.cpu().numpy()], water)):
        raise ValueError("接力起始模型的形状、速度界或冻结水层异常")
    op = c.make_operator(data, velocity, trainable=True)
    vp = op.model.vp
    water_tensor = torch.as_tensor(water, device=device)
    parameters = torch.nn.ParameterList([vp])
    kernels = c.v2_run.smoother(c.OPT["smoothing_sigma_zx_grid"])
    guard = c.make_guard(sediment, deep, bounds)
    ws = c.make_ws(data)
    history_path, gradients_path = output / "history.jsonl", output / "gradient_diagnostics.jsonl"
    torch.cuda.reset_peak_memory_stats()
    if resume:
        first, budget = resume["step"] + 1, resume["cumulative_rms"]
        history, gradients = resume["history"], resume["gradient_diagnostics"]
        calibration = resume["calibration"]
        adam, schedule = make_optimizer(parameters, calibration, args.steps)
        adam.load_state_dict(resume["optimizer_state"])
        schedule.load_state_dict(resume["scheduler_state"])
        restore_rng(resume["rng_states"])
        c.v2.save_json(output / "optimizer_calibration.json", calibration)
    else:
        first, budget, gradients = 1, 0.0, []
        history = [dict(step=0, v2_step=c.CONFIG["source_v2"]["start_step"], cumulative_rms_m_s=0.0,
                        holdout_raw_relative_l2=holdout_misfit(op, data, obs, direct),
                        **c.v2.model_metrics(vp, vp_true, sediment, deep))]
    for row in history:
        c.v2.append_history(history_path, row)
    for row in gradients:
        c.v2.append_history(gradients_path, row)

    def evaluate():
        return c.hybrid_loss(op, data, ws, obs, direct)[0]

    status = output / "run_status.json"
    c.v2.save_json(status, dict(state="running", completed_steps=first - 1, total_steps=args.steps))
    for step in range(first, args.steps + 1):
        step_start = perf_counter()
        model_step = step - 1
        diagnose = model_step % args.diagnostic_interval == 0
        pre, raw = c.hybrid_loss(op, data, ws, obs, direct, backward=True, split=diagnose)
        if diagnose:
            # 保存未经平滑的独立分量，用于计算真实更新的方向导数。
            raw = tuple(field.detach().clone() for field in raw)
            vp.grad = raw[0] + c.WEIGHT * raw[1]
        vp.grad = c.v2_run.smooth_gradient(vp.grad, kernels)
        gradient_rms = float(vp.grad[sediment].double().square().mean().sqrt())
        if not math.isfinite(gradient_rms):
            raise FloatingPointError("沉积层平滑梯度非有限")
        if step == 1:
            calibration = calibrate(vp, guard, bounds, gradient_rms)
            adam, schedule = make_optimizer(parameters, calibration, args.steps)
            if adam.state or adam.param_groups[0]["lr"] != calibration["lr_cal_m_s"]:
                raise RuntimeError("Adam 初始状态或首步学习率错误")
            c.v2.save_json(output / "optimizer_calibration.json", calibration)

        accepted, post, delta, attempts = guarded_update(
            guard, parameters, vp, adam, schedule, pre, evaluate, bounds, first_step=step == 1
        )
        if not torch.equal(vp[~sediment], water_tensor) or not bool(((vp >= bounds[0]) & (vp <= bounds[1])).all()):
            raise RuntimeError("实际模型违反水层冻结或速度边界")
        update_rms = float(delta[sediment].double().square().mean().sqrt())
        if step == 1 and accepted:
            target_rms = calibration["target_first_update_rms_m_s"]
            if abs(update_rms - target_rms) > 0.25:
                raise RuntimeError(f"首步真实 RMS {update_rms:.6f} m/s 偏离目标 {target_rms:g} m/s")
        budget += update_rms
        changes = {name: post[name] - pre[name] for name in OBJECTIVES}
        if diagnose:
            diagnostic = c.v2_run.hybrid_diagnostics(model_step, pre, raw, c.WEIGHT, sediment, kernels)
            directions = direction_diagnostics(raw, delta, sediment, deep)
            diagnostic.update(update_step=step, accepted=accepted, **directions["sediment"],
                              deep=directions["deep"], delta=changes)
            gradients.append(diagnostic)
            c.v2.append_history(gradients_path, diagnostic)
        actual = c.v2.model_metrics(vp, vp_true, sediment, deep)
        if step % args.diagnostic_interval == 0 or step == args.steps:
            actual["holdout_raw_relative_l2"] = holdout_misfit(op, data, obs, direct)
        torch.cuda.synchronize()
        row = dict(step=step, objective_model_step=model_step, accepted=accepted, pre=pre, post=post, delta=changes,
                   delta_v_rms=update_rms, cumulative_rms_m_s=budget, lambda_l2=c.WEIGHT,
                   lr=attempts[-1]["lr"][0] if accepted else adam.param_groups[0]["lr"],
                   next_nominal_lr=adam.param_groups[0]["lr"], step_attempts=attempts,
                   frozen_water_max_abs_delta_m_s=float((vp[~sediment] - water_tensor).abs().max()),
                   velocity_min_m_s=float(vp.min()), velocity_max_m_s=float(vp.max()),
                   seconds=perf_counter() - step_start, **actual)
        history.append(row)
        c.v2.append_history(history_path, row)
        print(f"step {step}/{args.steps} accepted={accepted} RMS={update_rms:.6f} "
              f"loss={post['loss']:.9g} seconds={row['seconds']:.2f}", flush=True)
        if not accepted:
            c.v2.save_json(status, dict(state="stopped_by_guard", completed_steps=step - 1, rejected_step=step))
            raise RuntimeError(f"第 {step} 步护栏拒绝，Adam、调度器和速度均已回滚")
        if step % args.checkpoint_interval == 0 or step == args.steps:
            save_checkpoint(output, step, vp, adam, schedule, budget, config, provenance, calibration, history, gradients)
        c.v2.save_json(status, dict(state="running", completed_steps=step, total_steps=args.steps))

    np.save(output / "vp_final.npy", vp.detach().cpu().numpy())
    c.v2.save_json(output / "summary.json",
                   dict(history=history, gradient_diagnostics=gradients, final_metrics=actual,
                        final_objective=post, calibration=calibration, lambda_l2=c.WEIGHT,
                        elapsed_s=perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        resumed_from=str(args.resume.resolve()) if resume else None, runtime=runtime))
    c.v2.save_json(status, dict(state="completed", completed_steps=args.steps, total_steps=args.steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("fixed_hybrid",), default="fixed_hybrid")
    parser.add_argument("--steps", type=int, default=c.OPT["steps"], help="总步数，也是 cosine 调度长度")
    parser.add_argument("--resume", type=Path, help="由本脚本生成的检查点，续跑写入独立目录")
    parser.add_argument("--output-dir", type=Path, default=c.ROOT / "results" / "fixed_hybrid")
    parser.add_argument("--diagnostic-interval", type=int, default=c.OPT["diagnostic_interval"])
    parser.add_argument("--checkpoint-interval", type=int, default=c.OPT["checkpoint_interval"])
    args = parser.parse_args()
    if min(args.steps, args.diagnostic_interval, args.checkpoint_interval) < 1:
        parser.error("总步数与各输出间隔必须为正整数")
    with c.new_output(args.output_dir) as output:
        try:
            run(output, args, c.init_device())
        except Exception as error:
            status = output / "run_status.json"
            if not status.exists() or c.read_json(status)["state"] != "stopped_by_guard":
                c.v2.save_json(status, dict(state="failed", error=str(error)))
            raise


if __name__ == "__main__":
    main()
