"""固定源和采集的三阶段 L2 反演。接受后才推进步数、退火调度及位移预算。"""

import argparse
from datetime import datetime
import json
import os
import random
from time import perf_counter

import numpy as np
import torch

import common as c

TOTAL_STEPS = sum(stage["steps"] for stage in c.STAGES)


def model_array(vp):
    return vp.detach().cpu().numpy().copy()


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def resume_state(path, arm, fingerprint):
    """读取可信的 V4 本地 checkpoint，验证臂名、冻结指纹与接受步序列。"""
    state = torch.load(path, map_location="cpu", weights_only=False)
    completed = state["completed"]
    idx, local = c.stage_cursor(completed)
    expected_stage = idx if local or completed == 0 else idx - 1
    expected_local = local if local or completed == 0 else c.STAGES[expected_stage]["steps"]
    if (state["manifest_sha256"] != fingerprint or state["arm"] != arm
            or state["config"] != c.CONFIG
            or len(state["history"]) != completed
            or [row["step"] for row in state["history"]] != list(range(1, completed+1))
            or state["stage_index"] != expected_stage or state["stage_completed"] != expected_local):
        raise ValueError("checkpoint 的配置、冻结输入或接受步序列不一致")
    return state


def save_checkpoint(output, state, idx, vp, adam, scheduler, calibration, runtime=None):
    """保存已接受状态和本阶段全部优化器信息，输出路径保持原历史可读。"""
    completed = state["completed"]
    stage_offset = sum(stage["steps"] for stage in c.STAGES[:idx])
    transaction = dict(state, stage_index=idx, stage_name=c.STAGES[idx]["name"],
                       stage_completed=completed - stage_offset, vp=vp.detach().cpu(),
                       adam=adam.state_dict(), scheduler=scheduler.state_dict(),
                       calibration=calibration, rng=rng_state(), runtime=runtime)
    filename = output / "checkpoints" / f"step_{completed:04d}.pt"
    c.atomic_write(filename, lambda file: torch.save(transaction, file))
    return filename


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def training_tensors(band, device):
    obs, direct = (torch.as_tensor(band[name], device=device) for name in ("obs", "direct"))
    return obs, direct, c.observation_peak(obs)


def run_arm(output, arm, cap, resume, fingerprint, settings, device, runtime):
    models = c.read_npz(c.FROZEN / "models_and_geometry.npz")
    source = models[arm]
    start = perf_counter()
    count = len(models["source_x_train"])
    train = np.arange(count)
    holdout = np.arange(count, len(models["source_x"]))
    taper_np = c.record_taper()[None, :, None]
    taper = torch.as_tensor(taper_np, device=device)
    true = torch.as_tensor(models["vp_true"], device=device)
    water = torch.as_tensor(models["water"], device=device)
    water_rows = int(models["water"][:, 0].sum())
    masks = c.regional_masks(models)
    guard = c.make_guard(masks, device)
    batch, segments = settings["batch_size"], settings["checkpoint_segments"]
    opt = c.OPT
    saved = resume_state(resume, arm, fingerprint) if resume else None
    carry_at_start = saved["completed"] if saved else 0
    if carry_at_start >= cap:
        raise ValueError("此次目标步数必须超过 checkpoint 已接受步数")
    current = saved["vp"].numpy().copy() if saved else source.copy()
    if (current.shape != source.shape or not np.isfinite(current).all()
            or current.min() < c.BOUNDS[0] or current.max() > c.BOUNDS[1]
            or not np.array_equal(current[models["water"]], models["vp_true"][models["water"]])):
        raise ValueError("恢复模型违背冻结模型、限幅或水掩码")
    state = (dict(arm=arm, completed=0, history=[], boundaries=[], stage_models={}, calibrations={},
                  cumulative_update_rms_m_s=0.0, config=c.CONFIG, manifest_sha256=fingerprint)
             if saved is None else {key: saved[key] for key in (
                 "arm", "completed", "history", "boundaries", "stage_models", "calibrations",
                 "cumulative_update_rms_m_s", "config", "manifest_sha256")})

    output.mkdir(parents=True, exist_ok=False)
    if saved:
        restore_rng(saved["rng"])
        with (output / "history.jsonl").open("x", encoding="utf-8") as stream:
            for row in state["history"]:
                print(json.dumps(row, allow_nan=False), file=stream)
    broad_stage = c.STAGES[-1]
    broad_band = c.load_band(broad_stage)
    broad_obs = broad_band["obs"][holdout]
    broad_direct = broad_band["direct"][holdout]
    broad_op = c.make_operator(models, current, broad_band["wavelet"], c.PML["inversion_cells"], device)
    partial = cap < TOTAL_STEPS
    last_checkpoint = resume

    def status(name, **extra):
        doc = dict(state=name, pid=os.getpid(), arm=arm, completed_steps=state["completed"],
                   requested_steps=cap, total_steps=TOTAL_STEPS, runtime=runtime,
                   checkpoint=str(last_checkpoint) if last_checkpoint is not None else None,
                   updated_at=datetime.now().astimezone().isoformat(), **extra)
        c.save_json(output / "status.json", doc)
        print(f"{arm} {name} {state['completed']}/{cap}", flush=True)

    def band_holdout(operator, band):
        pressure = c.pressure(operator, holdout, batch)
        obs = band["obs"][holdout]
        prediction = taper_np * (pressure - band["direct"][holdout])
        return c.relative_l2(prediction, obs)

    def add_boundary(stage, side, vp_array, current_holdout):
        # 保存同一 15 Hz 物理窗下的留出预测，事件与 DCT 交给 AUX。
        with torch.no_grad():
            broad_op.model.vp.copy_(torch.as_tensor(vp_array, device=device))
        predicted = taper_np * (c.pressure(broad_op, holdout, batch) - broad_direct)
        key = f"{stage['name']}_{side}_{state['completed']:04d}.npz"
        pending = output / "diagnostic_inputs" / key
        c.save_npz(pending, prediction=predicted, vp=vp_array)
        state["boundaries"].append(dict(
            stage=stage["name"], edge=side, step=state["completed"], holdout_relative_l2=current_holdout,
            event_file=str((output / "events" / key).relative_to(c.ROOT)),
            pending=str(pending.relative_to(c.ROOT)),
            broadband_holdout_relative_l2=c.relative_l2(predicted, broad_obs),
        ))

    try:
        status("running")
        idx, initial_local = c.stage_cursor(carry_at_start)
        for stage_idx in range(idx, len(c.STAGES)):
            stage = c.STAGES[stage_idx]
            local_completed = initial_local if stage_idx == idx else 0
            band = broad_band if stage == broad_stage else c.load_band(stage)
            op = c.make_operator(models, current, band["wavelet"], c.PML["inversion_cells"], device, trainable=True)
            obs, direct, peak = training_tensors(band, device)
            vp = op.model.vp
            if local_completed:
                calibration = saved["calibration"]
                adam = c.make_adam(vp, calibration["lr"], calibration["eps"])
                scheduler = c.make_scheduler(adam, stage["steps"])
                adam.load_state_dict(saved["adam"])
                scheduler.load_state_dict(saved["scheduler"])
            else:
                calibration = adam = scheduler = None
                add_boundary(stage, "start", current, band_holdout(op, band))

            def loss(backward=False):
                return c.training_loss(op, obs, direct, peak, taper, train, batch, segments, backward=backward)

            for stage_step in range(local_completed + 1, stage["steps"] + 1):
                wall = perf_counter()
                before = loss(backward=True)
                raw_rms = float(vp.grad[guard.sediment].double().square().mean().sqrt())
                vp.grad = c.smooth_gradient(vp.grad, water_rows, stage["sigma_zx"])
                smooth_rms = float(vp.grad[guard.sediment].double().square().mean().sqrt())
                if calibration is None:
                    calibration = c.calibrate(vp, true, water, guard, stage["first_rms_m_s"])
                    adam = c.make_adam(vp, calibration["lr"], calibration["eps"])
                    scheduler = c.make_scheduler(adam, stage["steps"])
                try:
                    delta, attempts = c.guarded_update(vp, true, water, adam, scheduler, guard, before, loss,
                                     first_target=stage["first_rms_m_s"] if stage_step == 1 else None,
                                     first_backoff=stage_idx > 0 and stage_step == 1)
                except c.StepRejected as exc:
                    rejected = dict(stage=stage["name"], stage_step=stage_step, step=state["completed"]+1,
                                    pre_loss=before, attempts=exc.attempts)
                    c.save_json(output / "rejected_step.json", rejected)
                    # 阶段首步被拒时保留上一阶段的最后 checkpoint。
                    if stage_step > 1:
                        last_checkpoint = save_checkpoint(output, state, stage_idx, vp, adam, scheduler, calibration, runtime)
                    status("stopped_by_guard", rejected=rejected)
                    raise

                current = model_array(vp)
                delta_np = model_array(delta).astype(np.float64)
                old = current.astype(np.float64) - delta_np
                truth_direction = models["vp_true"].astype(np.float64) - old
                cosines = {}
                for label, mask in masks.items():
                    a, b = delta_np[mask], truth_direction[mask]
                    denominator = np.linalg.norm(a) * np.linalg.norm(b)
                    cosines[label] = float(np.dot(a, b) / denominator) if denominator else None
                accepted = attempts[-1]
                if stage_step == 1:
                    calibration.update(calibrated_lr=calibration["lr"], lr=accepted["accepted_stage_base_lr"],
                                       accepted_first_rms_m_s=accepted["rms_m_s"], first_step_retries=accepted["retry"])
                    state["calibrations"][stage["name"]] = calibration
                    print(f"{arm} {stage['name']} first-step calibrated LR={calibration['calibrated_lr']:.8g} "
                          f"accepted base LR={calibration['lr']:.8g} RMS={accepted['rms_m_s']:.8g} "
                          f"retries={accepted['retry']}", flush=True)
                state["completed"] += 1
                state["cumulative_update_rms_m_s"] += accepted["rms_m_s"]
                row = dict(step=state["completed"], stage=stage["name"], stage_step=stage_step,
                           pre_loss=before, post_loss=accepted["objective_candidate"],
                           step_rms_m_s=accepted["rms_m_s"],
                           cumulative_update_rms_m_s=state["cumulative_update_rms_m_s"],
                           net_displacement_rms_m_s=c.rms((current.astype(np.float64) - source)[masks["sediment"]]),
                           water_update_max_abs_m_s=float(np.max(np.abs(delta_np[models["water"]]))),
                           direction_cosine=cosines, effective_lr=accepted["lr"], nominal_lr=accepted["nominal_lr"],
                           next_nominal_lr=adam.param_groups[0]["lr"], retries=accepted["retry"],
                           attempts=attempts, raw_gradient_rms=raw_rms, smoothed_gradient_rms=smooth_rms,
                           **c.model_metrics(current, models, masks=masks))
                fraction = (runtime["nonallocator_baseline_bytes"] + torch.cuda.max_memory_reserved()) / runtime["total_bytes"]
                row["peak_memory_fraction"] = fraction
                if fraction >= settings["memory_fraction_limit"]:
                    raise RuntimeError(f"峰值显存占比 {fraction:.1%} 超过本轮 75% 上限")
                end_stage = stage_step == stage["steps"]
                periodic = state["completed"] % opt["checkpoint_interval"] == 0
                reached_cap = state["completed"] == cap
                if periodic or end_stage or reached_cap or (partial and stage_step == 1):
                    row["holdout_relative_l2"] = band_holdout(op, band)
                if end_stage:
                    state["stage_models"][stage["name"]] = current.copy()
                    c.atomic_write(output / "stage_models" / (stage["name"] + ".npy"), lambda f: np.save(f, current))
                    add_boundary(stage, "end", current, row["holdout_relative_l2"])
                if partial and not end_stage and (stage_step == 1 or reached_cap):
                    add_boundary(stage, "sample", current, row["holdout_relative_l2"])
                torch.cuda.synchronize()
                row["seconds"] = perf_counter() - wall
                state["history"].append(row)
                with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
                    print(json.dumps(row, allow_nan=False), file=stream)
                if periodic or end_stage or reached_cap:
                    last_checkpoint = save_checkpoint(output, state, stage_idx, vp, adam, scheduler, calibration, runtime)
                status("running", stage=stage["name"], step_rms_m_s=accepted["rms_m_s"],
                       train_loss=row["post_loss"], seconds=row["seconds"])
                if reached_cap:
                    break
            del op, vp, adam, scheduler, obs, direct, peak, band
            if state["completed"] == cap:
                break

        # 将恢复过来的完整阶段也落入本次输出，比较程序只需读取当前目录。
        for name, velocity in state["stage_models"].items():
            dest = output / "stage_models" / (name + ".npy")
            if not dest.exists():
                c.atomic_write(dest, lambda f: np.save(f, velocity))
        complete = state["completed"] == TOTAL_STEPS
        terminal = output / ("vp_final.npy" if complete else "vp_latest.npy")
        c.atomic_write(terminal, lambda f: np.save(f, current))
        status("diagnostics")
        job = output / "diagnostic_inputs"
        c.save_json(job / "requests.json", dict(boundaries=state["boundaries"], terminal_file=terminal.name))
        c.aux_run("diagnostics", job, output)
        diagnostics = c.read_json(job / "reply.json")
        summary = dict(
            state="completed" if complete else "partial", arm=arm, initial_v2_step=120,
            completed_steps=state["completed"], total_steps=TOTAL_STEPS, runtime=runtime,
            manifest_sha256=fingerprint, history=state["history"], boundaries=diagnostics["boundaries"],
            calibrations=state["calibrations"], elapsed_s=perf_counter()-start, terminal_file=terminal.name,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            checkpoint=str(last_checkpoint), model_metrics=diagnostics["model_metrics"],
            peak_memory_fraction=(runtime["nonallocator_baseline_bytes"] + torch.cuda.max_memory_reserved())
                                 / runtime["total_bytes"], settings=settings,
        )
        c.save_json(output / "summary.json", summary)
        status(summary["state"])
    except c.StepRejected:
        raise
    except BaseException as exc:
        status("failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=tuple(c.ARMS), default=list(c.ARMS))
    parser.add_argument("--resume", type=c.checked_path)
    parser.add_argument("--max-steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-size", type=int, default=c.CONFIG["backend"]["batch_size"])
    parser.add_argument("--checkpoint-segments", type=int, default=c.CONFIG["backend"]["checkpoint_segments"])
    parser.add_argument("--output-dir", type=c.checked_path)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= TOTAL_STEPS or len(set(args.arms)) != len(args.arms):
        parser.error("步数与臂选择无效")
    if (args.resume or args.max_steps < TOTAL_STEPS) and args.output_dir is None:
        parser.error("续跑或截断试验需要独立 --output-dir")
    if args.resume and len(args.arms) != 1:
        parser.error("每个 checkpoint 对应一臂")
    if args.output_dir is not None and len(args.arms) != 1:
        parser.error("--output-dir 对应一臂，三臂使用 results 下的默认子目录")
    if args.batch_size < 1 or args.checkpoint_segments < 1:
        parser.error("微批数和 checkpoint 段数必须为正")
    if args.dry_run:
        report_path = c.FROZEN / "qc_report.json"
        qc_state = c.read_json(report_path)["status"] if report_path.is_file() else "not_run"
        print(json.dumps(dict(arms=args.arms, stages=c.STAGES, max_steps=args.max_steps, qc=qc_state),
                           indent=2, ensure_ascii=False))
        if qc_state == "passed":
            c.validated_manifest()
        return
    device, runtime = c.init_dw_device()
    _, fingerprint, settings = c.validated_manifest(cuda_runtime=runtime)
    settings.update(batch_size=args.batch_size, checkpoint_segments=args.checkpoint_segments)
    for arm in args.arms:
        torch.cuda.reset_peak_memory_stats()
        run_arm(args.output_dir or (c.ROOT / "results" / arm), arm, args.max_steps, args.resume,
                fingerprint, settings, device, runtime)


if __name__ == "__main__":
    main()
