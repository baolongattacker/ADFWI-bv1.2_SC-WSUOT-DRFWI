"""固定源和采集的三阶段 L2 反演。接受后才推进步数、退火调度及位移预算。"""

import argparse
import gc
from datetime import datetime
import json
import os
import random
import shutil
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


def release_cuda_cache():
    """只回收无引用对象和空闲 CUDA 缓存，保留模型及优化器状态。"""
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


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
    settings = dict(settings)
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
        # 续跑的事件重算只写本臂的新目录；历史待处理预测只读复制。
        state["boundaries"] = [dict(row) for row in state["boundaries"]]
        for row in state["boundaries"]:
            if "pending" in row:
                origin = c.checked_path(c.ROOT / row["pending"])
                target = output / "diagnostic_inputs" / origin.name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(origin, target)
                row["pending"] = str(target.relative_to(c.ROOT))
                row["event_file"] = str((output / "events" / origin.name).relative_to(c.ROOT))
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
    run_peak_allocated = 0
    run_peak_reserved = 0

    def sample_memory(phase, step):
        """记录本步峰值与采样时活动分配，区分分配和缓存。"""
        nonlocal run_peak_allocated, run_peak_reserved
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        run_peak_allocated = max(run_peak_allocated, allocated)
        run_peak_reserved = max(run_peak_reserved, reserved)
        fraction = (runtime["nonallocator_baseline_bytes"] + reserved) / runtime["total_bytes"]
        row = dict(step=step, phase=phase, checkpoint_segments=segments,
                   allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                   peak_allocated_bytes=allocated, peak_reserved_bytes=reserved, peak_memory_fraction=fraction)
        with (output / "memory.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(row), file=stream)
        if fraction >= settings["memory_fraction_limit"]:
            raise RuntimeError(f"{phase} 第 {step} 步峰值保留显存占比 {fraction:.1%} 超过 75% 上限"
                               f"，allocated={allocated}，reserved={reserved}")
        return row

    def clean_holdout(phase, step):
        # 先释放上一计算的闲置缓存，防止其与留出正演的不同批形状叠加。
        release_cuda_cache()
        sample_memory(phase + "_before", step)

    def finish_holdout(phase, step):
        try:
            sample_memory(phase, step)
        finally:
            release_cuda_cache()
        sample_memory(phase + "_after_cleanup", step)

    def status(name, **extra):
        doc = dict(state=name, pid=os.getpid(), arm=arm, completed_steps=len(state["history"]),
                   requested_steps=cap, total_steps=TOTAL_STEPS, runtime=runtime,
                   checkpoint=str(last_checkpoint) if last_checkpoint is not None else None,
                   updated_at=datetime.now().astimezone().isoformat(), **extra)
        c.save_json(output / "status.json", doc)
        print(f"{arm} {name} {state['completed']}/{cap}", flush=True)

    def band_holdout(operator, band):
        step = state["completed"]
        clean_holdout("stage_holdout", step)
        pressure = c.pressure(operator, holdout, batch)
        prediction = taper_np * (pressure - band["direct"][holdout])
        result = c.relative_l2(prediction, band["obs"][holdout])
        del prediction, pressure
        finish_holdout("stage_holdout", step)
        return result

    def add_boundary(stage, side, vp_array, current_holdout):
        # 保存同一 15 Hz 物理窗下的留出预测，事件与 DCT 交给 AUX。
        step = state["completed"]
        clean_holdout("broad_holdout", step)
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
        del predicted
        finish_holdout("broad_holdout", step)

    try:
        status("running")
        idx, initial_local = c.stage_cursor(carry_at_start)
        for stage_idx in range(idx, len(c.STAGES)):
            release_cuda_cache()
            torch.cuda.reset_peak_memory_stats()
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
                torch.cuda.reset_peak_memory_stats()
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

                delta_np = model_array(delta).astype(np.float64)
                del delta
                vp.grad = None
                sample_memory("training", state["completed"] + 1)
                current = model_array(vp)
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
                usage = sample_memory("step", state["completed"])
                row.update({key: usage[key] for key in
                            ("peak_allocated_bytes", "peak_reserved_bytes", "peak_memory_fraction", "checkpoint_segments")})
                row["seconds"] = perf_counter() - wall
                state["history"].append(row)
                with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
                    print(json.dumps(row, allow_nan=False), file=stream)
                if periodic or end_stage or reached_cap:
                    last_checkpoint = save_checkpoint(output, state, stage_idx, vp, adam, scheduler, calibration, runtime)
                # 仅在实际靠近硬门禁时改用已验证的 32 段，下一步生效。
                if segments == 16 and usage["peak_memory_fraction"] >= 0.70:
                    segments = 32
                    settings["checkpoint_segments"] = segments
                    print(f"{arm} step={state['completed']} 峰值接近门禁，下一步使用 32 段 checkpoint", flush=True)
                    release_cuda_cache()
                status("running", stage=stage["name"], step_rms_m_s=accepted["rms_m_s"],
                       train_loss=row["post_loss"], seconds=row["seconds"])
                if reached_cap:
                    break
            del loss, op, vp, adam, scheduler, obs, direct, peak, band
            release_cuda_cache()
            if state["completed"] == cap:
                break

        del broad_op, taper, true, water, guard
        release_cuda_cache()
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
            completed_steps=len(state["history"]), total_steps=TOTAL_STEPS, runtime=runtime,
            manifest_sha256=fingerprint, history=state["history"], boundaries=diagnostics["boundaries"],
            calibrations=state["calibrations"], elapsed_s=perf_counter()-start, terminal_file=terminal.name,
            peak_allocated_bytes=run_peak_allocated, peak_reserved_bytes=run_peak_reserved,
            checkpoint=str(last_checkpoint), model_metrics=diagnostics["model_metrics"],
            peak_memory_fraction=(runtime["nonallocator_baseline_bytes"] + run_peak_reserved)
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
    from fix_checkpoint_metadata import install
    install()
    settings.update(batch_size=args.batch_size, checkpoint_segments=args.checkpoint_segments)
    for arm in args.arms:
        torch.cuda.reset_peak_memory_stats()
        run_arm(args.output_dir or (c.ROOT / "results" / arm), arm, args.max_steps, args.resume,
                fingerprint, settings, device, runtime)


if __name__ == "__main__":
    main()
