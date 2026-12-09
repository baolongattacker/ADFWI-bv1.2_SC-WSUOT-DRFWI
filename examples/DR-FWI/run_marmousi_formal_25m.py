"""全 78 炮 25 m 双臂反演独立分段入口：先实测 5/10/13 微批吞吐，再完成 3→5 Hz 反演与 8 Hz 交接后硬停止。"""

import argparse
from datetime import datetime, timedelta, timezone
import gc
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

import bench_marmousi_depth_taper_throughput as bench_utils
import run_marmousi_working_inversion as inversion
import supervise_marmousi_formal as supervisor
from prepare_marmousi_observations import HOLDOUT, read_json, sha256
from run_sc_wsuot_small import save_json, save_npz


ARMS = ("A", "B")
DEPTH_TAPER = dict(inversion.DEFAULT_DEPTH_TAPER)
TARGET_RMS_BY_BAND = {3: 10., 5: 7.}
UPDATES_BY_BAND = {3: 20, 5: 20}
BENCH_BAND = 5
BENCH_BATCHES = (5, 10, 13)
BENCH_SEGMENTS = 32
MAX_RESERVED_FRACTION = .90
BENCH_LIMITS = dict(bench_utils.LIMITS)
DEFAULT_BENCH_LR = {"A": 5.9129262190861344e-05, "B": 1.1309991328327882e-04}


def require(condition, message):
    supervisor.require(condition, message)


def verify_inputs(pilot, baseline):
    """核对冻结 85 炮观测归档、78 炮训练集、双 A10 卡号和 8 Hz 平滑初模基线。"""
    data = pilot / "observations"
    manifest_path = data / "manifest.json"
    digest = sha256(manifest_path)
    manifest = read_json(manifest_path)
    train = manifest["train_shot_indices"]
    require(train == np.setdiff1d(np.arange(85), HOLDOUT).tolist(), "正式训练集与冻结 78 炮不一致")
    require(manifest["holdout_shot_indices"] == list(HOLDOUT), "留出炮编号与冻结方案不一致")
    gpu = [card[1] for card in read_json(pilot / "job.json")["gpu"]]
    require(len(gpu) == 2, "预演 job.json 未记录两张已验证 A10")

    baseline_json = baseline / "holdout.json"
    baseline_npz = baseline / "holdout.npz"
    baseline_plan = baseline.with_suffix(".json")
    require(baseline_json.is_file() and baseline_npz.is_file() and baseline_plan.is_file(),
            f"8 Hz 平滑初模基线归档不完整：{baseline}")
    plan_meta = read_json(baseline_plan)
    require(plan_meta["data_manifest_sha256"] == digest and plan_meta["band"] == 8,
            "复用的 8 Hz 基线与观测归档不符")
    with np.load(data / "fine.npz") as fine_grid, np.load(baseline_npz) as archive:
        np.testing.assert_array_equal(archive["vp"], fine_grid["start"])
        np.testing.assert_array_equal(archive["shot_indices"], HOLDOUT)
        truth, start, x, z = fine_grid["vp"], fine_grid["start"], fine_grid["x"], fine_grid["z"]
    baseline_summary = read_json(baseline_json)
    baseline_model = inversion.model_metrics(start, truth, z, float(x[1] - x[0]),
                                             slowness_sigma_m=supervisor.SLOWNESS_SIGMA_M)
    return dict(
        data=data,
        manifest=manifest,
        digest=digest,
        train=train,
        gpu=gpu,
        baseline_summary=baseline_summary,
        baseline_model=baseline_model,
        baseline_sha256={str(baseline_json): sha256(baseline_json), str(baseline_npz): sha256(baseline_npz)},
    )


def bench_worker(plan_path):
    """在真实 78 炮（每卡 39 炮）、5 Hz、2000-3000 m 衰减下实测单轮吞吐、显存与数值一致性。"""
    cfg = read_json(plan_path)
    out = Path(cfg["out"])
    reference = Path(cfg["reference"])
    data = Path(cfg["data"])
    manifest = read_json(data / "manifest.json")
    require(sha256(data / "manifest.json") == cfg["data_manifest_sha256"], "观测归档指纹变化")
    arm = cfg["arm"]
    shots = np.asarray(manifest["train_shot_indices"], dtype=int)
    require(len(shots) == 78, "全炮测速必须使用全部 78 训练炮")
    taper = inversion.validate_depth_taper(cfg["depth_taper"])
    spec = dict(
        lr=float(cfg["lr"]),
        updates=1,
        micro_batch=int(cfg["batch"]),
        checkpoint_segments=int(cfg["segments"]),
        decay_every=50,
        decay=.75,
        depth_taper=taper,
    )
    baseline = reference == out
    baseline_result = None if baseline else read_json(reference / "result.json")

    torch.set_num_threads(2)
    rank, world, device = inversion.coarse.init_distributed("cuda:0")
    try:
        require(world == 2, "全 78 炮测速要求双卡并行")
        local = shots[inversion.coarse.shot_shard(len(shots), rank, world)]
        require(len(local) == 39, f"期望每卡 39 炮，实际 {len(local)}")
        case = inversion.load_band(data, manifest, BENCH_BAND, local)
        start = case["start"]
        start_sha = hashlib.sha256(start.tobytes()).hexdigest()
        if baseline_result is not None:
            require(start_sha == baseline_result["start_sha256"], "测速起点模型与基准不一致")

        # 预热当前微批形状的传播器与自动微分内核。
        nt_warm = 128
        tiny = dict(case, config=dict(case["config"], nt=nt_warm), pulse=case["pulse"][:nt_warm],
                    obs=np.ascontiguousarray(case["obs"][:, :nt_warm]), taper=case["taper"][:, :nt_warm])
        fwi_w, opt_w, sch_w = inversion.make_fwi(tiny, BENCH_BAND, "l2", start, spec, world, device)
        inversion.update(fwi_w, dict(spec, checkpoint_segments=2), 0, device)
        del fwi_w, opt_w, sch_w
        gc.collect()
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(device)
        fwi, optimizer, scheduler = inversion.make_fwi(case, BENCH_BAND, inversion.ARMS[arm], start, spec, world, device)
        inversion.synchronize(device)
        activity_log = out / "gpu_samples.log"
        with bench_utils.sample_gpu(activity_log, rank == 0):
            inversion.coarse.dist_barrier()
            t0 = time.perf_counter()
            vp, loss, residual = inversion.update(fwi, spec, 0, device)
            inversion.synchronize(device)
            inversion.coarse.dist_barrier()
            elapsed = time.perf_counter() - t0

        card = dict(
            rank=rank,
            shots_local=int(len(local)),
            seconds=elapsed,
            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
            capacity_gib=torch.cuda.get_device_properties(device).total_memory / 2**30,
        )
        ranks = [None] * world
        dist.all_gather_object(ranks, card)
        gathered = [torch.empty(vp.shape, dtype=torch.float32, device=device) for _ in range(world)]
        dist.all_gather(gathered, torch.as_tensor(vp, device=device))
        rank_diff = float((gathered[0] - gathered[1]).abs().max())
        if rank == 0:
            delta = vp - start
            g_error = bench_utils.gradient_error(fwi.model.parameters(), reference / "gradient.npy", baseline=baseline)
            if baseline:
                loss_error, update_error = 0., 0.
                save_npz(reference / "delta_vp.npz", delta_vp=delta)
            else:
                ref_loss = baseline_result["loss"]
                with np.load(reference / "delta_vp.npz") as archive:
                    ref_delta = archive["delta_vp"]
                loss_error = abs(loss - ref_loss) / max(abs(ref_loss), 1.e-30)
                update_error = inversion.rms_fp64(delta - ref_delta) / max(inversion.rms_fp64(ref_delta), 1.e-30)
            errors = dict(
                loss_rel=loss_error,
                grad_rel_l2=g_error,
                update_rel_l2=update_error,
                sinkhorn_residual_s2=residual,
                rank_velocity_diff_m_s=rank_diff,
            )
            headroom = all(r["peak_reserved_gib"] <= MAX_RESERVED_FRACTION * r["capacity_gib"] for r in ranks)
            passed = all(errors[k] < limit for k, limit in BENCH_LIMITS.items()) and headroom
            save_json(out / "result.json", dict(
                status="completed",
                passed=passed,
                memory_headroom_ok=headroom,
                arm=arm,
                band_hz=BENCH_BAND,
                shots=78,
                micro_batch=spec["micro_batch"],
                checkpoint_segments=spec["checkpoint_segments"],
                depth_taper=taper,
                lr=spec["lr"],
                ranks=ranks,
                wall_s=max(r["seconds"] for r in ranks),
                gpu_activity=bench_utils.sampled_activity(activity_log),
                loss=loss,
                consistency=errors,
                update_rms_m_s=inversion.rms_fp64(delta),
                start_sha256=start_sha,
            ))
        inversion.coarse.dist_barrier()
    except RuntimeError as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA out of memory" in str(exc):
            save_json(out / f"oom_rank{rank}.json", dict(rank=rank, error=str(exc)))
        raise
    finally:
        inversion.coarse.cleanup_distributed()


def run_bench78(out, env, *, depth_taper, batches=BENCH_BATCHES, segments=BENCH_SEGMENTS):
    """在真实 78 炮 5 Hz 上测试候选微批，选出双臂共同通过且总墙钟最短的配置。"""
    bench_dir = out / "bench78"
    bench_dir.mkdir(parents=True, exist_ok=True)
    index = bench_dir / "summary.json"
    rows = []

    def run_trial(arm, batch):
        tag = f"{arm}_mb{batch}_ck{segments}"
        folder = bench_dir / tag
        folder.mkdir()
        reference = bench_dir / f"{arm}_mb{batches[0]}_ck{segments}"
        plan_path = folder / "plan.json"
        save_json(plan_path, dict(
            data=str(env["data"]),
            data_manifest_sha256=env["digest"],
            arm=arm,
            batch=int(batch),
            segments=int(segments),
            depth_taper=depth_taper,
            lr=DEFAULT_BENCH_LR[arm],
            out=str(folder),
            reference=str(reference),
        ))
        argv = [
            sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
            str(Path(__file__).resolve()), "--bench-worker", str(plan_path),
        ]
        try:
            supervisor.run_child(bench_dir, tag, argv, env["gpu"])
        except RuntimeError:
            if not list(folder.glob("oom_rank*.json")):
                raise
            row = dict(status="oom", passed=False, arm=arm, band_hz=BENCH_BAND,
                       shots=78, micro_batch=int(batch), checkpoint_segments=int(segments))
            save_json(folder / "result.json", row)
            rows.append(row)
            save_json(index, dict(trials=rows))
            return row
        row = read_json(folder / "result.json")
        rows.append(row)
        save_json(index, dict(trials=rows))
        return row

    supervisor.publish(out, "running", "bench78", candidates=list(batches), segments=segments)
    b_trials = {}
    b_ref = run_trial("B", batches[0])
    require(b_ref["passed"], f"78 炮 B 臂基准 {batches[0]}/{segments} 未通过数值或显存检查")
    b_trials[batches[0]] = b_ref
    for batch in batches[1:]:
        row = run_trial("B", batch)
        b_trials[batch] = row
        if row["status"] == "oom":
            break

    a_ref = run_trial("A", batches[0])
    require(a_ref["passed"], f"78 炮 A 臂基准 {batches[0]}/{segments} 未通过数值或显存检查")
    a_trials = {batches[0]: a_ref}

    # 按 B 臂耗时从低到高检查通过的候选微批；最快候选在 A 臂同样通过且总耗时更短即锁定。
    passing_b = sorted((row for row in b_trials.values() if row["passed"]), key=lambda r: r["wall_s"])
    best_batch = batches[0]
    best_combined_s = a_ref["wall_s"] + b_ref["wall_s"]
    for cand in passing_b:
        mb = cand["micro_batch"]
        if mb == batches[0]:
            break
        a_row = run_trial("A", mb)
        a_trials[mb] = a_row
        if a_row["passed"]:
            combined_s = a_row["wall_s"] + cand["wall_s"]
            if combined_s < best_combined_s:
                best_batch = mb
                best_combined_s = combined_s
                break

    selected = dict(micro_batch=int(best_batch), checkpoint_segments=int(segments))
    sel_a, sel_b = a_trials[best_batch], b_trials[best_batch]
    # 25 m 正式工时粗估（20 步 3 Hz + 20 步 5 Hz，以较重的 5 Hz 单轮作为保守上界）。
    est_25m_hours = (20. * (sel_a["wall_s"] + sel_b["wall_s"]) * 2.) / 3600.
    summary = dict(
        trials=rows,
        selected_common=selected,
        baseline_mb5=dict(A_wall_s=a_ref["wall_s"], B_wall_s=b_ref["wall_s"],
                          combined_wall_s=a_ref["wall_s"] + b_ref["wall_s"]),
        selected_metrics=dict(
            A_wall_s=sel_a["wall_s"],
            B_wall_s=sel_b["wall_s"],
            combined_wall_s=best_combined_s,
            A_peak_reserved_gib=max(r["peak_reserved_gib"] for r in sel_a["ranks"]),
            B_peak_reserved_gib=max(r["peak_reserved_gib"] for r in sel_b["ranks"]),
            B_sinkhorn_residual_s2=sel_b["consistency"]["sinkhorn_residual_s2"],
            speedup_A_vs_mb5=a_ref["wall_s"] / sel_a["wall_s"],
            speedup_B_vs_mb5=b_ref["wall_s"] / sel_b["wall_s"],
            speedup_combined_vs_mb5=(a_ref["wall_s"] + b_ref["wall_s"]) / best_combined_s,
        ),
        estimated_formal_25m_hours_upper=est_25m_hours,
        both_arms_numerically_passed=bool(sel_a["passed"] and sel_b["passed"]),
        shots=78,
        band_hz=BENCH_BAND,
        depth_taper=depth_taper,
    )
    save_json(index, summary)
    supervisor.publish(out, "completed_bench78", "bench78", summary=str(index), selected=selected,
                       estimated_formal_25m_hours_upper=round(est_25m_hours, 2))
    return summary


def run_formal_25m(pilot, baseline, out, *, micro_batch, checkpoint_segments, depth_taper, bench_summary_path=None):
    """执行真实 78 炮 25 m（3 Hz→5 Hz）双臂反演，完成 8 Hz 交接报告后硬停止（不进入 12.5 m）。"""
    env = verify_inputs(pilot, baseline)
    taper = inversion.validate_depth_taper(depth_taper)
    require(micro_batch >= 1 and checkpoint_segments >= 1, "微批与检查点分段必须为正")
    data, digest, train, gpu = env["data"], env["digest"], env["train"], env["gpu"]

    old_stages = read_json(pilot / "calibration/pilot_recipe.json")["stages"]
    coarse_specs = {}
    for arm in ARMS:
        coarse_specs[arm] = {}
        for band in (3, 5):
            # 复用历史首步学习率作为 78 炮实测标定的初猜，正式学习率由 78 炮实际起点重新标定。
            init_lr = DEFAULT_BENCH_LR[arm] if band == 5 else old_stages[arm][str(band)]["lr"]
            coarse_specs[arm][str(band)] = dict(
                lr=float(init_lr),
                updates=UPDATES_BY_BAND[band],
                micro_batch=int(micro_batch),
                checkpoint_segments=int(checkpoint_segments),
                decay_every=50,
                decay=.75,
                depth_taper=taper,
            )

    code = inversion.code_identity()
    code["files"][str(Path(__file__).resolve())] = sha256(Path(__file__))
    code["files"][str(Path(supervisor.__file__).resolve())] = sha256(Path(supervisor.__file__))
    save_json(out / "provenance.json", dict(
        mode="formal_78shot_25m_stop_at_8hz_handoff",
        pilot=str(pilot),
        baseline=str(baseline),
        baseline_sha256=env["baseline_sha256"],
        bench_summary=None if bench_summary_path is None else str(bench_summary_path),
        data_manifest_sha256=digest,
        shots=len(train),
        gpu=gpu,
        depth_taper=taper,
        micro_batch=int(micro_batch),
        checkpoint_segments=int(checkpoint_segments),
        target_rms_by_band={str(k): v for k, v in TARGET_RMS_BY_BAND.items()},
        updates_by_band={str(k): v for k, v in UPDATES_BY_BAND.items()},
        hard_stop_after="8hz_handoff",
        code=code,
    ))

    supervisor.publish(out, "running", "25m_start", micro_batch=int(micro_batch),
                       checkpoint_segments=int(checkpoint_segments), depth_taper=taper)
    starts = {arm: str(data / "coarse.npz") for arm in ARMS}
    supervisor.run_bands(out, data, digest, train, gpu, "25m", (3, 5), starts, coarse_specs,
                         target_rms_by_band=TARGET_RMS_BY_BAND)

    baseline_summary = env["baseline_summary"]
    baseline_model = env["baseline_model"]
    gate_recipe = out / "gate_recipe.json"
    save_json(gate_recipe, dict(
        min_half_cycle_pass_fraction=max(supervisor.MIN_HALF_CYCLE_FRACTION, baseline_summary["pass_fraction"]),
        max_bottom500_rmse_m_s=(supervisor.rmse(baseline_summary, "model_error", "bottom500") +
                                supervisor.MAX_BOTTOM500_INCREASE_M_S),
        max_pressure_relative_rms=baseline_summary["pressure_relative_rms"],
        max_structure_rmse_m_s=baseline_model["structure_rmse_m_s"],
        max_low_wavenumber_slowness_rmse_us_m=baseline_model["low_wavenumber_slowness_rmse_us_m"],
    ))

    gates = {}
    for arm in ARMS:
        transfer = out / "handoff" / arm
        transfer.mkdir(parents=True, exist_ok=True)
        supervisor.run_child(out, f"handoff_{arm}", [
            sys.executable, "-u", inversion.__file__, "handoff",
            "--data", str(data), "--out", str(transfer), "--arm", arm,
            "--input", str(out / "25m"), "--gate-recipe", str(gate_recipe),
        ], gpu[:1])
        gate = read_json(transfer / "handoff.json")
        model = transfer / "holdout.npz"
        require(gate["training_shot_indices"] == train and gate["data_manifest_sha256"] == digest and
                sha256(model) == gate["handoff_sha256"], f"{arm} 臂全炮交接指纹不符")
        gates[arm] = gate

    # 汇总 3/5 Hz 标定、轨迹、耗时及双臂 8 Hz 交接对比，供人工决定是否升格 12.5 m。
    bands_summary = {}
    for band in (3, 5):
        cal = read_json(out / f"25m_{band}hz_first_step_result.json")
        arm_rows = {}
        for arm in ARMS:
            hist = read_json(out / "25m" / arm / f"band_{band}hz/history.json")
            losses = np.asarray([row["native_loss"] for row in hist])
            arm_rows[arm] = dict(
                updates=len(hist),
                first_update_rms_m_s=hist[0]["update_rms_m_s"],
                calibrated_rms_m_s=cal["arms"][arm]["selected"]["update_rms_m_s"],
                early5_loss_median=float(np.median(losses[:5])),
                late5_loss_median=float(np.median(losses[-5:])),
                loss_decreased=bool(np.median(losses[-5:]) < np.median(losses[:5])),
                max_sinkhorn_residual_s2=max(row["max_sinkhorn_residual_s2"] for row in hist),
                total_wall_s=float(sum(row["wall_s"] for row in hist)),
                median_step_wall_s=float(np.median([row["wall_s"] for row in hist])),
            )
        bands_summary[str(band)] = dict(
            target_rms_m_s=cal["target_rms_m_s"],
            first_step_ratio_max_over_min=cal["first_step_ratio_max_over_min"],
            arms=arm_rows,
        )

    both_passed = all(gates[arm]["passed"] for arm in ARMS)
    summary_path = out / "formal_25m_summary.json"
    save_json(summary_path, dict(
        hard_stop_after="8hz_handoff",
        next_stage_12p5m_started=False,
        both_arms_passed_handoff=both_passed,
        data_manifest_sha256=digest,
        shots=78,
        micro_batch=int(micro_batch),
        checkpoint_segments=int(checkpoint_segments),
        depth_taper=taper,
        gate_recipe=read_json(gate_recipe),
        baseline=dict(holdout=baseline_summary, model=baseline_model),
        bands=bands_summary,
        handoffs=gates,
        pass_fraction_B_minus_A=gates["B"]["pass_fraction"] - gates["A"]["pass_fraction"],
        bottom500_increase_m_s={
            arm: supervisor.rmse(gates[arm], "model_error", "bottom500") -
            supervisor.rmse(baseline_summary, "model_error", "bottom500")
            for arm in ARMS
        },
    ))
    final_state = "completed_passed" if both_passed else "completed_gate_review"
    supervisor.publish(out, final_state, "handoff_hard_stop", summary=str(summary_path),
                       both_arms_passed_handoff=both_passed,
                       pass_fraction={arm: gates[arm]["pass_fraction"] for arm in ARMS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bench", "formal", "all"), default="all")
    parser.add_argument("--pilot", type=Path, help="含 observations/ 与 job.json 的冻结预演根目录")
    parser.add_argument("--baseline", type=Path, help="已冻结 8 Hz 平滑初模基线目录")
    parser.add_argument("--out", type=Path, help="本次独立输出目录")
    parser.add_argument("--bench-summary", type=Path, default=None, help="formal 模式下复用的 bench78 summary.json")
    parser.add_argument("--micro-batch", type=int, default=5)
    parser.add_argument("--checkpoint-segments", type=int, default=BENCH_SEGMENTS)
    parser.add_argument("--bench-batches", type=int, nargs="+", default=list(BENCH_BATCHES))
    parser.add_argument("--depth-taper-start", type=float, default=DEPTH_TAPER["start_m"])
    parser.add_argument("--depth-taper-end", type=float, default=DEPTH_TAPER["end_m"])
    parser.add_argument("--depth-taper-min", type=float, default=DEPTH_TAPER["minimum_multiplier"])
    parser.add_argument("--bench-worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.bench_worker:
        bench_worker(args.bench_worker.resolve())
        return
    if not (args.pilot and args.baseline and args.out):
        parser.error("需给出 --pilot、--baseline 和 --out")

    pilot, baseline, out = args.pilot.resolve(), args.baseline.resolve(), args.out.resolve()
    taper = inversion.validate_depth_taper(dict(
        start_m=args.depth_taper_start,
        end_m=args.depth_taper_end,
        minimum_multiplier=args.depth_taper_min,
    ))
    out.mkdir(parents=True, exist_ok=True)
    try:
        env = verify_inputs(pilot, baseline)
        if args.mode == "bench":
            run_bench78(out, env, depth_taper=taper, batches=tuple(args.bench_batches),
                        segments=args.checkpoint_segments)
        elif args.mode == "formal":
            mb, ckpt, src = supervisor.resolve_throughput(
                None if args.bench_summary is None else args.bench_summary.resolve(),
                args.micro_batch,
                args.checkpoint_segments,
            )
            run_formal_25m(pilot, baseline, out, micro_batch=mb, checkpoint_segments=ckpt,
                           depth_taper=taper, bench_summary_path=src)
        else:
            bench_summary = run_bench78(out, env, depth_taper=taper, batches=tuple(args.bench_batches),
                                        segments=args.checkpoint_segments)
            sel = bench_summary["selected_common"]
            run_formal_25m(pilot, baseline, out, micro_batch=sel["micro_batch"],
                           checkpoint_segments=sel["checkpoint_segments"],
                           depth_taper=taper, bench_summary_path=out / "bench78/summary.json")
    except Exception as exc:
        supervisor.publish(out, "failed", "formal_25m", reason=str(exc))
        raise


if __name__ == "__main__":
    main()
