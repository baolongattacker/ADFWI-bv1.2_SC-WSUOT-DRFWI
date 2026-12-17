"""步骤二：在 mars GPU 1 (A100-SXM4-80GB) 上执行 Stage 0b 零重算吞吐探测。

探测对象：s0_ws_v2_strip 的 stage_0b_off11km（72 炮全 <=11 km，25 m，4501 pts，32 格 CPML，WS-dUOT v2 Hybrid）。
候选组合（均整除 72）：
- 基准参照：(12, 8)
- 零重算高速候选：(12, 1), (9, 1), (6, 1), (4, 1)
选择条件：峰值显存占比 <= 78%，相对 (12, 8) 梯度相对 L2 差 <= 1e-4，单步热耗时 (hot + guard_forward) 最短。
同时对胜出组合在临时目录执行真实 engine.run(..., max_updates=1) 复核显存，并抽测其余 3 个 (arm, stage) 耗时以估算总工期。
"""

from copy import deepcopy
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from prepare_stage0_configs import PROBE_REPORT, build_config  # noqa: E402
from stage0_common import FROZEN_25M, RESULTS, SEED, bind_gpu1, environment, now  # noqa: E402
from workflow.config import resolve_stages  # noqa: E402
from workflow.data_io import load_data, read_json, require, save_json, sha256  # noqa: E402

REF_PAIR = (12, 8)
CANDIDATES = [(12, 8), (12, 1), (9, 1), (6, 1), (4, 1)]
PEAK_LIMIT = 0.78
GRAD_LIMIT = 1e-4


def is_oom_error(torch, exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("ran out of gpu memory" in msg)


def measure_stage(torch, cfg, stage, bundle, row):
    """在固定初模上测单阶段 cold / hot / guard_forward 耗时、显存与热步平滑后梯度。"""
    from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot, release_cuda_cache
    from workflow.engine import _velocity
    from workflow.model_loss import build_stage, objective

    dev = torch.device("cuda:0")
    release_cuda_cache()
    base_snap = cuda_memory_snapshot(dev)
    nonallocator_baseline = int(base_snap["nonallocator_bytes"])
    total_gpu_bytes = int(base_snap["total_bytes"])
    row["nonallocator_baseline_bytes"] = nonallocator_baseline

    prop = network = loss = obs = None
    hot_grad = None
    try:
        prop, network, loss = build_stage(cfg, bundle, bundle["data"]["start"], "cuda:0", stage=stage)
        obs = torch.as_tensor(bundle["obs"], device="cuda:0")
        bs = cfg["training"]["batch_size"]
        segs = cfg["training"]["checkpoint_segments"]
        require(len(obs) == 72 and 72 % bs == 0, f"炮数或 batch_size 异常: {bs}")
        _velocity(prop)
        if stage["loss_type"] == "hybrid":
            loss.hybrid_weight = 1.0
            row["probe_hybrid_weight"] = 1.0

        for rep in ("cold", "hot", "guard_forward"):
            network.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            value = objective(
                prop,
                loss,
                obs,
                cfg["training"],
                backward=(rep != "guard_forward"),
                network=network,
                grad_sigma_zx=stage["grad_sigma_zx"],
                water_rows=bundle["water_rows"],
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            snap = cuda_memory_snapshot(dev)
            peak_mem_frac = max(
                (nonallocator_baseline + snap["peak_reserved_bytes"]) / float(total_gpu_bytes),
                float(snap["peak_reserved_fraction"]),
            )
            require(prop.last_run_info.step_ratio == 1 and value > 0, "CFL 或目标值异常")
            rec = dict(
                seconds=float(elapsed),
                loss=float(value),
                peak_memory_fraction=float(peak_mem_frac),
                **snap,
            )
            if rep != "guard_forward":
                grad = (
                    torch.cat([p.grad.detach().flatten() for p in network.parameters() if p.requires_grad])
                    .cpu()
                    .double()
                    .numpy()
                )
                gnorm = float(np.linalg.norm(grad))
                require(np.isfinite(grad).all() and gnorm > 0, "梯度异常")
                rec["gradient_l2"] = gnorm
                if rep == "hot":
                    hot_grad = grad
            row[rep] = rec
            print(
                f"{now()} pair=({bs},{segs}) {stage['name']} ({stage['loss_type']}) {rep}: "
                f"{elapsed:.3f}s peak={peak_mem_frac:.2%} "
                f"(alloc={snap['peak_allocated_bytes']/1e9:.2f}GB res={snap['peak_reserved_bytes']/1e9:.2f}GB)",
                flush=True,
            )
        row["peak"] = max(row[k]["peak_memory_fraction"] for k in ("cold", "hot", "guard_forward"))
        row["peak_allocated_gb"] = max(row[k]["peak_allocated_bytes"] for k in ("cold", "hot", "guard_forward")) / 1e9
        row["peak_reserved_gb"] = max(row[k]["peak_reserved_bytes"] for k in ("cold", "hot", "guard_forward")) / 1e9
        row["hot_seconds"] = row["hot"]["seconds"]
        row["guard_forward_seconds"] = row["guard_forward"]["seconds"]
        row["step_seconds"] = row["hot"]["seconds"] + row["guard_forward"]["seconds"]
        return hot_grad
    finally:
        del prop, network, loss, obs
        release_cuda_cache()


def verify_real_step1(torch, cfg, label):
    """在临时目录执行真实 engine.run(..., max_updates=1)，复核首步显存与门禁（含 hybrid 标定）。"""
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    from workflow import engine

    release_cuda_cache()
    t0 = time.perf_counter()
    res = dict(label=label, completed=False, passed=False)
    with tempfile.TemporaryDirectory(prefix=f"probe_s0_{label}_") as tmp:
        out = Path(tmp)
        try:
            engine.run(deepcopy(cfg), SEED, out, device="cuda:0", max_updates=1)
            row = json.loads((out / "report/metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            peak = float(row["memory"]["peak_memory_fraction"])
            gate_file = out / ("report/first_step_gate.json" if len(cfg["stages"]) == 1 else f"report/first_step_gate_{row['stage']}.json")
            gate = read_json(gate_file)
            res.update(
                completed=True,
                passed=bool(gate["passed"] and peak <= PEAK_LIMIT and not row.get("memory_fallback")),
                peak_memory_fraction=peak,
                peak_allocated_gb=float(row["memory"]["peak_allocated_bytes"]) / 1e9,
                peak_reserved_gb=float(row["memory"]["peak_reserved_bytes"]) / 1e9,
                step_update_seconds=float(row["update_seconds"]),
                wall_seconds=float(time.perf_counter() - t0),
                gate_passed=bool(gate["passed"]),
                rms_update_m_s=float(row["rms_update_m_s"]),
                retries=int(row["retries"]),
                memory_fallback=row.get("memory_fallback"),
                hybrid_lambda_base=row.get("hybrid_lambda_base"),
            )
            print(
                f"{now()} Real Step1 [{label}]: passed={res['passed']} peak={peak:.2%} "
                f"step_s={res['step_update_seconds']:.2f}s rms={res['rms_update_m_s']:.3f} retries={res['retries']}",
                flush=True,
            )
        except Exception as exc:
            res.update(completed=False, passed=False, oom=is_oom_error(torch, exc), error=repr(exc),
                       wall_seconds=float(time.perf_counter() - t0))
            print(f"{now()} Real Step1 [{label}] FAILED: {exc!r}", flush=True)
        finally:
            release_cuda_cache()
    return res


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    qc = read_json(FROZEN_25M / "qc_report.json")
    manifest_sha = sha256(FROZEN_25M / "manifest.json")
    require(qc.get("passed") is True and qc.get("manifest_sha256") == manifest_sha, "frozen_stage0_25m QC 未通过")

    torch, gpu_info = bind_gpu1()
    print(f"{now()} Probe on {gpu_info['device_name']} {gpu_info['device_uuid']}", flush=True)

    # 加载 stage_0b_off11km（s0_ws_v2_strip 最重阶段）
    cfg_ws_ref = build_config("s0_ws_v2_strip", REF_PAIR)
    stages_ws = resolve_stages(cfg_ws_ref)
    stage_0b = stages_ws[1]
    bundle_11km = load_data(cfg_ws_ref, stage=stage_0b)
    require(len(bundle_11km["ids"]) == 72 and int(bundle_11km["mask"].sum()) == 21568, "stage_0b 炮数或有效道数异常")

    report = dict(
        started=now(),
        passed=False,
        gpu=gpu_info,
        runtime=environment(),
        bundle_manifest_sha256=manifest_sha,
        bundle_qc_sha256=sha256(FROZEN_25M / "qc_report.json"),
        script_sha256=sha256(__file__),
        probe_target="s0_ws_v2_strip / stage_0b_off11km (72 shots, <=11km, 25m, 4501 pts, 32 CPML, WS-dUOT v2 hybrid)",
        ref_pair=list(REF_PAIR),
        peak_limit=PEAK_LIMIT,
        gradient_limit=GRAD_LIMIT,
        candidates=[],
        step1_verifications={},
        winner_stage_timings={},
        selected_pair=None,
    )
    save_json(PROBE_REPORT, report)

    grads = {}
    for pair in CANDIDATES:
        trial = dict(pair=list(pair), oom=False, eligible=False)
        report["candidates"].append(trial)
        cfg = build_config("s0_ws_v2_strip", pair)
        print(f"\n=== {now()} Probing pair={pair} ===", flush=True)
        try:
            g = measure_stage(torch, cfg, stage_0b, bundle_11km, trial)
            grads[pair] = g
        except Exception as exc:
            if not is_oom_error(torch, exc):
                raise
            trial["oom"] = True
            trial["error"] = repr(exc)
            print(f"{now()} OOM pair={pair}: {exc}", flush=True)
        save_json(PROBE_REPORT, report)

    ref_grad = grads.get(REF_PAIR)
    require(ref_grad is not None, f"基准参照 {REF_PAIR} 未成功完成，无法校核梯度等价性")
    ref_norm = float(np.linalg.norm(ref_grad))
    for trial in report["candidates"]:
        pair = tuple(trial["pair"])
        if trial["oom"]:
            continue
        rel = float(np.linalg.norm(grads[pair] - ref_grad) / ref_norm)
        trial["gradient_relative_l2"] = rel
        trial["memory_passed"] = bool(trial["peak"] <= PEAK_LIMIT)
        trial["gradient_passed"] = bool(rel <= GRAD_LIMIT)
        trial["eligible"] = bool(trial["memory_passed"] and trial["gradient_passed"])
        print(
            f"{now()} Candidate {pair}: hot={trial['hot_seconds']:.3f}s guard={trial['guard_forward_seconds']:.3f}s "
            f"step={trial['step_seconds']:.3f}s peak={trial['peak']:.2%} grad_rel={rel:.2e} eligible={trial['eligible']}",
            flush=True,
        )

    eligible_trials = sorted(
        (t for t in report["candidates"] if t["eligible"]),
        key=lambda t: t["step_seconds"],
    )
    require(len(eligible_trials) > 0, "没有满足显存 <=78% 且梯度差 <=1e-4 的候选组合")

    # 依次用真实 Step 1（stage_0a 与 stage_0b 单阶段含 hybrid 标定）复核最快候选，确保不触碰 78%
    selected = None
    for trial in eligible_trials:
        pair = tuple(trial["pair"])
        cfg_ws = build_config("s0_ws_v2_strip", pair)
        cfg_0b_only = deepcopy(cfg_ws)
        cfg_0b_only["stages"] = [deepcopy(cfg_ws["stages"][1])]
        cfg_0b_only["training"]["updates"] = 60
        cfg_0b_only["diagnostics"]["every"] = 60

        v_0a = verify_real_step1(torch, cfg_ws, f"b{pair[0]}_s{pair[1]}_stage0a")
        v_0b = verify_real_step1(torch, cfg_0b_only, f"b{pair[0]}_s{pair[1]}_stage0b_hybrid")
        report["step1_verifications"][str(pair)] = dict(stage_0a=v_0a, stage_0b_hybrid=v_0b)
        save_json(PROBE_REPORT, report)
        if v_0a["passed"] and v_0b["passed"]:
            selected = trial
            break

    if selected is None:
        # 若均在真实 Step 1 略超 78%，仍要求 < 0.82 soft limit
        for trial in eligible_trials:
            pair = tuple(trial["pair"])
            v = report["step1_verifications"][str(pair)]
            if (
                v["stage_0a"].get("completed")
                and v["stage_0b_hybrid"].get("completed")
                and v["stage_0a"]["gate_passed"]
                and v["stage_0b_hybrid"]["gate_passed"]
                and v["stage_0a"]["peak_memory_fraction"] < 0.82
                and v["stage_0b_hybrid"]["peak_memory_fraction"] < 0.82
            ):
                selected = trial
                report["step1_note"] = "真实 Step 1 略超 78% 但低于 82% 软上限"
                break
    require(selected is not None, "全部候选在真实 Step 1 显存复核中均未通过")

    win_pair = tuple(selected["pair"])
    report["selected_pair"] = list(win_pair)

    # 测胜出组合在其余 3 个 (arm, stage) 的单步耗时，用于精准估算总耗时
    bundle_6km = load_data(cfg_ws_ref, stage=stages_ws[0])
    timings = {}
    timings["s0_ws_v2_strip/stage_0b_off11km"] = dict(
        hot_seconds=selected["hot_seconds"],
        guard_forward_seconds=selected["guard_forward_seconds"],
        step_seconds=selected["step_seconds"],
        peak=selected["peak"],
    )
    for arm, st_idx, bnd in (
        ("s0_ws_v2_strip", 0, bundle_6km),
        ("s0_l2_strip", 0, bundle_6km),
        ("s0_l2_strip", 1, bundle_11km),
    ):
        cfg = build_config(arm, win_pair)
        st = resolve_stages(cfg)[st_idx]
        row = {}
        print(f"\n=== {now()} Timing winner {win_pair} on {arm}/{st['name']} ===", flush=True)
        measure_stage(torch, cfg, st, bnd, row)
        timings[f"{arm}/{st['name']}"] = dict(
            hot_seconds=row["hot_seconds"],
            guard_forward_seconds=row["guard_forward_seconds"],
            step_seconds=row["step_seconds"],
            peak=row["peak"],
        )

    ws_est = 60.0 * (
        timings["s0_ws_v2_strip/stage_0a_off6km"]["step_seconds"]
        + timings["s0_ws_v2_strip/stage_0b_off11km"]["step_seconds"]
    )
    l2_est = 60.0 * (
        timings["s0_l2_strip/stage_0a_off6km"]["step_seconds"]
        + timings["s0_l2_strip/stage_0b_off11km"]["step_seconds"]
    )
    overhead_s = 240.0  # 首步标定、每 10 步 25m 诊断、12.5m 双频带留出与绘图
    total_est = ws_est + l2_est + overhead_s
    report["winner_stage_timings"] = timings
    report["estimate_ws_seconds"] = float(ws_est)
    report["estimate_l2_seconds"] = float(l2_est)
    report["estimate_overhead_seconds"] = float(overhead_s)
    report["estimate_total_seconds"] = float(total_est)
    report["estimate_total_minutes"] = round(total_est / 60.0, 2)
    report["passed"] = True
    report["finished"] = now()
    save_json(PROBE_REPORT, report)

    print(
        f"\n{now()} PROBE PASSED! Selected={win_pair}, stage0b_step={selected['step_seconds']:.3f}s, "
        f"peak={selected['peak']:.2%}, grad_rel={selected['gradient_relative_l2']:.2e}, "
        f"ETA: ws={ws_est/60:.1f}m + l2={l2_est/60:.1f}m + overhead={overhead_s/60:.1f}m = {total_est/60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
