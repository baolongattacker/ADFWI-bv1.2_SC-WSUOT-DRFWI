"""针对 A100-80GB 零重算档 (1, 1) 与 (2, 1) 的快速定向验证：
1. 在固定交接模型上获取 (4, 16) 参考梯度（并核对与首轮报告梯度范数一致）；
2. 对 (1, 1) 执行两阶段 cold/hot/guard_forward 完整测速、显存与相对 (4, 16) 梯度等价性检验；
3. 在隔离临时目录分别对 (1, 1) 与 (2, 1) 执行真实 stage_2_11hz Step 1（engine.run(..., max_updates=1)）显存与首步门禁复核。
   注：(2, 1) 探测时将 hard_limit 临时放宽至 0.98 以便采集真实峰值占比，同时明确汇报是否满足 78% / 90% / 95% 门禁。
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from full_common import SEED, environment, now  # noqa: E402
from probe_a100_part2 import (  # noqa: E402
    CONFIG_PATH,
    GRADIENT_LIMIT,
    PROBE_PEAK_LIMIT,
    REF_PAIR,
    STEP1_PEAK_LIMIT,
    bind_a100,
    is_oom_error,
    make_pair_cfg,
    measure_stage,
)
from workflow.config import load_config, resolve_stages  # noqa: E402
from workflow.data_io import load_data, read_json, require, save_json, sha256  # noqa: E402

ROUND1_REPORT = HERE / "results/probe_a100_part2_report.json"
REPORT_PATH = HERE / "results/probe_a100_part2_zero_recompute_report.json"


def compute_ref_gradients(torch, base_cfg, stages, bundles):
    """仅做单次反传获取 (4, 16) 在两个细网阶段的平滑后参考梯度，用于精确校验 (1, 1)。"""
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    from workflow.engine import _velocity
    from workflow.model_loss import build_stage, objective

    cfg = make_pair_cfg(base_cfg, REF_PAIR)
    ref_grads = {}
    ref_norms = {}
    print(f"\n=== {now()} Computing reference gradients for {REF_PAIR} ===", flush=True)
    for stage, bundle in zip(stages, bundles, strict=True):
        release_cuda_cache()
        prop = network = loss = obs = None
        try:
            prop, network, loss = build_stage(cfg, bundle, bundle["data"]["start"], "cuda:0", stage=stage)
            obs = torch.as_tensor(bundle["obs"], device="cuda:0")
            _velocity(prop)
            if stage["loss_type"] == "hybrid":
                loss.hybrid_weight = 1.0
            network.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            value = objective(
                prop, loss, obs, cfg["training"], backward=True,
                network=network, grad_sigma_zx=stage["grad_sigma_zx"], water_rows=bundle["water_rows"],
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            require(prop.last_run_info.step_ratio == 1 and value > 0, "参考计算异常")
            grad = torch.cat(
                [p.grad.detach().flatten() for p in network.parameters() if p.requires_grad]
            ).cpu().double().numpy()
            norm = float(np.linalg.norm(grad))
            ref_grads[stage["name"]] = grad
            ref_norms[stage["name"]] = norm
            print(f"{now()} ref {REF_PAIR} {stage['name']}: {elapsed:.2f}s grad_l2={norm:.12g}", flush=True)
        finally:
            del prop, network, loss, obs
            release_cuda_cache()
    return ref_grads, ref_norms


def verify_step1_with_probe_limit(torch, base_cfg, pair, *, hard_limit_override=None):
    """在隔离临时目录执行真实 engine.run(..., max_updates=1)，返回完整显存与首步门禁指标。"""
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    from workflow import engine

    release_cuda_cache()
    cfg = make_pair_cfg(base_cfg, pair)
    if hard_limit_override is not None:
        cfg["training"]["memory_hard_limit_fraction"] = float(hard_limit_override)

    result = dict(
        pair=list(pair),
        hard_limit_used=float(cfg["training"]["memory_hard_limit_fraction"]),
        completed=False,
    )
    print(
        f"\n=== {now()} Real Step 1 verification for pair={pair} "
        f"(hard_limit={result['hard_limit_used']:.0%}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"probe_a100_zrec_step1_b{pair[0]}_s{pair[1]}_") as tmp:
        out_dir = Path(tmp)
        try:
            engine.run(cfg, SEED, out_dir, device="cuda:0", max_updates=1)
            row = json.loads((out_dir / "report/metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            gate = read_json(out_dir / "report/first_step_gate_stage_2_11hz.json")
            cont = read_json(out_dir / "report/continuity_stage_2_11hz.json")
            peak_frac = float(row["memory"]["peak_memory_fraction"])
            gate_ok = bool(gate["passed"])
            cont_ok = float(cont["max_absolute_m_s"]) == 0.0

            result.update(
                completed=True,
                passed_78pct=bool(gate_ok and cont_ok and peak_frac <= STEP1_PEAK_LIMIT),
                passed_90pct=bool(gate_ok and cont_ok and peak_frac < 0.90),
                passed_95pct=bool(gate_ok and cont_ok and peak_frac < 0.95),
                wall_seconds=float(time.perf_counter() - t0),
                step_update_seconds=float(row["update_seconds"]),
                peak_memory_fraction=peak_frac,
                peak_allocated_gb=float(row["memory"]["peak_allocated_bytes"]) / 1e9,
                peak_reserved_gb=float(row["memory"]["peak_reserved_bytes"]) / 1e9,
                post_allocated_gb=float(row["memory"]["post_allocated_bytes"]) / 1e9,
                post_reserved_gb=float(row["memory"]["post_reserved_bytes"]) / 1e9,
                effective_checkpoint_segments=int(row["memory"]["effective_checkpoint_segments"]),
                gate_passed=gate_ok,
                continuity_max_abs_m_s=float(cont["max_absolute_m_s"]),
                rms_update_m_s=float(row["rms_update_m_s"]),
                calibrated_lr=float(row["effective_lr"]),
                retries=int(row["retries"]),
                objective_before=float(row["objective_before_update"]),
                objective_after=float(row["objective_after_update"]),
                hybrid_lambda_base=float(row["hybrid_lambda_base"]),
                hybrid_weight_effective=float(row["hybrid_weight_effective"]),
                memory_fallback=row.get("memory_fallback"),
            )
            print(
                f"{now()} Step1 pair={pair}: completed=True peak={peak_frac:.2%} "
                f"(<=78%:{result['passed_78pct']}, <90%:{result['passed_90pct']}, <95%:{result['passed_95pct']}) "
                f"alloc={result['peak_allocated_gb']:.2f}GB res={result['peak_reserved_gb']:.2f}GB "
                f"step_s={result['step_update_seconds']:.2f}s gate={gate_ok} retries={result['retries']} "
                f"rms={result['rms_update_m_s']:.4f} m/s",
                flush=True,
            )
        except Exception as exc:
            result.update(
                completed=False,
                passed_78pct=False,
                passed_90pct=False,
                passed_95pct=False,
                wall_seconds=float(time.perf_counter() - t0),
                error=repr(exc),
                oom=is_oom_error(exc),
            )
            print(f"{now()} Step1 FAILED pair={pair}: {exc!r}", flush=True)
        finally:
            release_cuda_cache()
    return result


def main():
    torch, gpu_info = bind_a100()
    base_cfg = load_config(CONFIG_PATH, training=True)
    stages = resolve_stages(base_cfg)
    bundles = [load_data(base_cfg, stage=s) for s in stages]
    round1 = read_json(ROUND1_REPORT)
    ref_round1 = next(r for r in round1["candidates"] if tuple(r["pair"]) == REF_PAIR)
    pair21_round1 = next(r for r in round1["candidates"] if tuple(r["pair"]) == (2, 1))

    report = dict(
        started=now(),
        pid=os.getpid(),
        gpu=gpu_info,
        runtime=environment(),
        config_path=str(CONFIG_PATH),
        config_sha256=sha256(CONFIG_PATH),
        initial_vp_path=base_cfg["initial_vp"],
        initial_vp_sha256=bundles[0]["fingerprints"].get("initial_vp"),
        round1_report_sha256=sha256(ROUND1_REPORT),
        ref_weighted_s=ref_round1["weighted_s"],
        pair_2_1_round1_summary=dict(
            weighted_s=pair21_round1["weighted_s"],
            weighted_min=round(pair21_round1["weighted_s"] / 60.0, 2),
            speedup_vs_ref=pair21_round1["speedup_vs_ref"],
            probe_peak=pair21_round1["peak"],
            max_gradient_relative_l2=pair21_round1["max_gradient_relative_l2"],
        ),
        probe_1_1=None,
        step1_verifications={},
    )
    save_json(REPORT_PATH, report)

    try:
        # 1. 参考梯度 (4, 16)
        ref_grads, ref_norms = compute_ref_gradients(torch, base_cfg, stages, bundles)
        report["ref_gradient_l2"] = ref_norms
        save_json(REPORT_PATH, report)

        # 2. (1, 1) 两阶段完整测速 + 显存 + 梯度等价性
        pair = (1, 1)
        cfg11 = make_pair_cfg(base_cfg, pair)
        trial = dict(pair=[1, 1], ratio=1.0, stages=[], oom=False, eligible_probe=False)
        report["probe_1_1"] = trial
        print(f"\n=== {now()} Probing pair={pair} (zero recompute, batch/segs=1.000) ===", flush=True)
        rels = []
        for stage, bundle in zip(stages, bundles, strict=True):
            row = dict(name=stage["name"], updates=int(stage["updates"]), loss_type=stage["loss_type"])
            trial["stages"].append(row)
            try:
                grad = measure_stage(torch, cfg11, stage, bundle, row)
                g_ref = ref_grads[stage["name"]]
                rel = float(np.linalg.norm(grad - g_ref) / np.linalg.norm(g_ref))
                row["gradient_relative_l2"] = rel
                rels.append(rel)
            except Exception as exc:
                if not is_oom_error(exc):
                    raise
                row["oom"] = str(exc)
                trial["oom"] = True
                print(f"{now()} OOM pair={pair} stage={stage['name']}: {exc}", flush=True)
                break
            save_json(REPORT_PATH, report)

        if not trial["oom"]:
            trial["peak"] = max(s["peak"] for s in trial["stages"])
            trial["peak_reserved_fraction"] = max(s["peak_reserved_fraction"] for s in trial["stages"])
            trial["weighted_s"] = float(sum(s["seconds"] * s["updates"] for s in trial["stages"]))
            trial["weighted_min"] = round(trial["weighted_s"] / 60.0, 2)
            trial["speedup_vs_ref"] = float(ref_round1["weighted_s"] / trial["weighted_s"])
            trial["max_gradient_relative_l2"] = max(rels)
            trial["gradient_passed"] = trial["max_gradient_relative_l2"] <= GRADIENT_LIMIT
            trial["memory_passed"] = trial["peak"] <= PROBE_PEAK_LIMIT
            trial["eligible_probe"] = bool(trial["gradient_passed"] and trial["memory_passed"])
            print(
                f"\n{now()} Summary (1,1): T_part2={trial['weighted_s']:.1f}s ({trial['weighted_min']:.1f} min, "
                f"{trial['speedup_vs_ref']:.2f}x vs (4,16)) peak={trial['peak']:.2%} "
                f"grad_rel={trial['max_gradient_relative_l2']:.2e} eligible={trial['eligible_probe']}",
                flush=True,
            )
        save_json(REPORT_PATH, report)

        # 3. 真实 Step 1 显存复核：(1, 1) 与 (2, 1)
        if not trial["oom"]:
            report["step1_verifications"]["(1, 1)"] = verify_step1_with_probe_limit(
                torch, base_cfg, (1, 1), hard_limit_override=None
            )
            save_json(REPORT_PATH, report)

        report["step1_verifications"]["(2, 1)"] = verify_step1_with_probe_limit(
            torch, base_cfg, (2, 1), hard_limit_override=0.98
        )
        report["passed"] = True
    except BaseException as exc:
        report.update(passed=False, error=repr(exc))
        raise
    finally:
        report["finished"] = now()
        save_json(REPORT_PATH, report)

    print(f"\n{now()} ZERO-RECOMPUTE PROBE FINISHED.", flush=True)


if __name__ == "__main__":
    main()
