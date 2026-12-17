"""在 A100-80GB 上为 part2_12p5m（stage_2_11hz 57 步 + stage_3_15hz 76 步）探测最优 (batch_size, checkpoint_segments)。

特性：
1. 严格关闭 TF32，固定种子 1234，基于真实交接模型 runs/full_ws_v2_11hz/handoff_25m_to_12p5m.npy；
2. 不覆盖任何冻结配置或 controls.json，仅输出 results/probe_a100_part2_report.json；
3. 对基准参考、零重算档、低分段大批量档（及条件扩展 (24,12)）测量 cold/hot/guard_forward 耗时、显存与梯度数值等价性；
4. 对满足梯度（<=1e-4）与常规显存（<=75%）门禁的最优候选，在临时目录执行真实 engine.run(..., max_updates=1) 复核 Step 1 显存（<=78%）。
"""
from copy import deepcopy
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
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
from workflow.config import load_config, resolve_stages  # noqa: E402
from workflow.data_io import load_data, read_json, require, save_json, sha256  # noqa: E402

CONFIG_PATH = HERE / "configs/full_ws_v2_11hz_part2_12p5m.yaml"
REPORT_PATH = HERE / "results/probe_a100_part2_report.json"

REF_PAIR = (4, 16)
BASE_CANDIDATES = [
    (4, 16),   # 基准参考（原 A10 锁定配置）
    (2, 1),    # 零重算档
    (3, 1),    # 零重算档（激进试探）
    (4, 2),    # 低分段 + 大批量档
    (8, 4),    # 低分段 + 大批量档
    (9, 4),    # 低分段 + 大批量档
    (12, 6),   # 低分段 + 大批量档
    (12, 8),   # 低分段 + 大批量档
    (18, 8),   # 低分段 + 大批量档
]
EXTRA_PAIR = (24, 12)

GRADIENT_LIMIT = 1e-4
PROBE_PEAK_LIMIT = 0.75
STEP1_PEAK_LIMIT = 0.78


def bind_a100():
    """绑定指定单张 A100-80GB 并显式关闭 TF32。"""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(version("deepwave") == "0.1.0", f"Deepwave 版本异常: {version('deepwave')}")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            f"期望单卡可见 CUDA，当前 count={torch.cuda.device_count()}")
    dev_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    require("A100" in dev_name, f"期望 A100，当前设备: {dev_name}")
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
            "TF32 未彻底关闭")
    torch.manual_seed(SEED)
    return torch, dict(
        hostname=socket.gethostname(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
        device_name=dev_name,
        device_uuid=str(props.uuid),
        total_memory_bytes=int(props.total_memory),
    )


def make_pair_cfg(base_cfg, pair):
    """基于冻结 part2 配置深拷贝，仅替换 batch_size 与 checkpoint_segments。"""
    cfg = deepcopy(base_cfg)
    cfg["training"]["batch_size"] = int(pair[0])
    cfg["training"]["checkpoint_segments"] = int(pair[1])
    return cfg


def is_oom_error(exc):
    """识别 PyTorch 与 Deepwave 抛出的 CUDA OOM 异常。"""
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("ran out of gpu memory" in msg)


def measure_stage(torch, cfg, stage, bundle, row):
    """在固定交接模型上测单阶段 cold / hot / guard_forward 耗时、显存与热步平滑梯度。"""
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
        require(len(obs) == 72 and 72 % cfg["training"]["batch_size"] == 0, "炮数或 batch_size 异常")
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
            peak_mem_frac = (nonallocator_baseline + snap["peak_reserved_bytes"]) / float(total_gpu_bytes)
            require(prop.last_run_info.step_ratio == 1 and value > 0, "CFL/目标异常")
            rec = dict(
                seconds=float(elapsed),
                loss=float(value),
                peak_memory_fraction=float(peak_mem_frac),
                **snap,
            )
            if rep != "guard_forward":
                grad = torch.cat(
                    [p.grad.detach().flatten() for p in network.parameters() if p.requires_grad]
                ).cpu().double().numpy()
                require(np.isfinite(grad).all() and np.linalg.norm(grad) > 0, "梯度异常")
                rec["gradient_l2"] = float(np.linalg.norm(grad))
                if rep == "hot":
                    hot_grad = grad
            row[rep] = rec
            print(
                f"{now()} pair=({cfg['training']['batch_size']},{cfg['training']['checkpoint_segments']}) "
                f"{stage['name']} {rep}: {elapsed:.3f}s "
                f"peak_mem={peak_mem_frac:.2%} peak_alloc={snap['peak_allocated_bytes']/1e9:.2f}GB "
                f"peak_res={snap['peak_reserved_bytes']/1e9:.2f}GB",
                flush=True,
            )

        row["peak"] = max(row[k]["peak_memory_fraction"] for k in ("cold", "hot", "guard_forward"))
        row["peak_reserved_fraction"] = max(row[k]["peak_reserved_fraction"] for k in ("cold", "hot", "guard_forward"))
        row["peak_allocated_gb"] = max(row[k]["peak_allocated_bytes"] for k in ("cold", "hot", "guard_forward")) / 1e9
        row["peak_reserved_gb"] = max(row[k]["peak_reserved_bytes"] for k in ("cold", "hot", "guard_forward")) / 1e9
        row["seconds"] = float(row["hot"]["seconds"] + row["guard_forward"]["seconds"])
        return hot_grad
    finally:
        del prop, network, loss, obs
        release_cuda_cache()


def probe_pair(torch, base_cfg, stages, bundles, pair, gradients, report):
    """探测单个 (batch_size, checkpoint_segments) 在两个细网阶段的表现。"""
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache

    trial = dict(
        pair=list(pair),
        ratio=round(pair[0] / pair[1], 4),
        stages=[],
        oom=False,
        eligible_probe=False,
    )
    report["candidates"].append(trial)
    cfg = make_pair_cfg(base_cfg, pair)
    print(f"\n=== {now()} Probing pair={pair} (batch/segs={pair[0]/pair[1]:.3f}) ===", flush=True)

    pair_grads = {}
    for stage, bundle in zip(stages, bundles, strict=True):
        release_cuda_cache()
        row = dict(name=stage["name"], updates=int(stage["updates"]), loss_type=stage["loss_type"])
        trial["stages"].append(row)
        try:
            grad = measure_stage(torch, cfg, stage, bundle, row)
            pair_grads[stage["name"]] = grad
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            row["oom"] = str(exc)
            trial["oom"] = True
            print(f"{now()} OOM pair={pair} stage={stage['name']}: {exc}", flush=True)
            release_cuda_cache()
            save_json(REPORT_PATH, report)
            break
        save_json(REPORT_PATH, report)

    if not trial["oom"]:
        gradients[tuple(pair)] = pair_grads
        trial["peak"] = max(s["peak"] for s in trial["stages"])
        trial["peak_reserved_fraction"] = max(s["peak_reserved_fraction"] for s in trial["stages"])
        trial["weighted_s"] = float(sum(s["seconds"] * s["updates"] for s in trial["stages"]))
    save_json(REPORT_PATH, report)
    return trial


def evaluate_candidates(report, gradients, stage_names):
    """按基准 (4,16) 计算梯度误差、提速比与常规门禁（peak <= 75%, grad <= 1e-4）。"""
    ref_grads = gradients.get(REF_PAIR)
    ref_trial = next((r for r in report["candidates"] if tuple(r["pair"]) == REF_PAIR), None)
    require(ref_grads is not None and ref_trial is not None and not ref_trial["oom"],
            "基准参考 (4,16) 探测失败，无法计算梯度等价性")
    ref_weighted = ref_trial["weighted_s"]

    for trial in report["candidates"]:
        if trial["oom"]:
            trial["eligible_probe"] = False
            continue
        pair = tuple(trial["pair"])
        rels = []
        for s_row in trial["stages"]:
            sname = s_row["name"]
            g = gradients[pair][sname]
            g_ref = ref_grads[sname]
            rel = float(np.linalg.norm(g - g_ref) / np.linalg.norm(g_ref))
            s_row["gradient_relative_l2"] = rel
            rels.append(rel)
        trial["max_gradient_relative_l2"] = max(rels)
        trial["gradient_passed"] = trial["max_gradient_relative_l2"] <= GRADIENT_LIMIT
        trial["memory_passed"] = trial["peak"] <= PROBE_PEAK_LIMIT
        trial["eligible_probe"] = bool(trial["gradient_passed"] and trial["memory_passed"])
        trial["speedup_vs_ref"] = float(ref_weighted / trial["weighted_s"])
    save_json(REPORT_PATH, report)


def verify_real_step1(torch, base_cfg, pair):
    """在隔离临时目录运行真实 engine.run(..., max_updates=1)，复核 stage_2_11hz Step 1 显存与首步门禁。"""
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    from workflow import engine

    release_cuda_cache()
    cfg = make_pair_cfg(base_cfg, pair)
    result = dict(pair=list(pair), passed=False)
    print(f"\n=== {now()} Real Step 1 verification for pair={pair} ===", flush=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"probe_a100_step1_b{pair[0]}_s{pair[1]}_") as tmp:
        out_dir = Path(tmp)
        try:
            engine.run(cfg, SEED, out_dir, device="cuda:0", max_updates=1)
            metrics_path = out_dir / "report/metrics.jsonl"
            gate_path = out_dir / "report/first_step_gate_stage_2_11hz.json"
            cont_path = out_dir / "report/continuity_stage_2_11hz.json"
            mem_events_path = out_dir / "report/memory_events.jsonl"

            row = json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[-1])
            gate = read_json(gate_path)
            cont = read_json(cont_path)
            peak_frac = float(row["memory"]["peak_memory_fraction"])
            gate_ok = bool(gate["passed"])
            cont_ok = float(cont["max_absolute_m_s"]) == 0.0
            mem_ok = peak_frac <= STEP1_PEAK_LIMIT
            has_mem_events = mem_events_path.is_file() and bool(mem_events_path.read_text(encoding="utf-8").strip())

            result.update(
                passed=bool(gate_ok and cont_ok and mem_ok and not row.get("memory_fallback")),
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
                has_memory_events=has_mem_events,
            )
            print(
                f"{now()} Step1 pair={pair}: passed={result['passed']} "
                f"peak={peak_frac:.2%} (limit {STEP1_PEAK_LIMIT:.0%}) "
                f"step_s={result['step_update_seconds']:.2f}s "
                f"gate={gate_ok} retries={result['retries']} "
                f"rms={result['rms_update_m_s']:.4f} m/s",
                flush=True,
            )
        except Exception as exc:
            result.update(
                passed=False,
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
    require(len(stages) == 2 and stages[0]["name"] == "stage_2_11hz" and stages[1]["name"] == "stage_3_15hz",
            "part2_12p5m 阶段定义与预期不符")
    bundles = [load_data(base_cfg, stage=s) for s in stages]

    report = dict(
        passed=False,
        started=now(),
        pid=os.getpid(),
        gpu=gpu_info,
        runtime=environment(),
        config_path=str(CONFIG_PATH),
        config_sha256=sha256(CONFIG_PATH),
        initial_vp_path=base_cfg["initial_vp"],
        initial_vp_sha256=bundles[0]["fingerprints"].get("initial_vp"),
        script_sha256=sha256(__file__),
        limits=dict(
            gradient_relative_l2=GRADIENT_LIMIT,
            probe_peak_fraction=PROBE_PEAK_LIMIT,
            step1_peak_fraction=STEP1_PEAK_LIMIT,
        ),
        stages=[dict(name=s["name"], updates=int(s["updates"]), loss_type=s["loss_type"]) for s in stages],
        candidates=[],
        step1_verifications=[],
        selected=None,
    )
    save_json(REPORT_PATH, report)

    gradients = {}
    stage_names = [s["name"] for s in stages]
    try:
        for pair in BASE_CANDIDATES:
            probe_pair(torch, base_cfg, stages, bundles, pair, gradients, report)

        # 条件扩展：若 (18,8) 显存宽松且仍随 batch_size 提速，顺带测 (24,12)
        by_pair = {tuple(r["pair"]): r for r in report["candidates"]}
        r18 = by_pair.get((18, 8))
        prev_fast = [by_pair[p]["weighted_s"] for p in ((12, 6), (12, 8)) if p in by_pair and not by_pair[p]["oom"]]
        if r18 and not r18["oom"] and r18["peak"] <= 0.72 and (not prev_fast or r18["weighted_s"] < min(prev_fast)):
            print(
                f"\n{now()} (18,8) 显存宽松 ({r18['peak']:.2%}) 且仍有提速，追加探测 {EXTRA_PAIR}",
                flush=True,
            )
            probe_pair(torch, base_cfg, stages, bundles, EXTRA_PAIR, gradients, report)

        evaluate_candidates(report, gradients, stage_names)

        eligible = sorted(
            [r for r in report["candidates"] if r["eligible_probe"]],
            key=lambda r: r["weighted_s"],
        )
        report["ranked_eligible"] = [
            dict(
                pair=r["pair"],
                weighted_s=r["weighted_s"],
                weighted_min=round(r["weighted_s"] / 60.0, 2),
                speedup_vs_ref=r["speedup_vs_ref"],
                peak=r["peak"],
                max_gradient_relative_l2=r["max_gradient_relative_l2"],
            )
            for r in eligible
        ]
        save_json(REPORT_PATH, report)

        print("\n=== Probe Ranking (eligible: peak<=75%, grad<=1e-4) ===", flush=True)
        for idx, item in enumerate(report["ranked_eligible"], 1):
            print(
                f"#{idx} pair={tuple(item['pair'])} T_part2={item['weighted_s']:.1f}s "
                f"({item['weighted_min']:.1f} min, {item['speedup_vs_ref']:.2f}x vs (4,16)) "
                f"peak={item['peak']:.2%} grad_rel={item['max_gradient_relative_l2']:.2e}",
                flush=True,
            )

        # 对 Top-1（若未通过则顺延 Top-2/Top-3；若 Top-2 与 Top-1 耗时接近 <=5% 也一并复核）做真实 Step 1 显存复核
        selected = None
        for idx, cand in enumerate(eligible):
            pair = tuple(cand["pair"])
            v = verify_real_step1(torch, base_cfg, pair)
            report["step1_verifications"].append(v)
            save_json(REPORT_PATH, report)
            if v["passed"] and selected is None:
                selected = pair
                # 若次优候选耗时与最优差距 <= 5%，额外复核次优以便对比显存安全余量
                if idx + 1 < len(eligible):
                    nxt = eligible[idx + 1]
                    if nxt["weighted_s"] <= cand["weighted_s"] * 1.05:
                        v2 = verify_real_step1(torch, base_cfg, tuple(nxt["pair"]))
                        report["step1_verifications"].append(v2)
                        save_json(REPORT_PATH, report)
                break

        require(selected is not None, "没有任何候选同时通过常规探测与真实 Step 1 显存门禁")
        sel_trial = next(r for r in report["candidates"] if tuple(r["pair"]) == selected)
        sel_step1 = next(v for v in report["step1_verifications"] if tuple(v["pair"]) == selected)
        report.update(
            passed=True,
            selected=list(selected),
            selected_weighted_s=sel_trial["weighted_s"],
            selected_weighted_min=round(sel_trial["weighted_s"] / 60.0, 2),
            selected_speedup_vs_ref=sel_trial["speedup_vs_ref"],
            selected_probe_peak=sel_trial["peak"],
            selected_step1_peak=sel_step1["peak_memory_fraction"],
            selected_max_gradient_relative_l2=sel_trial["max_gradient_relative_l2"],
        )
    except BaseException as exc:
        report.update(passed=False, error=repr(exc))
        raise
    finally:
        report["finished"] = now()
        save_json(REPORT_PATH, report)

    print(
        f"\n{now()} DONE! Selected={tuple(report['selected'])} "
        f"T_part2={report['selected_weighted_s']:.1f}s ({report['selected_weighted_min']:.1f} min, "
        f"{report['selected_speedup_vs_ref']:.2f}x vs (4,16)) "
        f"probe_peak={report['selected_probe_peak']:.2%} "
        f"step1_peak={report['selected_step1_peak']:.2%} "
        f"grad_rel={report['selected_max_gradient_relative_l2']:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
