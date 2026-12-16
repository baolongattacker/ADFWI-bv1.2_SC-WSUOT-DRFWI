"""双后端统一反演工作流引擎。

支持：
- ADFWI / Deepwave 双后端与 grid / smooth_grid / deep_cnn 统一主循环；
- 多阶段升频接力与同阶段/跨阶段无损 --resume（阶段交接自动重置优化器并重标定首步）；
- 物理步长首步标定与事务式完整护栏回滚（网络权重、优化器、调度器及梯度，不修改 _step_guard.py）；
- CUDA 显存双口径治理（每步 reset_peak_memory_stats、allocated/reserved 记录、
  阶段与留出评估前后 release_cuda_cache、70% 应急分段降级日志与 75% 硬上限门禁）。
"""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import shutil
from time import perf_counter

import numpy as np
import torch

from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot, release_cuda_cache
from marmousi_working_window_common import rms_fp64

from ._step_guard import PhysicalStepGuard, StepRejected
from .config import resolve_backend, resolve_stages
from .data_io import (
    DT,
    atomic_checkpoint,
    backend_fingerprint,
    checked_vp,
    load_data,
    read_checkpoint,
    save_json,
    save_npz,
    sha256,
)
from .evaluate import evaluate, holdout_fields, paper_model_metrics, region_masks, regional_metrics, rel_l2_fp64
from .model_loss import (
    backward_hybrid_start,
    build_stage,
    calibrate_hybrid,
    hybrid_gradient_metrics,
    hybrid_multiplier,
    hybrid_physical_gradients,
    objective,
    resolve_ws_params,
)


def _is_cuda_device(device):
    return torch.cuda.is_available() and torch.device(device).type == "cuda"


def _identity(path):
    """记录启动器、入口、公共模块和依赖树的启动时指纹（无启动器清单时降级记录运行环境）。"""
    manifest_path = Path(path) / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return dict(
            git_sha=manifest.get("git_sha"),
            source_sha256=manifest.get("workflow_source_sha256"),
            tracked_python_patch_sha256=manifest.get("tracked_python_patch_sha256"),
            torch=str(torch.__version__),
            device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
    return dict(
        git_sha=None,
        source_sha256=None,
        tracked_python_patch_sha256=None,
        torch=str(torch.__version__),
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )


def _recipe(cfg, bundle, seed, out):
    tr = {key: value for key, value in cfg["training"].items() if key != "updates"}
    recipe = dict(
        dataset=cfg["dataset"],
        backend=resolve_backend(cfg),
        backend_fingerprint=backend_fingerprint(cfg),
        band_hz=cfg.get("band_hz"),
        pml=cfg["pml"],
        training=tr,
        training_shots=bundle["ids"].tolist(),
        holdout_shots=bundle["holdout_ids"].tolist(),
        fingerprints=bundle["fingerprints"],
        seed=seed,
        environment=_identity(out),
    )
    if cfg["dataset"] == "custom_acoustic":
        # 阻止未使用启动器的旧检查点在预处理、WS 和步长语义改变后静默续跑。
        recipe["policy_version"] = 2
    if "preprocessing" in cfg:
        recipe["preprocessing"] = cfg["preprocessing"]
    if "stages" in cfg:
        recipe["stages"] = [
            {k: v for k, v in stage.items()}
            for stage in resolve_stages(cfg)
        ]
    return recipe


def stage_cursor(completed, stages):
    """从全局已接受步数确定下一阶段号与阶段内已完成步数；全部完成返回 (len(stages), 0)。"""
    remaining = int(completed)
    if remaining < 0:
        raise ValueError(f"已完成步数不能为负：{completed}")
    for idx, stage in enumerate(stages):
        steps = int(stage["updates"])
        if remaining < steps:
            return idx, remaining
        remaining -= steps
    if remaining:
        raise ValueError(f"checkpoint 步数 ({completed}) 超过全部阶段计划总步数")
    return len(stages), 0


def _legacy_resume(state, cfg, bundle, recipe):
    """识别带原始配方及输入指纹的 N2 SmoothGrid 同频检查点。"""
    archived = state.get("recipe", {})
    original = archived.get("original_recipe", {})
    tr = cfg["training"]
    if cfg["dataset"] != "marmousi_221x601":
        raise ValueError("25 m 同频续跑需要新工作流格式的完整检查点")
    rms = rms_fp64(np.transpose(bundle["obs"] * bundle["taper"], (0, 2, 1))[bundle["mask"]])
    kind = "l2" if tr["loss_type"] == "l2_squared" else "ws_duot"
    facts = dict(arm=kind, method="smooth_grid", band_hz=cfg["band_hz"],
                 seed=recipe["seed"], batch_size=tr["batch_size"], checkpoints=tr["checkpoint_segments"],
                 pml_cells=cfg["pml"]["cells"], grid_sigma_cells=4, adam_eps=tr["adam_eps"], lr=tr["lr"],
                 sediment_mean_centered_before_clipping=True, training_shots=recipe["training_shots"],
                 holdout_shots=recipe["holdout_shots"], torch=recipe["environment"]["torch"],
                 visible_gpu=recipe["environment"]["device"], reference_pressure_rms=rms,
                 l2_scale=rms ** -2 if kind == "l2" else 1.)
    if (tr["parameterization"] != "smooth_grid"
            or not tr["center_sediment"] or tr["decay_every"] != 1 or tr["decay"] != 1
            or archived.get("mode") != "grid" or archived.get("end_update") != state.get("update")
            or archived.get("input_fingerprints") != bundle["fingerprints"]
            or any(original.get(key) != value for key, value in facts.items())):
        raise ValueError("历史续跑配方不匹配。当前接入带完整 N2 配方的 SmoothGrid 检查点")


def _load_start(cfg, bundle, recipe, resume, relay):
    initial = bundle["data"]["start"]
    if resume is None and relay is None:
        return initial, None, None, {}
    source = Path(resume if resume is not None else relay)
    digest = sha256(source)
    state = read_checkpoint(source)
    if sha256(source) != digest:
        raise ValueError("检查点在读取过程中发生变化")
    vp = checked_vp(state, bundle)
    parent = state.get("recipe", {})
    if state.get("format") == 1:
        keys = ("dataset", "training_shots", "holdout_shots")
        if (any(parent.get(key) != recipe.get(key) for key in keys)
                or parent.get("fingerprints", {}).get("manifest.json")
                != recipe.get("fingerprints", {}).get("manifest.json")):
            raise ValueError("检查点的网格、观测来源或冻结炮集与当前配置不同")
        if "backend" in parent and "backend" in recipe and parent["backend"] != recipe["backend"]:
            raise ValueError(
                f"检查点后端 ({parent['backend']!r}) 与当前配置后端 ({recipe['backend']!r}) 不一致"
            )
    provenance = {"source_checkpoint": str(source.resolve()), "source_sha256": digest,
                  "source_update": state.get("update")}
    if relay is not None:
        first = recipe["stages"][0] if "stages" in recipe else cfg["training"]
        if not first.get("first_step_rms_targets_m_s"):
            raise ValueError("接力须明确设置首步实际 ΔVp RMS 回溯目标")
        if state.get("format") == 1:
            origin = parent["stages"][state["stage_index"]] if "stages" in parent else parent["training"]
            target = recipe["stages"][0] if "stages" in recipe else recipe["training"]
            if (origin.get("band_hz", parent.get("band_hz")), origin["loss_type"]) == (
                    target.get("band_hz", recipe.get("band_hz")), target["loss_type"]):
                raise ValueError("同频同目标请使用 --resume")
        return vp, None, vp, provenance
    if state.get("format") == 1:
        if parent != recipe:
            raise ValueError("续跑只允许修改阶段目标步数及评测配置")
        initial = state["initial_vp"].numpy()
    else:
        _legacy_resume(state, cfg, bundle, recipe)
    return initial, state, vp, provenance


def _velocity(prop):
    """从传播模型读取 Vp（m/s），在每次试探后重新计算参数化。"""
    with torch.no_grad():
        prop.model.forward()
        return prop.model.vp.detach().clone()


def _gradients(network):
    rows = {}
    for name, value in network.named_parameters():
        if not value.requires_grad:
            continue
        if value.grad is None or not bool(torch.isfinite(value.grad).all()):
            raise ValueError(f"梯度缺失或非有限：{name}")
        rows[name] = float(value.grad.detach().double().norm())
    return rows


def _make_optimizer_and_scheduler(network, stage, tr):
    betas = tuple(tr.get("betas", (0.9, 0.999)))
    optimizer = torch.optim.Adam(
        [p for p in network.parameters() if p.requires_grad],
        lr=float(stage["lr"]),
        eps=float(stage["adam_eps"]),
        betas=betas,
    )
    sched_type = stage.get("scheduler_type", "step_lr")
    if sched_type == "cosine":
        steps = max(1, int(stage["updates"]))
        floor = float(stage.get("eta_min_fraction", 0.5))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: floor + (1.0 - floor) * (1.0 + math.cos(math.pi * min(step, steps) / steps)) / 2.0,
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(stage["decay_every"]),
            gamma=float(stage["decay"]),
        )
    return optimizer, scheduler


def _make_guard(cfg, bundle, device):
    tr = cfg["training"]
    if not tr.get("subsequent_guard") and not tr.get("guard_config"):
        return None
    x, z, _ = bundle["coords"]
    mask = torch.as_tensor(bundle["sediment"], device=device)
    regions = {
        name: torch.as_tensor(value, device=device)
        for name, value in region_masks(x, z, bundle["sediment"]).items()
        if bool(value.any())
    }
    gcfg = dict(tr.get("guard_config", {}))
    max_loss_multiple = float(gcfg.pop("max_loss_multiple", 1.25))
    requested_max_rms = gcfg.pop("max_rms", 15.0)
    # _step_guard.py 为只读文件且构造器限制 max_rms <= 20，采用与 V4-DW 一致的后置赋值方式。
    guard = PhysicalStepGuard(mask, regions, bundle["bounds"], max_rms=min(20.0, float(requested_max_rms)), **gcfg)
    guard.max_rms = float(requested_max_rms)
    guard.max_loss_multiple = max_loss_multiple
    return guard


def adam_rms_candidate(optimizer, restore, velocity, previous, mask, target, initial_lr):
    """试探空 Adam 的同一方向，返回使沉积层 ΔVp RMS (m/s) 接近目标的真实候选。"""
    lr, lower, upper = initial_lr, None, None
    trials = []
    for _ in range(18):
        restore()
        optimizer.param_groups[0]["lr"] = lr
        optimizer.step()
        delta = (velocity() - previous)[mask].double()
        rms = float(delta.square().mean().sqrt())
        if not np.isfinite(rms):
            raise ValueError("首步 ΔVp RMS 非有限")
        trials.append(dict(lr=lr, rms_m_s=rms))
        if abs(rms / target - 1.) <= .02:
            break
        if rms < target:
            lower = lr
        else:
            upper = lr
        lr = float(np.sqrt(lower * upper) if lower is not None and upper is not None
                   else lr * np.clip(target / max(rms, 1.e-12), .2, 30.))
    best = min(trials, key=lambda row: abs(row["rms_m_s"] - target))
    restore()
    optimizer.param_groups[0]["lr"] = best["lr"]
    optimizer.step()
    return velocity(), best, trials


def _first_step(network, optimizer, scheduler, velocity, cost, mask, previous, before, targets, out,
                *, guard=None, gate_filename="first_step_gate.json"):
    """按实际沉积层 ΔVp RMS 标定空 Adam（适用于 grid / smooth_grid / deep_cnn），严格降低失配。"""
    if not math.isfinite(before) or before <= 0. or optimizer.state or scheduler.last_epoch != 0:
        raise ValueError("首步标定要求正目标和空优化器")
    parameters = [p for p in network.parameters() if p.requires_grad]
    if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters):
        raise ValueError("首步标定缺少有限梯度")
    weights = deepcopy(network.state_dict())
    adam = deepcopy(optimizer.state_dict())
    schedule = deepcopy(scheduler.state_dict())
    gradients = [p.grad.detach().clone() for p in parameters]
    attempts = []
    accepted = False

    def restore():
        network.load_state_dict(weights)
        optimizer.load_state_dict(deepcopy(adam))
        scheduler.load_state_dict(deepcopy(schedule))
        for p, g in zip(parameters, gradients):
            p.grad = g.clone()

    try:
        for target in targets:
            candidate, best, trials = adam_rms_candidate(
                optimizer, restore, velocity, previous, mask, target, adam["param_groups"][0]["lr"])
            rate = best["lr"]
            optimizer.param_groups[0].update(lr=rate, initial_lr=rate)
            scheduler.base_lrs = [rate]
            scheduler._last_lr = [rate]
            physical = guard.inspect(previous, candidate) if guard is not None else None
            valid = physical is None or not physical["reasons"]
            after = cost() if valid and abs(best["rms_m_s"] / target - 1.) <= .05 else None
            accepted = after is not None and math.isfinite(after) and after < before
            attempts.append(dict(target_rms_m_s=target, **best, calibration=trials, physical_guard=physical,
                                 loss_before=before, loss_after=after, accepted=accepted))
            save_json(Path(out) / gate_filename, dict(passed=accepted, attempts=attempts))
            if accepted:
                scheduler.step()
                return candidate, dict(
                    target_rms_m_s=float(target),
                    calibrated_lr=float(rate),
                    measured_rms_m_s=float(best["rms_m_s"]),
                    loss_before=float(before),
                    loss_after=float(after),
                    retries=len(attempts) - 1,
                )
    except BaseException:
        restore()
        velocity()
        raise
    finally:
        if not accepted:
            restore()
            velocity()
    raise RuntimeError("未通过首步物理步长及严格失配下降门槛")


@torch.no_grad()
def guarded_step(guard, network, optimizer, scheduler, previous, velocity, *, evaluate, current_loss):
    """对只读 PhysicalStepGuard.step 封装外层事务快照，任何拒步或异常均完整回滚所有状态。"""
    parameters = [p for p in network.parameters() if p.requires_grad]
    weights = deepcopy(network.state_dict())
    adam = deepcopy(optimizer.state_dict())
    schedule = deepcopy(scheduler.state_dict())
    grads = [p.grad.detach().clone() if p.grad is not None else None for p in parameters]

    def rollback():
        network.load_state_dict(weights)
        optimizer.load_state_dict(deepcopy(adam))
        scheduler.load_state_dict(deepcopy(schedule))
        for p, g in zip(parameters, grads):
            p.grad = None if g is None else g.clone()
        velocity()

    if not math.isfinite(current_loss) or current_loss <= 0:
        raise ValueError("损失保护需要正且有限的当前目标")
    if any(g is None or not bool(torch.isfinite(g).all()) for g in grads):
        raise ValueError("物理步长保护需要有限梯度")
    # 沿用冻结保护器的物理判据。每次试探从同一快照出发，按配置比较原始目标。
    limit = current_loss * getattr(guard, "max_loss_multiple", 1.25)
    attempts = []
    try:
        for retry in range(guard.max_retries + 1):
            if retry:
                rollback()
                factor = guard.backoff ** retry
                for group in optimizer.param_groups:
                    group["lr"] *= factor
                scheduler.base_lrs = [lr * factor for lr in schedule["base_lrs"]]
                scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
            rates = [group["lr"] for group in optimizer.param_groups]
            optimizer.step()
            candidate = velocity()
            row = guard.inspect(previous, candidate)
            row.update(retry=retry, lr=rates, objective_limit=limit)
            if not row["reasons"] and evaluate is not None:
                loss = float(evaluate())
                row["objective_candidate"] = loss if math.isfinite(loss) else None
                if not math.isfinite(loss) or loss >= limit:
                    row["reasons"].append("objective")
            attempts.append(row)
            if not row["reasons"]:
                scheduler.step()
                return candidate.detach().clone(), attempts
        raise StepRejected(attempts)
    except BaseException:
        rollback()
        raise


def _write_metrics(path, history):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as log:
        for row in history:
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")


def _restore_diagnostics(source, out, history):
    """同配方续跑时复制已接受步的诊断和已校验梯度快照，缺失数据不插值。"""
    previous = Path(source).resolve().parent.parent
    path = previous / "report/diagnostic_history.jsonl"
    if path.is_file():
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            step = row["update"]
            if 0 <= step <= len(history):
                if row["stage_step"] and (step == 0 or history[step - 1]["stage"] != row["stage"]):
                    raise ValueError("续跑诊断与检查点阶段不符")
                rows.append(row)
        _write_metrics(out / "report/diagnostic_history.jsonl", rows)
    snapshot = previous / "artifacts/gradient_snapshot.npz"
    hashes = [row["gradient_snapshot_sha256"] for row in history if "gradient_snapshot_sha256" in row]
    if hashes and snapshot.is_file():
        if sha256(snapshot) != hashes[-1]:
            raise ValueError("续跑梯度快照指纹不匹配")
        shutil.copyfile(snapshot, out / "artifacts/gradient_snapshot.npz")


def _extract_loss_diagnostics(loss):
    if hasattr(loss, "components") and loss.components:
        info = dict(components=list(loss.components))
        if hasattr(loss, "sinkhorn") and loss.sinkhorn:
            info["sinkhorn"] = list(loss.sinkhorn)
        return info
    return list(loss.sinkhorn if hasattr(loss, "sinkhorn") else getattr(loss, "residuals", []))


def run(cfg, seed, out, *, resume=None, relay=None, device="cuda:0", max_updates=None, diagnostic_every=None):
    """在独占目录执行单阶段或多阶段反演，逐步保存物理模型、完整状态与显存遥测。"""
    if seed != 1234:
        raise ValueError("接入的冻结配方和参数化种子是 1234")
    out = Path(out)
    (out / "report").mkdir(parents=True, exist_ok=True)
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    if not (out / "config.yaml").exists():
        with (out / "config.yaml").open("x", encoding="utf-8") as config_file:
            json.dump(cfg, config_file, ensure_ascii=False, indent=2)
            config_file.write("\n")
    diagnostics = cfg.get("diagnostics", {})
    if diagnostic_every is None:
        diagnostic_every = diagnostics.get("every")
    if diagnostic_every is not None and (type(diagnostic_every) is not int or diagnostic_every < 1):
        raise ValueError("diagnostic_every 须为正整数")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    tr = cfg["training"]
    stages = resolve_stages(cfg)
    total_updates = sum(int(s["updates"]) for s in stages)
    target_updates = total_updates if max_updates is None else int(max_updates)
    if not 1 <= target_updates <= total_updates:
        raise ValueError(f"max_updates ({target_updates}) 必须位于 [1, {total_updates}]")

    is_cuda = _is_cuda_device(device)
    dev_obj = torch.device(device)
    nonallocator_baseline = 0
    total_gpu_bytes = 0
    if is_cuda:
        release_cuda_cache()
        base_snap = cuda_memory_snapshot(dev_obj)
        nonallocator_baseline = int(base_snap["nonallocator_bytes"])
        total_gpu_bytes = int(base_snap["total_bytes"])

    soft_limit = float(tr.get("memory_soft_limit_fraction", 0.70))
    hard_limit = float(tr.get("memory_hard_limit_fraction", 0.75))
    allow_fallback = bool(tr.get("allow_segment_fallback", True))

    # 加载首阶段归档用于构造 recipe 与检查点校验
    first_stage = stages[0]
    first_bundle = load_data(cfg, stage=first_stage if "stages" in cfg else None)
    controls = os.environ.get("ADFWI_ABLATION_CONTROLS")
    if controls:
        # 等待派发期间输入可能改变，使用实际冻结副本和已读入的观测再次核对。
        audit = json.loads(Path(controls).read_text(encoding="utf-8"))
        job = next((job for job in audit["jobs"] if Path(job["out"]) == out.resolve()), None)
        if (job is None or seed != job["seed"] or resume or relay
                or sha256(out / "config.yaml") != audit["configs"][job["config"]]
                or first_bundle["fingerprints"] != audit["inputs"]):
            raise ValueError("派发后消融配置、种子或输入发生变化")
    recipe = _recipe(cfg, first_bundle, seed, out)
    start_initial, saved, expected_vp, provenance = _load_start(cfg, first_bundle, recipe, resume, relay)

    global_completed = 0
    history = []
    calibrations = {}
    hybrid_bases = {}
    run_initial = start_initial
    if saved is not None:
        global_completed = int(saved["update"])
        if not 0 < global_completed < target_updates:
            raise ValueError(
                f"续跑检查点步数 ({global_completed}) 必须小于本次目标步数 ({target_updates})"
            )
        history = list(saved.get("history", []))
        if saved.get("format") == 1 and cfg["dataset"] == "custom_acoustic":
            _restore_diagnostics(resume, out, history)
        calibrations = dict(saved.get("calibrations", {}))
        hybrid_bases = dict(saved.get("hybrid_lambda_bases", {}))
        if "run_initial_vp" in saved:
            run_initial = saved["run_initial_vp"].numpy()
        elif "stages" in cfg:
            run_initial = first_bundle["data"]["start"]
        if saved.get("format") == 1:
            if "torch_rng" in saved and saved["torch_rng"] is not None:
                torch.set_rng_state(saved["torch_rng"])
            if is_cuda and "cuda_rng" in saved and saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"], dev_obj)

    start_stage_idx, start_local_done = stage_cursor(global_completed, stages)
    current_vp = (expected_vp if expected_vp is not None else start_initial).copy()

    save_json(
        out / "artifacts/recipe.json",
        dict(
            recipe=recipe,
            start_update=global_completed,
            end_update=target_updates,
            total_planned_updates=total_updates,
            optimizer_reset=(relay is not None) or (saved is not None and start_local_done == 0),
            **provenance,
        ),
    )

    last_bundle = first_bundle
    last_stage = first_stage
    vp = current_vp.copy()

    for stage_idx in range(start_stage_idx, len(stages)):
        if global_completed >= target_updates:
            break
        stage = stages[stage_idx]
        local_done = start_local_done if stage_idx == start_stage_idx else 0
        resuming_mid_stage = (saved is not None and stage_idx == start_stage_idx and local_done > 0)

        if stage_idx > start_stage_idx and is_cuda:
            release_cuda_cache()

        bundle = first_bundle if (stage_idx == 0 and "stages" not in cfg) else load_data(cfg, stage=stage)
        if cfg["dataset"] == "custom_acoustic" and bundle["fingerprints"]["manifest.json"] != recipe["fingerprints"]["manifest.json"]:
            raise ValueError("阶段切换时冻结观测清单已变化")
        stage_initial = start_initial.copy() if resuming_mid_stage else current_vp.copy()
        prop, network, loss = build_stage(cfg, bundle, stage_initial, device, stage=stage)
        optimizer, scheduler = _make_optimizer_and_scheduler(network, stage, tr)

        if resuming_mid_stage:
            network.load_state_dict(saved["network"])
            optimizer.load_state_dict(saved["adam"])
            scheduler.load_state_dict(saved["scheduler"])
            expected_step = local_done
            if (scheduler.last_epoch != expected_step
                    or scheduler.get_last_lr() != [group["lr"] for group in optimizer.param_groups]
                    or len(optimizer.state) != sum(p.requires_grad for p in network.parameters())
                    or any(int(st["step"]) != expected_step
                           or not all(torch.isfinite(st[key]).all() for key in ("exp_avg", "exp_avg_sq"))
                           for st in optimizer.state.values())):
                raise ValueError("续跑检查点的计数、Adam 动量或调度器状态不一致")

        previous = _velocity(prop)
        expected_here = current_vp if (stage_idx > start_stage_idx or expected_vp is not None) else stage_initial
        difference = float(np.max(np.abs(previous.cpu().numpy() - expected_here)))
        continuity_file = "report/continuity.json" if len(stages) == 1 else f"report/continuity_{stage['name']}.json"
        save_json(out / continuity_file, dict(stage=stage["name"], max_absolute_m_s=difference, **provenance))
        if len(stages) > 1 and stage_idx == start_stage_idx:
            save_json(out / "report/continuity.json", dict(stage=stage["name"], max_absolute_m_s=difference, **provenance))
        if difference != 0.0:
            raise ValueError(f"阶段 {stage['name']} Vp 交接不连续：{difference} m/s")

        if stage["loss_type"] == "ws_l2" or (
                stage["loss_type"] in ("ws_duot", "hybrid") and cfg["dataset"] == "custom_acoustic"):
            params = resolve_ws_params(bundle.get("dt_s", DT), len(bundle["pulse"]), stage["band_hz"], stage["ws_config"])
            save_json(out / "report" / f"ws_params_{stage['name']}.json", params)
        obs = torch.as_tensor(bundle["obs"], device=device)
        mask = torch.as_tensor(bundle["sediment"], device=device)
        guard = _make_guard(cfg, bundle, device)
        water_rows = int(bundle.get("water_rows", 0))
        nt_stage = int(len(bundle["pulse"]))
        max_segments = max(1, nt_stage // 2)
        effective_segments = int(tr["checkpoint_segments"])
        truth = torch.as_tensor(bundle["data"]["truth"], device=device)
        x, z, _ = bundle["coords"]
        total_rms = history[-1].get("cumulative_update_rms_m_s", 0.) if history else 0.
        run_start = torch.as_tensor(run_initial, device=device)
        if diagnostic_every:
            holdout_ref, predict_holdout = holdout_fields(cfg, bundle, device, stage=stage)
            if not resuming_mid_stage:
                _append_jsonl(out / "report/diagnostic_history.jsonl", dict(
                    update=global_completed, stage=stage["name"], stage_step=0,
                    holdout_relative_l2=rel_l2_fp64(predict_holdout(stage_initial), holdout_ref),
                    model_error=paper_model_metrics(stage_initial, bundle["data"]["truth"], x, z, bundle["sediment"]),
                ))
        is_hybrid = stage["loss_type"] == "hybrid"
        auto_hybrid = stage.get("hybrid_calibration") is not None
        lambda_base = hybrid_bases.get(stage["name"]) if auto_hybrid else stage["hybrid_weight"]
        if auto_hybrid and resuming_mid_stage and (
                lambda_base is None or not math.isfinite(lambda_base) or lambda_base <= 0):
            raise ValueError("Hybrid 续跑缺少锁定的 lambda_0")

        def cost(backward=False, *, segs=None):
            return objective(
                prop,
                loss,
                obs,
                tr,
                backward=backward,
                checkpoint_segments=effective_segments if segs is None else segs,
                grad_sigma_zx=stage.get("grad_sigma_zx"),
                water_rows=water_rows,
                network=network,
                gradient_vp=gradient_vp if backward else None,
            )

        completed_in_stage = local_done
        for stage_step in range(local_done + 1, int(stage["updates"]) + 1):
            if global_completed >= target_updates:
                break
            step_start = perf_counter()
            global_step = global_completed + 1
            memory_fallback_event = None
            hybrid_row = {}

            if is_cuda:
                torch.cuda.reset_peak_memory_stats(dev_obj)
            nominal_lr = optimizer.param_groups[0]["lr"]

            # 前向 + 反传（若 OOM 且允许应急分段降级，记录日志并加倍分段后重试）
            while True:
                optimizer.zero_grad(set_to_none=True)
                gradient_vp = torch.zeros_like(previous) if diagnostics.get("gradient_step") == global_step else None
                try:
                    if auto_hybrid and stage_step == 1:
                        lambda_base, terms, physical = calibrate_hybrid(
                            cfg, bundle, stage, previous, loss, obs, mask, device, effective_segments)
                        before = backward_hybrid_start(
                            prop, loss, stage, network, water_rows, lambda_base, terms, physical)
                        if gradient_vp is not None:
                            gradient_vp.copy_(physical[0] + loss.hybrid_weight * physical[1])
                        hybrid_bases[stage["name"]] = lambda_base
                        hybrid_row["hybrid_step0"] = hybrid_gradient_metrics(physical, mask, lambda_base)
                        del physical
                    else:
                        if is_hybrid:
                            loss.hybrid_weight = lambda_base * hybrid_multiplier(stage, stage_step)
                        if is_hybrid and stage_step == 1:
                            _, physical = hybrid_physical_gradients(
                                cfg, bundle, stage, previous, loss, obs, device, effective_segments)
                            hybrid_row["hybrid_step0"] = hybrid_gradient_metrics(physical, mask, lambda_base)
                            del physical
                        before = cost(backward=True)
                        if is_hybrid:
                            terms = [sum(row[key] for row in loss.components) for key in ("j_ws", "j_l2")]
                    break
                except torch.cuda.OutOfMemoryError:
                    if not (is_cuda and allow_fallback and effective_segments < max_segments):
                        raise
                    old_segs = effective_segments
                    effective_segments = min(max_segments, max(2, effective_segments * 2))
                    optimizer.zero_grad(set_to_none=True)
                    release_cuda_cache()
                    torch.cuda.reset_peak_memory_stats(dev_obj)
                    memory_fallback_event = dict(
                        update=global_step,
                        stage=stage["name"],
                        trigger="cuda_oom",
                        old_segments=old_segs,
                        new_segments=effective_segments,
                    )
                    _append_jsonl(out / "report/memory_events.jsonl", memory_fallback_event)
                    print(
                        f"[MEM FALLBACK] step={global_step} stage={stage['name']} OOM: "
                        f"checkpoint_segments {old_segs} -> {effective_segments}",
                        flush=True,
                    )

            gradients = _gradients(network)
            misfit_diagnostics = _extract_loss_diagnostics(loss)
            if is_hybrid:
                hybrid_row.update(hybrid_lambda_base=lambda_base,
                                  hybrid_schedule_multiplier=hybrid_multiplier(stage, stage_step),
                                  hybrid_weight_effective=loss.hybrid_weight, loss_ws=terms[0],
                                  loss_l2_peak_weighted=loss.hybrid_weight * terms[1])
            attempts = []
            if stage_step == 1 and stage.get("first_step_rms_targets_m_s"):
                gate_name = "first_step_gate.json" if len(stages) == 1 else f"first_step_gate_{stage['name']}.json"
                candidate, cal_info = _first_step(
                    network,
                    optimizer,
                    scheduler,
                    lambda: _velocity(prop),
                    cost,
                    mask,
                    previous,
                    before,
                    stage["first_step_rms_targets_m_s"],
                    out / "report",
                    guard=guard, gate_filename=gate_name,
                )
                calibrations[stage["name"]] = cal_info
            elif guard is not None and tr.get("subsequent_guard"):
                try:
                    candidate, attempts = guarded_step(
                        guard,
                        network,
                        optimizer,
                        scheduler,
                        previous,
                        lambda: _velocity(prop),
                        evaluate=cost,
                        current_loss=before,
                    )
                except Exception as error:
                    if hasattr(error, "attempts"):
                        save_json(
                            out / "report/rejected_step.json",
                            dict(update=global_step, stage=stage["name"], stage_step=stage_step,
                                 attempts=error.attempts),
                        )
                    raise
            else:
                optimizer.step()
                scheduler.step()
                candidate = _velocity(prop)

            vp = checked_vp({"vp": candidate.cpu()}, bundle)
            if is_hybrid and stage_step == stage["updates"]:
                _, physical = hybrid_physical_gradients(
                    cfg, bundle, stage, candidate, loss, obs, device, effective_segments)
                hybrid_row["hybrid_final"] = hybrid_gradient_metrics(physical, mask, loss.hybrid_weight)
                del physical
            mem_info = None
            if is_cuda:
                snap = cuda_memory_snapshot(dev_obj)
                peak_fraction = (nonallocator_baseline + snap["peak_reserved_bytes"]) / float(total_gpu_bytes)
                mem_info = dict(
                    peak_allocated_bytes=int(snap["peak_allocated_bytes"]),
                    peak_reserved_bytes=int(snap["peak_reserved_bytes"]),
                    post_allocated_bytes=int(snap["allocated_bytes"]),
                    post_reserved_bytes=int(snap["reserved_bytes"]),
                    peak_memory_fraction=float(peak_fraction),
                    effective_checkpoint_segments=int(effective_segments),
                )
                if peak_fraction >= hard_limit:
                    _append_jsonl(
                        out / "report/memory_events.jsonl",
                        dict(update=global_step, stage=stage["name"], trigger="hard_limit_exceeded", **mem_info),
                    )
                    raise RuntimeError(
                        f"峰值显存占比 {peak_fraction:.1%} 超过硬上限 {hard_limit:.0%}"
                    )
                if allow_fallback and peak_fraction >= soft_limit and effective_segments < max_segments:
                    old_segs = effective_segments
                    effective_segments = min(max_segments, max(2, effective_segments * 2))
                    memory_fallback_event = dict(
                        update=global_step,
                        stage=stage["name"],
                        trigger="soft_limit_70pct",
                        peak_memory_fraction=float(peak_fraction),
                        soft_limit=soft_limit,
                        old_segments=old_segs,
                        new_segments=effective_segments,
                    )
                    _append_jsonl(out / "report/memory_events.jsonl", memory_fallback_event)
                    print(
                        f"[MEM FALLBACK] step={global_step} stage={stage['name']} "
                        f"peak={peak_fraction:.1%} >= {soft_limit:.0%}: "
                        f"checkpoint_segments {old_segs} -> {effective_segments}",
                        flush=True,
                    )

            step_delta = (candidate - previous)[mask].double()
            truth_delta = (truth - previous)[mask].double()
            cosine_denominator = float(step_delta.norm() * truth_delta.norm())
            step_rms = float(step_delta.square().mean().sqrt())
            total_rms += step_rms
            water_delta = (candidate - previous)[~mask]
            row = dict(
                update=global_step,
                stage=stage["name"],
                stage_step=stage_step,
                objective_before_update=before,
                update_seconds=perf_counter() - step_start,
                gradient_l2=gradients,
                rms_update_m_s=step_rms,
                water_max_delta_m_s=float(water_delta.abs().max()) if water_delta.numel() else 0.,
                direction_cosine=float(torch.dot(step_delta, truth_delta)) / cosine_denominator
                if cosine_denominator else None,
                cumulative_update_rms_m_s=total_rms,
                net_displacement_rms_m_s=float((candidate - run_start)[mask].double().square().mean().sqrt()),
                nominal_lr=nominal_lr,
                effective_lr=(calibrations[stage["name"]]["calibrated_lr"]
                              if stage_step == 1 and stage.get("first_step_rms_targets_m_s")
                              else attempts[-1]["lr"][0] if attempts else nominal_lr),
                model_error=regional_metrics(cfg, bundle, vp, stage_initial),
                objective_diagnostics=misfit_diagnostics,
                guard_attempts=attempts,
                retries=(cal_info["retries"]
                         if stage_step == 1 and stage.get("first_step_rms_targets_m_s")
                         else max(0, len(attempts) - 1)),
                memory=mem_info,
                memory_fallback=memory_fallback_event,
                **hybrid_row,
            )
            if stage_step == 1 and stage.get("first_step_rms_targets_m_s"):
                row["objective_after_update"] = cal_info["loss_after"]
            elif attempts:
                row["objective_after_update"] = attempts[-1]["objective_candidate"]
            if gradient_vp is not None:
                if not bool(torch.isfinite(gradient_vp).all()):
                    raise ValueError("物理梯度快照非有限")
                snapshot = out / "artifacts/gradient_snapshot.npz"
                save_npz(snapshot, gradient_vp=gradient_vp.cpu().numpy(), step=global_step,
                         vp_before=previous.cpu().numpy(), vp_after=vp, gradient_unit="objective/(m/s)")
                row["gradient_snapshot_sha256"] = sha256(snapshot)
            history.append(row)
            global_completed = global_step

            ckpt_payload = dict(
                format=1,
                recipe=recipe,
                vp=candidate.cpu(),
                rho=torch.as_tensor(bundle["data"]["rho"]),
                initial_vp=torch.as_tensor(stage_initial),
                run_initial_vp=torch.as_tensor(run_initial),
                network=network.state_dict(),
                adam=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                history=history,
                calibrations=calibrations,
                hybrid_lambda_bases=hybrid_bases,
                update=global_completed,
                stage_index=stage_idx,
                stage_name=stage["name"],
                stage_completed=stage_step,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(dev_obj) if is_cuda else None,
            )
            atomic_checkpoint(out / "artifacts/checkpoint.pt", **ckpt_payload)
            _write_metrics(out / "report/metrics.jsonl", history)
            if diagnostic_every and (stage_step % diagnostic_every == 0 or global_step == target_updates):
                accepted_loss = row["objective_after_update"] if "objective_after_update" in row else cost()
                _append_jsonl(out / "report/diagnostic_history.jsonl", dict(
                    row, objective_after_update=accepted_loss, band_hz=stage["band_hz"],
                    holdout_relative_l2=rel_l2_fp64(predict_holdout(vp), holdout_ref),
                    model_error=paper_model_metrics(vp, bundle["data"]["truth"], x, z, bundle["sediment"]),
                ))
            print(
                f"{global_completed}/{target_updates} [{stage['name']} {stage_step}/{stage['updates']}] "
                f"objective={before:.12g} ΔVp RMS={row['rms_update_m_s']:.6g} m/s",
                flush=True,
            )
            previous = candidate
            current_vp = vp.copy()
            completed_in_stage = stage_step

        if len(stages) > 1 and completed_in_stage == int(stage["updates"]):
            save_npz(
                out / "artifacts/stage_models" / f"{stage['name']}.npz",
                vp=current_vp,
                rho=bundle["data"]["rho"],
                x=bundle["coords"][0],
                z=bundle["coords"][1],
            )
        last_bundle = bundle
        last_stage = stage
        del prop, network, optimizer, scheduler, obs, loss
        if diagnostic_every:
            del holdout_ref, predict_holdout
        if is_cuda:
            release_cuda_cache()

    save_npz(
        out / "artifacts/final_model.npz",
        vp=vp,
        rho=last_bundle["data"]["rho"],
        x=last_bundle["coords"][0],
        z=last_bundle["coords"][1],
    )
    if is_cuda:
        release_cuda_cache()
    evaluate(cfg, last_bundle, out / "report", vp, device, initial=run_initial, stage=last_stage)
    if is_cuda:
        release_cuda_cache()
