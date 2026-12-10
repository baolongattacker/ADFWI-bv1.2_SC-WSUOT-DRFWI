"""单卡工作流。续跑恢复完整状态，切频或切目标仅继承物理 Vp。"""

import json
import os
import random
from copy import deepcopy

import numpy as np
import torch

from .data_io import atomic_checkpoint, checked_vp, load_data, read_checkpoint, save_json, save_npz, sha256
from .evaluate import evaluate, region_masks, regional_metrics
from ._step_guard import PhysicalStepGuard
from marmousi_working_window_common import rms_fp64
from .model_loss import build_stage, objective


def _identity(path):
    """记录启动器、入口、公共模块和依赖树的启动时指纹。"""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return dict(git_sha=manifest["git_sha"], source_sha256=manifest["workflow_source_sha256"],
                tracked_python_patch_sha256=manifest["tracked_python_patch_sha256"],
                torch=str(torch.__version__), device=os.environ.get("CUDA_VISIBLE_DEVICES"))


def _recipe(cfg, bundle, seed, out):
    tr = {key: value for key, value in cfg["training"].items() if key != "updates"}
    return dict(dataset=cfg["dataset"], band_hz=cfg["band_hz"], pml=cfg["pml"], training=tr,
                training_shots=bundle["ids"].tolist(), holdout_shots=bundle["holdout_ids"].tolist(),
                fingerprints=bundle["fingerprints"], seed=seed, environment=_identity(out))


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
    source = resume if resume is not None else relay
    digest = sha256(source)
    state = read_checkpoint(source)
    if sha256(source) != digest:
        raise ValueError("检查点在读取过程中发生变化")
    vp = checked_vp(state, bundle)
    parent = state.get("recipe", {})
    if state.get("format") == 1:
        keys = ("dataset", "training_shots", "holdout_shots")
        if (any(parent[key] != recipe[key] for key in keys)
                or parent["fingerprints"]["manifest.json"] != recipe["fingerprints"]["manifest.json"]):
            raise ValueError("检查点的网格、观测来源或冻结炮集与当前配置不同")
    provenance = {"source_checkpoint": str(source.resolve()), "source_sha256": digest,
                  "source_update": state.get("update")}
    if relay is not None:
        if not cfg["training"].get("first_step_rms_targets_m_s"):
            raise ValueError("接力须明确设置首步实际 ΔVp RMS 回溯目标")
        if state.get("format") == 1 and (parent["band_hz"], parent["training"]["loss_type"]) == (
                recipe["band_hz"], recipe["training"]["loss_type"]):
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
        if value.grad is None or not bool(torch.isfinite(value.grad).all()):
            raise ValueError(f"梯度缺失或非有限：{name}")
        rows[name] = float(value.grad.detach().double().norm())
    return rows


def _first_step(network, optimizer, scheduler, velocity, cost, mask, previous, before, targets, out):
    """按实际沉积层 ΔVp RMS 标定空 Adam，每个目标都须严格降低同一训练失配。"""
    if before <= 0. or optimizer.state or scheduler.last_epoch != 0:
        raise ValueError("首步标定要求正目标和空优化器")
    weights = deepcopy(network.state_dict())
    adam, schedule = deepcopy(optimizer.state_dict()), deepcopy(scheduler.state_dict())
    attempts = []
    accepted = False

    def restore():
        network.load_state_dict(weights)
        optimizer.load_state_dict(deepcopy(adam))
        scheduler.load_state_dict(deepcopy(schedule))

    try:
        for target in targets:
            lr, lower, upper = adam["param_groups"][0]["lr"], None, None
            trials = []
            for _ in range(14):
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
            rate = best["lr"]
            optimizer.param_groups[0].update(lr=rate, initial_lr=rate)
            scheduler.base_lrs = [rate]
            scheduler._last_lr = [rate]
            optimizer.step()
            candidate = velocity()
            after = cost() if abs(best["rms_m_s"] / target - 1.) <= .05 else None
            accepted = after is not None and after < before
            attempts.append(dict(target_rms_m_s=target, **best, calibration=trials,
                                 loss_before=before, loss_after=after, accepted=accepted))
            save_json(out / "first_step_gate.json", dict(passed=accepted, attempts=attempts))
            if accepted:
                scheduler.step()
                return candidate
    finally:
        if not accepted:
            restore()
    raise RuntimeError("未通过首步物理步长及严格失配下降门槛")


def _write_metrics(path, history):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as log:
        for row in history:
            log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def run(cfg, seed, out, *, resume=None, relay=None, device="cuda:0"):
    """在独占目录执行一个阶段，逐步保存物理模型及完整求解状态。"""
    if seed != 1234:
        raise ValueError("接入的冻结配方和参数化种子是 1234")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr = cfg["training"]
    bundle = load_data(cfg)
    recipe = _recipe(cfg, bundle, seed, out)
    initial, saved, expected, provenance = _load_start(cfg, bundle, recipe, resume, relay)
    prop, network, loss = build_stage(cfg, bundle, initial, device)
    optimizer = torch.optim.Adam(network.parameters(), lr=tr["lr"], eps=tr["adam_eps"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=tr["decay_every"], gamma=tr["decay"])
    step, history = 0, []
    if saved is not None:
        network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["adam"])
        scheduler.load_state_dict(saved["scheduler"])
        step = saved["update"]
        if (type(step) is not int or not 0 < step < tr["updates"] or scheduler.last_epoch != step
                or scheduler.get_last_lr() != [group["lr"] for group in optimizer.param_groups]
                or len(optimizer.state) != len(list(network.parameters()))
                or any(int(state["step"]) != step or
                       not all(torch.isfinite(state[key]).all() for key in ("exp_avg", "exp_avg_sq"))
                       for state in optimizer.state.values())):
            raise ValueError("续跑检查点的计数、Adam 动量或目标步数不一致")
        history = saved.get("history", [])
        if saved.get("format") == 1:
            torch.set_rng_state(saved["torch_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    previous = _velocity(prop)
    expected = initial if expected is None else expected
    difference = float(np.max(np.abs(previous.cpu().numpy() - expected)))
    save_json(out / "report/continuity.json", dict(max_absolute_m_s=difference, **provenance))
    if difference != 0.:
        raise ValueError(f"Vp 交接不连续：{difference} m/s")
    save_json(out / "artifacts/recipe.json", dict(recipe=recipe, start_update=step, end_update=tr["updates"],
                                                optimizer_reset=relay is not None, **provenance))
    obs = torch.as_tensor(bundle["obs"], device=device)
    mask = torch.as_tensor(bundle["sediment"], device=device)
    guard = None
    if tr.get("subsequent_guard"):
        x, z, _ = bundle["coords"]
        regions = {name: torch.as_tensor(value, device=device) for name, value in region_masks(x, z, bundle["sediment"]).items()}
        guard = PhysicalStepGuard(mask, regions, bundle["bounds"])

    def cost(backward=False):
        return objective(prop, loss, obs, tr, backward=backward)

    for update in range(step + 1, tr["updates"] + 1):
        optimizer.zero_grad(set_to_none=True)
        before = cost(backward=True)
        gradients = _gradients(network)
        misfit_diagnostics = list(loss.sinkhorn if hasattr(loss, "sinkhorn") else loss.residuals)
        attempts = []
        if update == 1 and tr.get("first_step_rms_targets_m_s"):
            candidate = _first_step(network, optimizer, scheduler, lambda: _velocity(prop), cost, mask, previous,
                                    before, tr["first_step_rms_targets_m_s"], out / "report")
        elif guard is not None:
            try:
                candidate, attempts = guard.step(network, optimizer, scheduler, previous, lambda: _velocity(prop),
                                                 evaluate=cost, current_loss=before)
            except Exception as error:
                if hasattr(error, "attempts"):
                    save_json(out / "report/rejected_step.json", dict(update=update, attempts=error.attempts))
                raise
        else:
            optimizer.step()
            scheduler.step()
            candidate = _velocity(prop)
        vp = checked_vp({"vp": candidate.cpu()}, bundle)
        row = dict(update=update, objective_before_update=before, gradient_l2=gradients,
                   rms_update_m_s=float((candidate - previous)[mask].double().square().mean().sqrt()),
                   model_error=regional_metrics(cfg, bundle, vp, initial),
                   objective_diagnostics=misfit_diagnostics, guard_attempts=attempts)
        history.append(row)
        atomic_checkpoint(out / "artifacts/checkpoint.pt", format=1, recipe=recipe, vp=candidate.cpu(),
                          rho=torch.as_tensor(bundle["data"]["rho"]), initial_vp=torch.as_tensor(initial),
                          network=network.state_dict(), adam=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                          history=history, update=update, torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state(device))
        _write_metrics(out / "report/metrics.jsonl", history)
        print(f"{update}/{tr['updates']} objective={before:.12g} ΔVp RMS={row['rms_update_m_s']:.6g} m/s", flush=True)
        previous = candidate
    save_npz(out / "artifacts/final_model.npz", vp=vp, rho=bundle["data"]["rho"], x=bundle["coords"][0], z=bundle["coords"][1])
    del prop, obs, loss
    torch.cuda.empty_cache()
    evaluate(cfg, bundle, out / "report", vp, device, initial=initial)
