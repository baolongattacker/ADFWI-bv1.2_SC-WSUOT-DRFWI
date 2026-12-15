"""S0 GPU numerical acceptance checks on frozen 221x601 V4-DW data.

Covers:
1. Deepwave forward & scattered pressure consistency vs V4-DW common.py, plus raw vs preprocessed obs equivalence.
2. WS-dUOT parameter resolution (auto-calibration, single-field override, explicit V2 frequencies, V2 GPU grad).
3. L2, WS-dUOT, Hybrid objective & physical gradient + finite-difference directional derivatives (Grid & DeepCNN).
4. Physical gradient hook capture parity (Grid vs DeepCNN) & water-layer freeze.
5. Step-1 guard rejection rollback & subsequent guarded_step max_loss_multiple/physical rollback on GPU.
"""

from copy import deepcopy
from importlib import metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[5]
DRFWI = REPO / "examples/DR-FWI"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(DRFWI))

from ADFWI.fwi.misfit import Misfit_WS_dUOT
from workflow.config import load_config, resolve_stages
from workflow.data_io import load_data, save_json, sha256
from workflow.engine import (
    StepRejected,
    _first_step,
    _make_guard,
    _make_optimizer_and_scheduler,
    _velocity,
    calibrate_hybrid,
    guarded_step,
    hybrid_gradient_metrics,
)
from workflow.model_loss import (
    StageLoss,
    _build_ws_misfit,
    build_stage,
    hybrid_physical_gradients,
    objective,
    pressure,
    resolve_ws_params,
)


def load_v4_common():
    path = DRFWI / "a100_multiscale_v4_dw/common.py"
    spec = importlib.util.spec_from_file_location("v4_dw_common_s0", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect_fingerprints():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True).splitlines()
    tracked_files = [
        "examples/DR-FWI/workflow/config.py",
        "examples/DR-FWI/workflow/data_io.py",
        "examples/DR-FWI/workflow/model_loss.py",
        "examples/DR-FWI/workflow/engine.py",
        "examples/DR-FWI/workflow/evaluate.py",
        "examples/DR-FWI/workflow/_comparison.py",
        "examples/DR-FWI/workflow/_step_guard.py",
        "examples/DR-FWI/workflow/data_prepare.py",
        "examples/DR-FWI/workflow/experiment_checks.py",
        "examples/DR-FWI/cli/eval_run.py",
        "examples/DR-FWI/cli/run_batch.py",
        "examples/DR-FWI/cli/run_stage.py",
        "examples/DR-FWI/cli/prepare_ablation.py",
        "examples/DR-FWI/evaluation/workflow_adapter.py",
        "examples/DR-FWI/evaluation/evaluate_workflow.py",
        "examples/DR-FWI/configs/ablation/marmousi_six.yaml",
    ]
    code_hashes = {f: sha256(REPO / f) for f in tracked_files if (REPO / f).is_file()}
    pkgs = {}
    for name in ("torch", "numpy", "scipy", "deepwave", "geomloss", "matplotlib"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    return dict(
        git_head=head,
        git_status_count=len(dirty),
        python=sys.version,
        packages=pkgs,
        cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0),
        gpu_total_mib=round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,
        code_sha256=code_hashes,
    )


def check_forward_and_preprocessing(device):
    c = load_v4_common()
    cfg = load_config(DRFWI / "configs/marmousi_12p5m_dw/grid_stage1_l2_peak.yaml", training=True)
    stage = resolve_stages(cfg)[0]
    bundle = load_data(cfg, stage=stage)
    models = c.read_npz(c.FROZEN / "models_and_geometry.npz")
    start = bundle["data"]["start"]

    # 1a. Forward pressure consistency vs V4-DW common.py on 4 shots
    shot_subset = np.array([0, 7, 15, 23], dtype=np.int64)
    with torch.no_grad():
        baseline = c.make_operator(models, start, bundle["pulse"], 20, device)
        p_ref = c.pressure(baseline, shot_subset, 4)
        del baseline
        torch.cuda.empty_cache()

        prop, _, _ = build_stage(cfg, bundle, start, device, stage=stage)
        p_new = c.pressure(prop, shot_subset, 4)
        del prop
        torch.cuda.empty_cache()

    fwd_max_abs = float(np.max(np.abs(p_new - p_ref)))
    # Scattered pressure consistency
    direct_sub = bundle["direct"][shot_subset]
    taper = bundle["taper"]
    scat_ref = (p_ref - direct_sub) * taper
    scat_new = (p_new - direct_sub) * taper
    scat_max_abs = float(np.max(np.abs(scat_new - scat_ref)))

    # 1b. Raw vs preprocessed obs equivalence on GPU across l2_peak, ws_duot, hybrid
    # Synthesize a raw obs by perturbing p_new slightly so loss > 0
    syn_t = torch.as_tensor(p_new, device=device, dtype=torch.float32)
    raw_obs = (p_new * 1.05 + 0.01 * direct_sub).astype(np.float32)
    proc_obs = ((raw_obs - direct_sub) * taper).astype(np.float32)
    mask_sub = np.ones((len(shot_subset), p_new.shape[2]), dtype=bool)

    raw_vs_proc = {}
    for ltype in ("l2_peak", "ws_duot", "hybrid"):
        kw = dict(
            dt_s=bundle["dt_s"],
            nt=len(bundle["pulse"]),
            band=stage["band_hz"],
            taper=taper,
            mask=mask_sub,
            device=device,
            direct_all=direct_sub,
            subtract_direct=True,
            hybrid_weight=0.25 if ltype == "hybrid" else None,
        )
        loss_raw = StageLoss(ltype, obs_all=raw_obs, obs_preprocessed=False, **kw)
        loss_proc = StageLoss(ltype, obs_all=proc_obs, obs_preprocessed=True, **kw)

        s1 = syn_t.clone().detach().requires_grad_(True)
        v_raw = loss_raw.forward(s1, torch.as_tensor(raw_obs, device=device), np.arange(len(shot_subset)))
        v_raw.backward()
        g_raw = s1.grad.detach().clone()

        s2 = syn_t.clone().detach().requires_grad_(True)
        v_proc = loss_proc.forward(s2, torch.as_tensor(proc_obs, device=device), np.arange(len(shot_subset)))
        v_proc.backward()
        g_proc = s2.grad.detach().clone()

        raw_vs_proc[ltype] = dict(
            loss_raw=float(v_raw.detach()),
            loss_proc=float(v_proc.detach()),
            loss_abs_diff=abs(float(v_raw.detach()) - float(v_proc.detach())),
            grad_max_abs_diff=float((g_raw - g_proc).abs().max()),
        )

    return dict(
        passed=(
            fwd_max_abs == 0.0
            and scat_max_abs == 0.0
            and all(r["loss_abs_diff"] <= 1e-6 and r["grad_max_abs_diff"] <= 1e-6 for r in raw_vs_proc.values())
        ),
        forward_max_abs_diff=fwd_max_abs,
        scattered_max_abs_diff=scat_max_abs,
        raw_vs_preprocessed=raw_vs_proc,
        data_fingerprints=bundle["fingerprints"],
    )


def check_ws_parameters(device):
    # 2a. Default [2.5, 8.5] Hz on 5501@1ms
    p_default = resolve_ws_params(0.001, 5501, [2.5, 8.5], None)
    ws_default = _build_ws_misfit(0.001, 5501, [2.5, 8.5], torch.ones(1, 1, dtype=torch.bool, device=device), None)

    # 2b. Single-field override checks (only named field should change)
    override_checks = {}
    for key, val in (("rho", 0.04), ("epsilon", 0.00844835), ("J", 6), ("time_bin", 38)):
        p_mod = resolve_ws_params(0.001, 5501, [2.5, 8.5], {key: val})
        changed_keys = [k for k in p_default if p_mod[k] != p_default[k]]
        ws_mod = _build_ws_misfit(0.001, 5501, [2.5, 8.5], torch.ones(1, 1, dtype=torch.bool, device=device), {key: val})
        override_checks[key] = dict(
            changed_keys=changed_keys,
            attr_value=getattr(ws_mod, key),
            exact_only_target=(changed_keys == [key] and getattr(ws_mod, key) == val),
        )

    # 2c. Explicit frequencies [3.5, 5.5, 7.5] (V2) without rounding, pre_trace_normalize=True default
    p_explicit = resolve_ws_params(0.002, 2751, [2.5, 8.5], {"frequencies": [3.5, 5.5, 7.5]})
    # 2d. Full V2 parameter set on GPU
    v2_cfg = json.loads((DRFWI / "a100_misfit_v2_20261211_002002/config.json").read_text())
    v2_ws_cfg = dict(
        frequencies=v2_cfg["ws_duot"]["frequencies"],
        J=v2_cfg["ws_duot"]["J"],
        epsilon=v2_cfg["ws_duot"]["epsilon"],
        rho=v2_cfg["arms"]["ws_rho040"]["rho"],
        time_bin=v2_cfg["effective"]["time_bin"],
        pre_trace_normalize=v2_cfg["ws_duot"]["pre_trace_normalize"],
        chunk_size=v2_cfg["ws_duot"]["chunk_size"],
        amplitude_floor=v2_cfg["ws_duot"]["amplitude_floor"],
        mass_floor=v2_cfg["ws_duot"]["mass_floor"],
        max_iter=v2_cfg["ws_duot"]["max_iter"],
        tolerance=v2_cfg["ws_duot"]["tolerance"],
    )
    p_v2 = resolve_ws_params(0.002, 2751, [2.5, 8.5], v2_ws_cfg)
    ws_v2 = _build_ws_misfit(0.002, 2751, [2.5, 8.5], torch.ones(2, 8, dtype=torch.bool, device=device), v2_ws_cfg)
    # Run V2 WS-dUOT forward+backward on synthetic shifted Ricker traces on GPU
    t = torch.arange(2751, device=device, dtype=torch.float32) * 0.002
    f0 = 6.0
    def ricker(t0):
        u = np.pi * f0 * (t - t0)
        return (1.0 - 2.0 * u * u) * torch.exp(-u * u)
    obs_syn = ricker(0.8)[None, :, None].expand(2, 2751, 8).contiguous()
    pred_syn = ricker(0.84)[None, :, None].expand(2, 2751, 8).clone().requires_grad_(True)
    v2_val = ws_v2.forward(pred_syn, obs_syn)
    v2_val.backward()
    v2_grad_norm = float(pred_syn.grad.norm())

    passed = (
        p_default["frequencies"] == (4.4, 6.4, 8.0)
        and p_default["pre_trace_normalize"] is True
        and p_default["trace_normalize"] is False
        and all(v["exact_only_target"] for v in override_checks.values())
        and p_explicit["frequencies"] == (3.5, 5.5, 7.5)
        and p_explicit["pre_trace_normalize"] is True
        and np.isfinite(float(v2_val.detach()))
        and float(v2_val.detach()) > 0.0
        and np.isfinite(v2_grad_norm)
        and v2_grad_norm > 0.0
        and ws_default.frequencies == p_default["frequencies"]
        and ws_default.epsilon == p_default["epsilon"]
        and ws_default.rho == p_default["rho"]
        and ws_default.J == p_default["J"]
        and ws_default.time_bin == p_default["time_bin"]
    )
    return dict(
        passed=passed,
        default_8p5_params={k: (list(v) if isinstance(v, tuple) else v) for k, v in p_default.items()},
        single_override_checks=override_checks,
        explicit_v2_freq_calibrated={k: (list(v) if isinstance(v, tuple) else v) for k, v in p_explicit.items()},
        v2_full_params={k: (list(v) if isinstance(v, tuple) else v) for k, v in p_v2.items()},
        v2_gpu_shifted_ricker_loss=float(v2_val.detach()),
        v2_gpu_shifted_ricker_grad_norm=v2_grad_norm,
    )


def _fd_check_vp(cfg, bundle, stage, start, device, loss_type, hybrid_weight=None, n_shots=2):
    """Directional finite-difference check of physical gradient dJ/dVp on 221x601 GPU."""
    # Slice bundle to n_shots for fast, exact FD verification
    sub = deepcopy(bundle)
    sub["obs"] = bundle["obs"][:n_shots]
    sub["direct"] = bundle["direct"][:n_shots]
    sub["mask"] = bundle["mask"][:n_shots]
    sub["case"] = dict(bundle["case"], source_x=bundle["case"]["source_x"][:n_shots], source_z=bundle["case"]["source_z"][:n_shots])
    c_mod = deepcopy(cfg)
    c_mod["training"]["parameterization"] = "grid"
    c_mod["training"]["loss_type"] = loss_type
    c_mod["training"]["batch_size"] = n_shots
    c_mod["training"].pop("grad_sigma_zx", None)
    if loss_type == "hybrid":
        c_mod["training"].pop("hybrid_calibration", None)
        c_mod["training"]["hybrid_weight"] = float(hybrid_weight)
    st = resolve_stages(c_mod)[0]

    prop, net, loss = build_stage(c_mod, sub, start, device, stage=st)
    obs_t = torch.as_tensor(sub["obs"], device=device)
    grad_hook = torch.zeros_like(prop.model.vp)
    j0 = objective(prop, loss, obs_t, c_mod["training"], backward=True, water_rows=sub["water_rows"], network=net, gradient_vp=grad_hook)
    grad_vp = net.vp.grad.detach().clone()
    # Hook captures before water-zeroing; inside sediment they must match exactly
    sed = torch.as_tensor(sub["sediment"], device=device)
    hook_sed_diff = float((grad_hook[sed] - grad_vp[sed]).abs().max())

    # Smooth sediment direction aligned with gradient (guarantees strong signal well above fp32 noise)
    rng = np.random.default_rng(1234)
    direction = torch.zeros_like(grad_vp)
    # Use smoothed normalized gradient + random component for unbiased directional derivative
    g_sed = grad_vp.clone()
    g_sed[~sed] = 0.0
    g_unit = g_sed / g_sed.norm()
    r_field = torch.as_tensor(rng.standard_normal(grad_vp.shape).astype(np.float32), device=device)
    r_field[~sed] = 0.0
    r_unit = r_field / r_field.norm()
    d = 0.8 * g_unit + 0.6 * r_unit
    d = d / d.norm()
    # Scale perturbation so RMS delta in sediment is ~0.5 m/s (or max ~2 m/s), well within linear regime
    eps = 50.0  # ||d||_2 = 1 over ~110k sediment nodes -> rms ~ 50/sqrt(110584) ~ 0.15 m/s
    analytical = float((grad_vp * d).sum())

    with torch.no_grad():
        vp_orig = prop.model.vp.detach().clone()
        prop.model.vp.copy_(vp_orig + eps * d)
        j_plus = objective(prop, loss, obs_t, c_mod["training"], backward=False)
        prop.model.vp.copy_(vp_orig - eps * d)
        j_minus = objective(prop, loss, obs_t, c_mod["training"], backward=False)
        prop.model.vp.copy_(vp_orig)

    fd = (j_plus - j_minus) / (2.0 * eps)
    rel_err = abs(fd - analytical) / max(abs(analytical), abs(fd), 1e-12)
    del prop, net, loss
    torch.cuda.empty_cache()
    return dict(
        j0=j0,
        analytical=analytical,
        finite_diff=fd,
        rel_error=rel_err,
        hook_vs_param_sed_max_diff=hook_sed_diff,
        grad_sed_l2=float(grad_vp[sed].norm()),
        water_grad_max=float(grad_vp[~sed].abs().max()),
    )


def _fd_check_cnn(cfg, bundle, stage, start, device, loss_type, n_shots=2):
    """Directional FD check in CNN parameter space theta + physical hook check on 221x601 GPU."""
    sub = deepcopy(bundle)
    sub["obs"] = bundle["obs"][:n_shots]
    sub["direct"] = bundle["direct"][:n_shots]
    sub["mask"] = bundle["mask"][:n_shots]
    sub["case"] = dict(bundle["case"], source_x=bundle["case"]["source_x"][:n_shots], source_z=bundle["case"]["source_z"][:n_shots])
    c_mod = deepcopy(cfg)
    c_mod["training"]["parameterization"] = "deep_cnn"
    c_mod["training"]["loss_type"] = loss_type
    c_mod["training"]["batch_size"] = n_shots
    c_mod["training"].pop("grad_sigma_zx", None)
    st = resolve_stages(c_mod)[0]

    prop, net, loss = build_stage(c_mod, sub, start, device, stage=st)
    obs_t = torch.as_tensor(sub["obs"], device=device)
    grad_hook = torch.zeros(start.shape, device=device, dtype=torch.float32)
    j0 = objective(prop, loss, obs_t, c_mod["training"], backward=True, water_rows=sub["water_rows"], network=net, gradient_vp=grad_hook)

    params = [p for p in net.parameters() if p.requires_grad]
    grads = [p.grad.detach().clone() for p in params]
    total_grad_norm = float(torch.sqrt(sum((g * g).sum() for g in grads)))

    # Use unit direction along gradient
    dirs = [g / total_grad_norm for g in grads]
    analytical = float(sum((g * d).sum() for g, d in zip(grads, dirs)))

    # Choose eps so induced vp RMS is ~0.15 m/s
    orig_params = [p.detach().clone() for p in params]
    with torch.no_grad():
        vp0 = _velocity(prop).detach().clone()
        eps = 1e-4
        for p, o, d in zip(params, orig_params, dirs):
            p.copy_(o + eps * d)
        vp_test = _velocity(prop).detach().clone()
        sed = torch.as_tensor(sub["sediment"], device=device)
        water_max_delta = float((vp_test[~sed] - vp0[~sed]).abs().max())
        test_rms = float(torch.sqrt(((vp_test[sed] - vp0[sed]) ** 2).mean()))
        if test_rms > 0:
            eps = eps * (0.15 / test_rms)

        for p, o, d in zip(params, orig_params, dirs):
            p.copy_(o + eps * d)
        j_plus = objective(prop, loss, obs_t, c_mod["training"], backward=False)
        for p, o, d in zip(params, orig_params, dirs):
            p.copy_(o - eps * d)
        j_minus = objective(prop, loss, obs_t, c_mod["training"], backward=False)
        for p, o in zip(params, orig_params):
            p.copy_(o)

    fd = (j_plus - j_minus) / (2.0 * eps)
    rel_err = abs(fd - analytical) / max(abs(analytical), abs(fd), 1e-12)
    hook_sed_l2 = float(grad_hook[sed].norm())
    del prop, net, loss
    torch.cuda.empty_cache()
    return dict(
        j0=j0,
        eps=eps,
        analytical=analytical,
        finite_diff=fd,
        rel_error=rel_err,
        param_grad_l2=total_grad_norm,
        hook_vp_sed_l2=hook_sed_l2,
        water_max_delta=water_max_delta,
    )


def check_gradients_and_hybrid(device):
    cfg = load_config(DRFWI / "configs/marmousi_12p5m_dw/deep_cnn_stage1_l2_peak.yaml", training=True)
    stage = resolve_stages(cfg)[0]
    bundle = load_data(cfg, stage=stage)
    start = bundle["data"]["start"]

    # 3a. Full 24-shot hybrid calibration + Grid vs CNN physical gradient parity
    c_hyb = deepcopy(cfg)
    c_hyb["training"]["parameterization"] = "grid"
    c_hyb["training"]["loss_type"] = "hybrid"
    c_hyb["training"]["hybrid_calibration"] = {"mode": "grad_norm_ratio", "target_ratio": 0.25, "schedule": [0.5, 2.5]}
    st_hyb = resolve_stages(c_hyb)[0]
    prop_h, net_h, loss_h = build_stage(c_hyb, bundle, start, device, stage=st_hyb)
    obs_t = torch.as_tensor(bundle["obs"], device=device)
    mask_t = torch.as_tensor(bundle["sediment"], device=device)
    prev_t = _velocity(prop_h).detach().clone()
    lambda_base, terms, physical = calibrate_hybrid(c_hyb, bundle, st_hyb, prev_t, loss_h, obs_t, mask_t, device, 16)
    h_metrics = hybrid_gradient_metrics(physical, mask_t, lambda_base)
    # Check weighted sum gradient at multiplier=0.5 (step 1)
    w_step1 = lambda_base * 0.5
    loss_h.hybrid_weight = w_step1
    grad_direct_hyb = torch.zeros_like(prev_t)
    j_hyb_direct = objective(prop_h, loss_h, obs_t, c_hyb["training"], backward=True, water_rows=bundle["water_rows"], network=net_h, gradient_vp=grad_direct_hyb)
    expected_grad_hyb = physical[0] + w_step1 * physical[1]
    hyb_grad_rel_diff = float((grad_direct_hyb[mask_t] - expected_grad_hyb[mask_t]).norm() / expected_grad_hyb[mask_t].norm())
    j_hyb_from_terms = float(terms[0] + w_step1 * terms[1])
    del prop_h, net_h, loss_h
    torch.cuda.empty_cache()

    # Compare Grid vs DeepCNN physical gradient hook on 24-shot WS-dUOT
    c_ws_g = deepcopy(cfg)
    c_ws_g["training"].update(parameterization="grid", loss_type="ws_duot")
    st_ws_g = resolve_stages(c_ws_g)[0]
    prop_g, net_g, loss_g = build_stage(c_ws_g, bundle, start, device, stage=st_ws_g)
    g_hook_grid = torch.zeros(start.shape, device=device, dtype=torch.float32)
    j_ws_grid = objective(prop_g, loss_g, obs_t, c_ws_g["training"], backward=True, water_rows=bundle["water_rows"], network=net_g, gradient_vp=g_hook_grid)
    del prop_g, net_g, loss_g
    torch.cuda.empty_cache()

    c_ws_c = deepcopy(cfg)
    c_ws_c["training"].update(parameterization="deep_cnn", loss_type="ws_duot")
    st_ws_c = resolve_stages(c_ws_c)[0]
    prop_c, net_c, loss_c = build_stage(c_ws_c, bundle, start, device, stage=st_ws_c)
    g_hook_cnn = torch.zeros(start.shape, device=device, dtype=torch.float32)
    j_ws_cnn = objective(prop_c, loss_c, obs_t, c_ws_c["training"], backward=True, water_rows=bundle["water_rows"], network=net_c, gradient_vp=g_hook_cnn)
    del prop_c, net_c, loss_c
    torch.cuda.empty_cache()

    grid_vs_cnn_hook_max_diff = float((g_hook_grid[mask_t] - g_hook_cnn[mask_t]).abs().max())

    # 3b. Finite-difference checks (2-shot 221x601 GPU)
    fd_l2 = _fd_check_vp(cfg, bundle, stage, start, device, "l2_peak", n_shots=2)
    fd_ws = _fd_check_vp(cfg, bundle, stage, start, device, "ws_duot", n_shots=2)
    fd_hyb = _fd_check_vp(cfg, bundle, stage, start, device, "hybrid", hybrid_weight=w_step1, n_shots=2)
    fd_cnn_l2 = _fd_check_cnn(cfg, bundle, stage, start, device, "l2_peak", n_shots=2)
    fd_cnn_ws = _fd_check_cnn(cfg, bundle, stage, start, device, "ws_duot", n_shots=2)

    passed = (
        abs(lambda_base - 0.34464447489916816) < 1e-5
        and abs(h_metrics["weighted_gradient_ratio_l2_over_ws"] - 0.25) < 1e-6
        and hyb_grad_rel_diff < 1e-5
        and abs(j_ws_grid - 146.9779281616211) < 1e-4
        and abs(j_ws_grid - j_ws_cnn) < 1e-6
        and grid_vs_cnn_hook_max_diff < 1e-6
        and fd_l2["rel_error"] < 2e-2
        and fd_ws["rel_error"] < 2e-2
        and fd_hyb["rel_error"] < 2e-2
        and fd_cnn_l2["rel_error"] < 2e-2
        and fd_cnn_ws["rel_error"] < 2e-2
        and fd_cnn_l2["water_max_delta"] == 0.0
        and fd_cnn_ws["water_max_delta"] == 0.0
    )
    return dict(
        passed=passed,
        full_24shot_ws_obj0_grid=j_ws_grid,
        full_24shot_ws_obj0_cnn=j_ws_cnn,
        full_24shot_ws_grad_sed_l2=float(g_hook_grid[mask_t].norm()),
        grid_vs_cnn_physical_hook_max_diff=grid_vs_cnn_hook_max_diff,
        hybrid_24shot=dict(
            lambda_base=lambda_base,
            step1_weight=w_step1,
            terms=list(terms),
            j_hyb_from_terms=j_hyb_from_terms,
            j_hyb_direct=j_hyb_direct,
            grad_sum_rel_diff=hyb_grad_rel_diff,
            step0_metrics=h_metrics,
        ),
        fd_2shot_221x601=dict(
            grid_l2=fd_l2,
            grid_ws=fd_ws,
            grid_hybrid=fd_hyb,
            cnn_l2=fd_cnn_l2,
            cnn_ws=fd_cnn_ws,
        ),
    )


def check_guards_and_rollback_gpu(device, tmp_out):
    cfg = load_config(DRFWI / "configs/marmousi_12p5m_dw/deep_cnn_stage1_l2_peak.yaml", training=True)
    # Use 2 shots for fast real GPU guard verification on 221x601 CNN
    bundle = load_data(cfg)
    sub = deepcopy(bundle)
    n_shots = 2
    sub["obs"] = bundle["obs"][:n_shots]
    sub["direct"] = bundle["direct"][:n_shots]
    sub["mask"] = bundle["mask"][:n_shots]
    sub["case"] = dict(bundle["case"], source_x=bundle["case"]["source_x"][:n_shots], source_z=bundle["case"]["source_z"][:n_shots])
    cfg["training"]["batch_size"] = n_shots
    cfg["training"]["guard_config"]["max_loss_multiple"] = 1.05
    stage = resolve_stages(cfg)[0]
    start = sub["data"]["start"]

    prop, net, loss = build_stage(cfg, sub, start, device, stage=stage)
    opt, sch = _make_optimizer_and_scheduler(net, stage, cfg["training"])
    obs_t = torch.as_tensor(sub["obs"], device=device)
    mask_t = torch.as_tensor(sub["sediment"], device=device)
    vel = lambda: _velocity(prop)
    cost = lambda: objective(prop, loss, obs_t, cfg["training"], backward=False)

    prev = vel().detach().clone()
    before = objective(prop, loss, obs_t, cfg["training"], backward=True, water_rows=sub["water_rows"], network=net)
    params_snap = [p.detach().clone() for p in net.parameters()]
    grads_snap = [p.grad.detach().clone() for p in net.parameters()]

    # 4a. Step-1 physical guard rejection rollback (set impossible max_p99=0.01)
    strict_guard = _make_guard(cfg, sub, device)
    strict_guard.max_p99 = 0.01
    step1_rejected = False
    try:
        _first_step(net, opt, sch, vel, cost, mask_t, prev, before, [1.0], tmp_out, guard=strict_guard, gate_filename="strict_step1_gate.json")
    except RuntimeError:
        step1_rejected = True
    step1_weights_restored = all(torch.equal(p.detach(), s) for p, s in zip(net.parameters(), params_snap))
    step1_grads_restored = all(torch.equal(p.grad.detach(), g) for p, g in zip(net.parameters(), grads_snap))
    step1_opt_empty = (len(opt.state) == 0)
    step1_sch_epoch = sch.last_epoch

    # 4b. Valid step-1 calibration with normal guard
    normal_guard = _make_guard(cfg, sub, device)
    vp1, cal_info = _first_step(net, opt, sch, vel, cost, mask_t, prev, before, [1.0], tmp_out, guard=normal_guard, gate_filename="valid_step1_gate.json")
    gate_doc = json.loads((tmp_out / "valid_step1_gate.json").read_text())
    step1_valid = (
        gate_doc["passed"]
        and abs(cal_info["measured_rms_m_s"] - 1.0) <= 0.05
        and cal_info["loss_after"] < before
        and gate_doc["attempts"][-1]["physical_guard"]["reasons"] == []
    )

    # 4c. Subsequent guarded_step rejection via max_loss_multiple -> full rollback of weights, Adam state, scheduler, grads
    opt.zero_grad(set_to_none=True)
    loss2_before = objective(prop, loss, obs_t, cfg["training"], backward=True, water_rows=sub["water_rows"], network=net)
    p2_snap = [p.detach().clone() for p in net.parameters()]
    g2_snap = [p.grad.detach().clone() for p in net.parameters()]
    opt2_snap = deepcopy(opt.state_dict())
    sch2_snap = deepcopy(sch.state_dict())

    # Force objective failure by making max_loss_multiple tiny (0.5 -> candidate loss >= 0.5*loss2_before)
    obj_guard = _make_guard(cfg, sub, device)
    obj_guard.max_retries = 1
    obj_guard.max_loss_multiple = 0.5
    sub_rejected_reasons = None
    try:
        guarded_step(obj_guard, net, opt, sch, vp1, vel, evaluate=cost, current_loss=loss2_before)
    except StepRejected as exc:
        sub_rejected_reasons = [a["reasons"] for a in exc.attempts]
    sub_weights_restored = all(torch.equal(p.detach(), s) for p, s in zip(net.parameters(), p2_snap))
    sub_grads_restored = all(torch.equal(p.grad.detach(), g) for p, g in zip(net.parameters(), g2_snap))
    sub_sch_restored = (sch.state_dict() == sch2_snap)
    # Check Adam state tensor equality
    sub_opt_restored = True
    cur_opt = opt.state_dict()
    for k, v in opt2_snap["state"].items():
        for fk, fv in v.items():
            if isinstance(fv, torch.Tensor):
                if not torch.equal(cur_opt["state"][k][fk], fv):
                    sub_opt_restored = False
            elif cur_opt["state"][k][fk] != fv:
                sub_opt_restored = False
    if cur_opt["param_groups"] != opt2_snap["param_groups"]:
        sub_opt_restored = False

    # 4d. Subsequent guarded_step acceptance with configured max_loss_multiple=1.05
    acc_guard = _make_guard(cfg, sub, device)
    vp2, acc_attempts = guarded_step(acc_guard, net, opt, sch, vp1, vel, evaluate=cost, current_loss=loss2_before)
    sub_accepted = (
        len(acc_attempts) >= 1
        and acc_attempts[-1]["reasons"] == []
        and acc_attempts[-1]["objective_limit"] == loss2_before * 1.05
        and acc_attempts[-1]["objective_candidate"] < loss2_before * 1.05
        and float((vp2[~mask_t] - vp1[~mask_t]).abs().max()) == 0.0
    )

    del prop, net, loss
    torch.cuda.empty_cache()

    passed = (
        step1_rejected
        and step1_weights_restored
        and step1_grads_restored
        and step1_opt_empty
        and step1_sch_epoch == 0
        and step1_valid
        and sub_rejected_reasons == [["objective"], ["objective"]]
        and sub_weights_restored
        and sub_grads_restored
        and sub_opt_restored
        and sub_sch_restored
        and sub_accepted
    )
    return dict(
        passed=passed,
        step1_guard_reject=dict(
            rejected=step1_rejected,
            weights_restored=step1_weights_restored,
            grads_restored=step1_grads_restored,
            opt_empty=step1_opt_empty,
            sch_epoch=step1_sch_epoch,
        ),
        step1_valid=dict(
            rms_m_s=cal_info["measured_rms_m_s"],
            lr=cal_info["calibrated_lr"],
            loss_before=before,
            loss_after=cal_info["loss_after"],
            physical_reasons=gate_doc["attempts"][-1]["physical_guard"]["reasons"],
        ),
        subsequent_reject_rollback=dict(
            attempts_reasons=sub_rejected_reasons,
            weights_restored=sub_weights_restored,
            grads_restored=sub_grads_restored,
            opt_state_restored=sub_opt_restored,
            sch_state_restored=sub_sch_restored,
        ),
        subsequent_accept=dict(
            attempts=len(acc_attempts),
            objective_limit=acc_attempts[-1]["objective_limit"],
            objective_candidate=acc_attempts[-1]["objective_candidate"],
            rms_m_s=acc_attempts[-1]["rms_m_s"],
            water_max_delta=float((vp2[~mask_t] - vp1[~mask_t]).abs().max()),
        ),
    )


def main():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda:0"
    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    report = dict(environment=collect_fingerprints())

    print("[1/4] Checking Deepwave forward, scattered pressure, and raw/preprocessed equivalence...")
    report["forward_and_preprocessing"] = check_forward_and_preprocessing(device)
    print("  -> passed:", report["forward_and_preprocessing"]["passed"])

    print("[2/4] Checking WS-dUOT parameter resolution and V2 GPU gradient...")
    report["ws_parameters"] = check_ws_parameters(device)
    print("  -> passed:", report["ws_parameters"]["passed"])

    print("[3/4] Checking L2/WS-dUOT/Hybrid gradients, Hybrid calibration, CNN parity, and 221x601 GPU FD...")
    report["gradients_and_hybrid"] = check_gradients_and_hybrid(device)
    print("  -> passed:", report["gradients_and_hybrid"]["passed"])

    print("[4/4] Checking Step-1 guard, max_loss_multiple, and reject-step rollback on GPU...")
    report["guards_and_rollback"] = check_guards_and_rollback_gpu(device, out_dir / "guard_artifacts")
    print("  -> passed:", report["guards_and_rollback"]["passed"])

    report["total_seconds"] = round(perf_counter() - t0, 2)
    report["all_passed"] = all(
        report[k]["passed"]
        for k in ("forward_and_preprocessing", "ws_parameters", "gradients_and_hybrid", "guards_and_rollback")
    )
    save_json(out_dir / "numerical_checks.json", report)
    print("ALL_PASSED:", report["all_passed"], f"({report['total_seconds']} s)")


if __name__ == "__main__":
    main()
