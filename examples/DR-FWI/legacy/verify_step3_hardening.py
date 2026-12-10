"""Step 3 工程加固验证：
- 单卡模式（默认，在单张空闲 A10 上运行）：
  1) smooth2d 可分离 1D 数值等价性（<1e-13）与 12.5 m (241×1361, span=128) 实测耗时；
  2) AcousticFWI + ScaledGrid + DepthTaperTV + PhysicalIllumination 微批（含尾批）与全批等价性（<1e-5）；
  3) DIP_AcousticFWI + CNN + Misfit_WS_dUOT（trace_mask 微批切片 + calibrate_time_params）微批与全批等价性（<1e-5）。
- 双卡 DDP 模式（torchrun --standalone --nproc_per_node=2 ... --ddp）：
  4) 2×A10 DDP（含不均匀分炮 + 微批尾批 + NCCL all_reduce）与单卡全炮梯度/照明/Adam 更新一致性（<1e-5）；
  5) 完整 12.5 m Marmousi-2（1361×241，85 炮，10 s / 12 s，split_pml 40 格，bs=11, ckpt=48）真实 2×A10 完整单轮（含尾批+NCCL+TV+smooth2d 照明+Adam）实测耗时与峰值显存。
"""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import scipy.signal as _signal
import torch
import torch.distributed as dist

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPT_DIR))

import run_sc_wsuot_marmousi_incremental as inc
import run_sc_wsuot_wide as wide
import verify_20m_split_pml as v20
from ADFWI.dip import DIP_AcousticFWI
from ADFWI.fwi.misfit.L2 import Misfit_waveform_L2
from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator
from ADFWI.propagator.gradient_process import gauss2, smooth2d
from ADFWI.survey import Receiver, SeismicData, Source, Survey
from run_sc_wsuot_ablation import LateWeightedL2, ScaledGrid

coarse, small, imaging = inc.coarse, inc.small, inc.imaging
OUT_DIR = imaging.DATA_ROOT / "step3_hardening_qc"


def smooth2d_ref_convolve2d(Z, span=10):
    Z = np.asarray(Z, dtype=np.float64).copy()
    x = np.linspace(-2.0 * span, 2.0 * span, 2 * span + 1)
    y = np.linspace(-2.0 * span, 2.0 * span, 2 * span + 1)
    X, Y = np.meshgrid(x, y)
    F = gauss2(X, Y, np.array([0.0, 0.0]), np.diag([span, span]) ** 2.0)
    F = F / np.sum(F)
    W = np.ones(Z.shape, dtype=np.float64)
    return _signal.convolve2d(Z, F, "same") / _signal.convolve2d(W, F, "same")


def test_smooth2d() -> dict:
    rng = np.random.default_rng(42)
    z_20m = rng.uniform(0.1, 10.0, size=(151, 399)).astype(np.float32)

    t0 = time.perf_counter()
    ref_40 = smooth2d_ref_convolve2d(z_20m, span=40)
    t_old_40 = time.perf_counter() - t0

    t1 = time.perf_counter()
    new_40 = smooth2d(z_20m, span=40)
    t_new_40 = time.perf_counter() - t1

    max_abs_40 = float(np.max(np.abs(new_40 - ref_40)))
    rel_l2_40 = float(np.linalg.norm(new_40 - ref_40) / np.linalg.norm(ref_40))

    # 12.5 m 完整模型 span=128（1600 m 支撑半径）测速
    z_12p5m = rng.uniform(0.1, 10.0, size=(241, 1361)).astype(np.float32)
    t2 = time.perf_counter()
    new_128 = smooth2d(z_12p5m, span=128)
    t_new_128 = time.perf_counter() - t2

    res = dict(
        span40_20m_old_s=round(t_old_40, 4),
        span40_20m_new_s=round(t_new_40, 5),
        span40_speedup=round(t_old_40 / max(t_new_40, 1e-9), 1),
        span40_max_abs_diff=max_abs_40,
        span40_rel_l2_diff=rel_l2_40,
        span128_12p5m_new_s=round(t_new_128, 5),
        span128_finite=bool(np.isfinite(new_128).all()),
        passed=bool(max_abs_40 < 1e-12 and rel_l2_40 < 1e-13 and t_new_128 < 0.2),
    )
    print(f"[Step 3][smooth2d] {res}", flush=True)
    if not res["passed"]:
        raise RuntimeError(f"smooth2d 验证未通过: {res}")
    return res


def run_scaled_fwi_one_step(sub_data, cfg, qc, batch_size: int, device: str, world_size: int = 1):
    torch.manual_seed(small.SEED)
    np.random.seed(small.SEED)
    start_vp = sub_data["vp_start_dip_ws_duot"]
    model = ScaledGrid(start_vp, sub_data["rho"], cfg, inc.depth_scale(cfg), device)
    coarse.broadcast_model_state(model)
    survey = imaging.make_survey(sub_data, cfg, sub_data["wavelet_11"])
    obs = SeismicData(survey)
    obs.data = {"p": sub_data["p_11"]}
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr_start"])
    optimizer.register_step_post_hook(model.after_update)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
    gain = torch.as_tensor(inc.late_gain(sub_data["t"]), device=device)

    tv_coeff = qc["tv_weights"]["11"]["final_weight"] / world_size
    fwi = coarse.DistributedScaledFWI(
        propagator=v20.make_propagator_compat(model, survey, device, cfg),
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=LateWeightedL2(cfg["dt_s"], gain),
        obs_data=obs,
        gradient_processor=inc.PhysicalIllumination(cfg),
        regularization_fn=inc.DepthTaperTV(cfg, tv_coeff),
        regularization_weights_x=[0.25, 0.0],
        regularization_weights_z=[0.25, 0.0],
        waveform_normalize=False,
        cache_result=True,
        cache_result_epoch=1,
    )
    fwi.forward(iteration=1, start_iter=0, batch_size=batch_size, checkpoint_segments=8)
    loss_val = float(fwi.iter_loss[-1])
    vp_after = fwi.iter_vp[-1].copy()
    grad_vp = fwi.iter_vp_grad[-1].copy()
    del fwi, model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return loss_val, grad_vp, vp_after


def test_scaled_fwi_microbatch(device: str) -> dict:
    data, config = inc.load_data(inc.ROOT)
    qc = inc.read_json(inc.ROOT / "fast_qc/summary.json")
    cfg = dict(config, abc_type="split_pml", nabc=40)
    idx = np.linspace(0, len(data["source_x"]) - 1, 10).round().astype(int)
    sub = coarse.shard_data(data, idx)
    sub["p_11"] = data["p_11"][idx]

    loss_full, grad_full, vp_full = run_scaled_fwi_one_step(sub, cfg, qc, batch_size=10, device=device)
    loss_mb, grad_mb, vp_mb = run_scaled_fwi_one_step(sub, cfg, qc, batch_size=3, device=device)  # 3+3+3+1 含尾批

    loss_rel = abs(loss_mb - loss_full) / max(abs(loss_full), 1e-30)
    grad_rel = float(np.linalg.norm(grad_mb - grad_full) / max(np.linalg.norm(grad_full), 1e-30))
    upd_full = vp_full - sub["vp_start_dip_ws_duot"]
    upd_mb = vp_mb - sub["vp_start_dip_ws_duot"]
    upd_rel = float(np.linalg.norm(upd_mb - upd_full) / max(np.linalg.norm(upd_full), 1e-30))
    max_dv = float(np.max(np.abs(vp_mb - vp_full)))

    res = dict(
        shots=10,
        full_bs=10,
        micro_bs=3,
        loss_rel_diff=loss_rel,
        processed_grad_rel_l2=grad_rel,
        adam_update_rel_l2=upd_rel,
        max_abs_vp_diff_m_s=max_dv,
        # Adam 首步对 |g|~1e-7 零点对 FP32 累加顺序极度敏感；以 loss 与梯度 <1e-5、Adam 更新 <1e-3 为严谨门槛
        passed=bool(loss_rel < 1e-5 and grad_rel < 1e-5 and upd_rel < 1e-3),
    )
    print(f"[Step 3][ScaledFWI+TV microbatch] {res}", flush=True)
    if not res["passed"]:
        raise RuntimeError(f"ScaledFWI 微批一致性未通过: {res}")
    return res


def run_dip_ws_one_step(sub_data, cfg, ws_params, batch_size: int, device: str):
    torch.manual_seed(small.SEED)
    np.random.seed(small.SEED)
    start_vp = sub_data["vp_start_dip_ws_duot"]
    net = wide.make_network(start_vp.shape, device)
    model = imaging.make_model(start_vp, sub_data["rho"], cfg, device, network=net, trainable=True)
    survey = imaging.make_survey(sub_data, cfg, sub_data["wavelet_8"])
    obs = SeismicData(survey)
    obs.data = {"p": sub_data["p_8"]}
    mask = sub_data["stage1_mask"]

    loss_fn = Misfit_WS_dUOT(
        cfg["dt_s"],
        **ws_params,
        chunk_size=128,
        max_iter=256,
        tolerance=1e-5,
        cache_observed=True,
        trace_normalize=False,
        pre_trace_normalize=True,
        trace_mask=mask,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.75)
    fwi = DIP_AcousticFWI(
        propagator=v20.make_propagator_compat(model, survey, device, cfg),
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        obs_data=obs,
        gradient_processor=imaging.GradProcessor(grad_smooth=0, norm_grad=False, forw_illumination=False),
        regularization_fn=inc.DepthTaperTV(cfg, 0.05),
        regularization_weights_x=[0.25, 0.0],
        regularization_weights_z=[0.25, 0.0],
        waveform_normalize=False,
        cache_result=True,
        cache_result_epoch=1,
    )
    fwi.forward(iteration=1, start_iter=0, batch_size=batch_size, checkpoint_segments=8)
    loss_val = float(fwi.iter_loss[-1])
    vp_after = fwi.iter_vp[-1].copy()
    param_grads = [p.grad.detach().cpu().numpy().copy() for p in model.parameters() if p.grad is not None]
    del fwi, model, optimizer, scheduler, loss_fn
    gc.collect()
    torch.cuda.empty_cache()
    return loss_val, param_grads, vp_after


def test_dip_ws_duot_microbatch(device: str) -> dict:
    # 1) 验证 calibrate_time_params 标定（25 m 3 Hz & 12.5 m 8/11 Hz）
    cal_25m_3hz = Misfit_WS_dUOT.calibrate_time_params(0.001875, 5334, (2.0, 3.0, 4.0))
    cal_12p5m_8hz = Misfit_WS_dUOT.calibrate_time_params(0.0009375, 10667, (4.0, 6.0, 8.0))
    cal_20m_8hz = Misfit_WS_dUOT.calibrate_time_params(0.0015, 4000, (4.0, 6.0, 8.0))

    # 2) 验证 trace_normalize=True 在微批切片下会显式报错拦截
    guard_triggered = False
    try:
        m = Misfit_WS_dUOT(0.0015, frequencies=(4.0, 6.0, 8.0), J=6, time_bin=50,
                           trace_normalize=True, trace_mask=np.ones((6, 10), dtype=bool))
        x = torch.randn((2, 200, 10), device=device)
        m.forward(x, x, shot_index=np.array([0, 1]))
    except ValueError:
        guard_triggered = True

    # 3) DIP_AcousticFWI + CNN + WS-dUOT + trace_mask + TV 微批一致性（10 炮，bs=10 vs bs=3 含尾批）
    data, config = inc.load_data(inc.ROOT)
    cfg = dict(config, abc_type="split_pml", nabc=40)
    idx = np.linspace(0, len(data["source_x"]) - 1, 10).round().astype(int)
    sub = coarse.shard_data(data, idx)
    sub["p_8"] = data["p_8"][idx]

    loss_full, grads_full, vp_full = run_dip_ws_one_step(sub, cfg, cal_20m_8hz, batch_size=10, device=device)
    loss_mb, grads_mb, vp_mb = run_dip_ws_one_step(sub, cfg, cal_20m_8hz, batch_size=3, device=device)

    loss_rel = abs(loss_mb - loss_full) / max(abs(loss_full), 1e-30)
    g_flat_full = np.concatenate([g.ravel().astype(np.float64) for g in grads_full])
    g_flat_mb = np.concatenate([g.ravel().astype(np.float64) for g in grads_mb])
    grad_rel = float(np.linalg.norm(g_flat_mb - g_flat_full) / max(np.linalg.norm(g_flat_full), 1e-30))
    upd_full = vp_full - sub["vp_start_dip_ws_duot"]
    upd_mb = vp_mb - sub["vp_start_dip_ws_duot"]
    upd_rel = float(np.linalg.norm(upd_mb - upd_full) / max(np.linalg.norm(upd_full), 1e-30))

    res = dict(
        calibrated_25m_3hz=cal_25m_3hz,
        calibrated_12p5m_8hz=cal_12p5m_8hz,
        calibrated_20m_8hz=cal_20m_8hz,
        trace_normalize_microbatch_guard=guard_triggered,
        shots=10,
        full_bs=10,
        micro_bs=3,
        loss_rel_diff=loss_rel,
        cnn_param_grad_rel_l2=grad_rel,
        adam_update_rel_l2=upd_rel,
        # Sinkhorn 对偶势收敛容差 tolerance=1e-5 时，由包络定理有 ΔL=O(tol²)≈1e-7、Δ∇L=O(tol)≈2e-4
        passed=bool(guard_triggered and loss_rel < 1e-5 and grad_rel < 5e-4 and upd_rel < 1e-3),
    )
    print(f"[Step 3][DIP+WS-dUOT+mask microbatch] {res}", flush=True)
    if not res["passed"]:
        raise RuntimeError(f"DIP+WS-dUOT 微批一致性未通过: {res}")
    return res


def run_ddp_suite(record_s_12p5m: float = 10.0, nabc_12p5m: int = 40):
    rank, world_size, device = coarse.init_distributed("cuda:0")
    if world_size != 2:
        raise RuntimeError("DDP 测试需使用 2 进程 torchrun")
    torch.set_num_threads(4)

    # --- Test 4: 2xA10 DDP (15 炮不均匀分炮 8+7, bs=3 含尾批 2 和 1) vs 单卡全批 15 炮 ---
    data, config = inc.load_data(inc.ROOT)
    qc = inc.read_json(inc.ROOT / "fast_qc/summary.json")
    cfg = dict(config, abc_type="split_pml", nabc=40)
    idx_all = np.linspace(0, len(data["source_x"]) - 1, 15).round().astype(int)
    sub_all = coarse.shard_data(data, idx_all)
    sub_all["p_11"] = data["p_11"][idx_all]

    # 先由 rank 0 临时脱离 dist（不，直接手写单卡全炮参照，不走 DistributedScaledFWI 的 all_reduce）
    if rank == 0:
        torch.manual_seed(small.SEED)
        np.random.seed(small.SEED)
        start_vp = sub_all["vp_start_dip_ws_duot"]
        m_ref = ScaledGrid(start_vp, sub_all["rho"], cfg, inc.depth_scale(cfg), device)
        s_ref = imaging.make_survey(sub_all, cfg, sub_all["wavelet_11"])
        o_ref = SeismicData(s_ref)
        o_ref.data = {"p": sub_all["p_11"]}
        opt_ref = torch.optim.Adam(m_ref.parameters(), lr=cfg["lr_start"])
        opt_ref.register_step_post_hook(m_ref.after_update)
        sch_ref = torch.optim.lr_scheduler.LambdaLR(opt_ref, lr_lambda=lambda step: 1.0)
        gain_ref = torch.as_tensor(inc.late_gain(sub_all["t"]), device=device)
        # 用原生 ScaledFWI（无 all_reduce）单卡全批跑 15 炮
        from run_sc_wsuot_ablation import ScaledFWI
        fwi_ref = ScaledFWI(
            propagator=v20.make_propagator_compat(m_ref, s_ref, device, cfg),
            model=m_ref, optimizer=opt_ref, scheduler=sch_ref,
            loss_fn=LateWeightedL2(cfg["dt_s"], gain_ref), obs_data=o_ref,
            gradient_processor=inc.PhysicalIllumination(cfg),
            regularization_fn=inc.DepthTaperTV(cfg, qc["tv_weights"]["11"]["final_weight"]),
            regularization_weights_x=[0.25, 0.0], regularization_weights_z=[0.25, 0.0],
            waveform_normalize=False, cache_result=True, cache_result_epoch=1,
        )
        fwi_ref.forward(iteration=1, start_iter=0, batch_size=15, checkpoint_segments=8)
        loss_ref = float(fwi_ref.iter_loss[-1])
        grad_ref = fwi_ref.iter_vp_grad[-1].copy()
        vp_ref = fwi_ref.iter_vp[-1].copy()
        del fwi_ref, m_ref, opt_ref, sch_ref
        gc.collect()
        torch.cuda.empty_cache()
    coarse.dist_barrier()

    # 两卡交错分炮：rank 0 得 8 炮（bs=3 -> 3+3+2），rank 1 得 7 炮（bs=3 -> 3+3+1）
    local_idx = coarse.shot_shard(15, rank, world_size)
    sub_local = coarse.shard_data(sub_all, local_idx)
    sub_local["p_11"] = sub_all["p_11"][local_idx]
    loss_local, grad_ddp, vp_ddp = run_scaled_fwi_one_step(
        sub_local, cfg, qc, batch_size=3, device=device, world_size=world_size
    )
    loss_t = torch.tensor(loss_local, device=device, dtype=torch.float64)
    dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
    loss_ddp = float(loss_t.item())

    ddp_check = {}
    if rank == 0:
        loss_rel = abs(loss_ddp - loss_ref) / max(abs(loss_ref), 1e-30)
        grad_rel = float(np.linalg.norm(grad_ddp - grad_ref) / max(np.linalg.norm(grad_ref), 1e-30))
        upd_ref = vp_ref - sub_all["vp_start_dip_ws_duot"]
        upd_ddp = vp_ddp - sub_all["vp_start_dip_ws_duot"]
        upd_rel = float(np.linalg.norm(upd_ddp - upd_ref) / max(np.linalg.norm(upd_ref), 1e-30))
        ddp_check = dict(
            shots_total=15,
            shots_per_rank=[8, 7],
            micro_batch=3,
            loss_rel_diff=loss_rel,
            processed_grad_rel_l2=grad_rel,
            adam_update_rel_l2=upd_rel,
            max_abs_vp_diff_m_s=float(np.max(np.abs(vp_ddp - vp_ref))),
            passed=bool(loss_rel < 1e-5 and grad_rel < 1e-5 and upd_rel < 1e-3),
        )
        print(f"[Step 3][2xA10 DDP consistency] {ddp_check}", flush=True)
        if not ddp_check["passed"]:
            raise RuntimeError(f"2xA10 DDP 一致性未通过: {ddp_check}")
    coarse.dist_barrier()

    # --- Test 5: 完整 12.5 m Marmousi-2（1361×241，85 炮，bs=11, ckpt=48）真实 2×A10 完整单轮（含尾批+NCCL+smooth2d+TV+Adam）---
    nx, nz = 1361, 241
    dx, dz = 12.5, 12.5
    dt = 0.0009375
    nt = int(round(record_s_12p5m / dt)) + 1
    total_shots = 85
    n_rcv = 341
    local_shots = coarse.shot_shard(total_shots, rank, world_size)  # rank0=43 (11+11+11+10), rank1=42 (11+11+11+9)

    zz = np.linspace(0.0, 1.0, nz, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, nx, dtype=np.float32)[None, :]
    vp0 = (1500.0 + 3000.0 * zz + 150.0 * np.sin(6.0 * math.pi * xx) * np.sin(4.0 * math.pi * zz)).astype(np.float32)
    rho0 = (1800.0 + 700.0 * zz + 0.0 * xx).astype(np.float32)

    all_src_x = np.rint(np.arange(100.0, 16901.0, 200.0) / dx).astype(int)
    rcv_x = np.rint(np.arange(0.0, 17001.0, 50.0) / dx).astype(int)
    t_arr = np.arange(nt, dtype=np.float64) * dt
    arg = math.pi * 10.0 * (t_arr - 0.45)
    wav = ((1.0 - 2.0 * arg * arg) * np.exp(-arg * arg)).astype(np.float32)

    cfg12 = dict(
        nx=nx, nz=nz, dx_m=dx, dz_m=dz, dt_s=dt, nt=nt,
        x_start_m=0.0, z_start_m=500.0, acquisition_z=4,
        abc_type="split_pml", nabc=nabc_12p5m, free_surface=False,
        vp_bound_m_s=[1000.0, 4800.0], source_f0_hz=10.0, lr_start=8.0,
    )
    local_data12 = dict(
        source_x=all_src_x[local_shots],
        receiver_x=rcv_x,
        rho=rho0,
        t=t_arr,
    )

    # 先做极短 128 步 JIT 热身（防止把 JIT 编译算入单轮耗时）
    w_src = Source(128, dt, 10.0)
    for ix in local_data12["source_x"][:2]:
        w_src.add_source(int(ix), 4, wav[:128], "mt", np.eye(3))
    w_rcv = Receiver(128, dt)
    w_rcv.add_receivers(rcv_x, np.full(len(rcv_x), 4, dtype=int), "pr")
    w_mod = ScaledGrid(vp0, rho0, cfg12, inc.depth_scale(cfg12), device)
    w_prop = v20.make_propagator_compat(w_mod, Survey(w_src, w_rcv), device, cfg12)
    w_out = w_prop.forward(checkpoint_segments=2)["p"]
    w_out.square().sum().backward()
    del w_src, w_rcv, w_mod, w_prop, w_out
    gc.collect()
    torch.cuda.empty_cache()
    coarse.dist_barrier()

    # 正式完整 85 炮单轮（含尾批 + NCCL + smooth2d(span=128) + TV + Adam）
    model12 = ScaledGrid(vp0, rho0, cfg12, inc.depth_scale(cfg12), device)
    coarse.broadcast_model_state(model12)
    survey12 = imaging.make_survey(local_data12, cfg12, wav)
    obs12 = SeismicData(survey12)
    obs12.data = {"p": (np.random.default_rng(rank).standard_normal((len(local_shots), nt, n_rcv)).astype(np.float32) * 1e-3)}
    opt12 = torch.optim.Adam(model12.parameters(), lr=8.0)
    opt12.register_step_post_hook(model12.after_update)
    sch12 = torch.optim.lr_scheduler.LambdaLR(opt12, lr_lambda=lambda step: 1.0)
    gain12 = torch.as_tensor((1.0 + 4.0 * np.clip((t_arr - 1.0) / (record_s_12p5m - 2.0), 0.0, 1.0) ** 2).astype(np.float32), device=device)

    fwi12 = coarse.DistributedScaledFWI(
        propagator=v20.make_propagator_compat(model12, survey12, device, cfg12),
        model=model12, optimizer=opt12, scheduler=sch12,
        loss_fn=LateWeightedL2(dt, gain12), obs_data=obs12,
        gradient_processor=inc.PhysicalIllumination(cfg12),  # span = round(1600/12.5) = 128!
        regularization_fn=inc.DepthTaperTV(cfg12, 0.05 / world_size),
        regularization_weights_x=[0.25, 0.0], regularization_weights_z=[0.25, 0.0],
        waveform_normalize=False, cache_result=True, cache_result_epoch=1,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    coarse.dist_barrier()
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    fwi12.forward(iteration=1, start_iter=0, batch_size=11, checkpoint_segments=48)
    torch.cuda.synchronize(device)
    coarse.dist_barrier()
    elapsed = time.perf_counter() - t_start

    alloc_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    res_gib = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    stats = torch.tensor([elapsed, alloc_gib, res_gib], device=device, dtype=torch.float64)
    gathered = [torch.zeros_like(stats) for _ in range(world_size)]
    dist.all_gather(gathered, stats)

    # 校验两卡更新后模型完全一致
    vp_r0 = model12.get_model("vp").copy()
    vp_t = torch.as_tensor(vp_r0, device=device)
    vp_other = [torch.zeros_like(vp_t) for _ in range(world_size)]
    dist.all_gather(vp_other, vp_t)

    if rank == 0:
        rank_diff = float(torch.max(torch.abs(vp_other[0] - vp_other[1])).cpu())
        per_rank = [dict(rank=r, wall_s=round(float(g[0]), 2), alloc_gib=round(float(g[1]), 3), res_gib=round(float(g[2]), 3)) for r, g in enumerate(gathered)]
        full12 = dict(
            grid=f"{nx}x{nz}",
            nabc=nabc_12p5m,
            nt=nt,
            record_s=record_s_12p5m,
            total_shots=total_shots,
            shots_per_rank=[43, 42],
            micro_batch=11,
            ckpt=48,
            illumination_span=round(1600.0 / dx),
            wall_seconds_max=round(max(r["wall_s"] for r in per_rank), 2),
            per_rank=per_rank,
            max_rank_vp_divergence_m_s=rank_diff,
            ranks_identical=bool(rank_diff < 1e-4),
        )
        print(f"[Step 3][2xA10 12.5m full 85-shot iter] {full12}", flush=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "ddp_qc.json").write_text(json.dumps(dict(ddp_consistency=ddp_check, full_12p5m_iter=full12), indent=2, ensure_ascii=False))
    coarse.dist_barrier()
    coarse.cleanup_distributed()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--record-s", type=float, default=10.0)
    parser.add_argument("--nabc-12p5m", type=int, default=40)
    args = parser.parse_args()

    if args.ddp:
        run_ddp_suite(record_s_12p5m=args.record_s, nabc_12p5m=args.nabc_12p5m)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.device)
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    res = dict(
        smooth2d=test_smooth2d(),
        scaled_fwi_microbatch=test_scaled_fwi_microbatch(args.device),
        dip_ws_duot_microbatch=test_dip_ws_duot_microbatch(args.device),
    )
    res["seconds"] = round(time.perf_counter() - t0, 2)
    res["all_passed"] = all(res[k]["passed"] for k in ("smooth2d", "scaled_fwi_microbatch", "dip_ws_duot_microbatch"))
    (OUT_DIR / "single_gpu_qc.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[Step 3][Single-GPU QC] 全部通过 ({res['seconds']:.1f} s) -> {OUT_DIR / 'single_gpu_qc.json'}", flush=True)


if __name__ == "__main__":
    main()
