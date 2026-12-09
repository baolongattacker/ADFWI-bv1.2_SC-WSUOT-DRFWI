"""20 m Marmousi-2 增量精修阶段的 split_pml 严格验收脚本（只读冻结归档，结果写独立目录）。

验收内容完全覆盖：
1. 波形 QC（三炮 0/20/39；8/11 Hz 正式子波 + 3 Hz 低频压力测试；真值/精修起点/4800m/s 变密度）：
   - 先验证厚边界参考解收敛性（old_pml 320 vs split_pml 120 vs split_pml 160）；
   - 测试 split_pml 32 -> 24 / 40 / 48 格及 old_pml 160 格；
   - 分别报告全炮集误差（<1% 门槛）、远偏移（>=4000 m）、晚时窗（4.8–6.0 s）、late_gain 加权误差、远偏移×晚时窗误差与 4800 m/s 尾波比；
   - 额外在 9 s（nt=6000）延拓记录上复验波形与 6–9 s 晚时稳定性。
2. 梯度 QC（全 40 炮，11 Hz 冻结观测与精修起点，LateWeightedL2）：
   - 对 split_pml 32 与 40 格执行 4 组中心差分方向导数（<1% 门槛）：
     interior（历史掩码）、bottom_10（底部 10 行）、side_8（左右各 8 列）、full_domain（全物理域）；
   - 与旧 160 格四次幂参考原始 Vp 数据梯度逐区对比（全区、中心、浅/中/深、底部 500 m、左右边缘的相对 L2、余弦相似度、幅值比）。
3. 同 GPU 1:1 完整 FWI 更新测速（独立子进程，ScaledGrid + DepthTaperTV + PhysicalIllumination + Adam，1 次预热 + 2 次实测）：
   - 同一块 A10（cuda:0）实测 old_pml 160（ckpt=12，若超 23 GB 则自动补测 ckpt=16）与 split_pml 32/40（bs=40, ckpt=12）的单步耗时与峰值显存。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPT_DIR))

import run_sc_wsuot_marmousi_incremental as inc
from run_sc_wsuot_ablation import LateWeightedL2, ScaledGrid

coarse, small, imaging, hd = inc.coarse, inc.small, inc.imaging, inc.hd
OUT_DIR = imaging.DATA_ROOT / "marmousi_20m_split_pml_qc"


def make_propagator_compat(model, survey, device, config):
    """兼容 split_pml 与旧 PML：固定 vmax=4800，split_pml 分支跳过旧 prop.damp 曲线改写。"""
    prop = coarse.make_fast_propagator(model, survey, device, config)
    abc_type = config.get("abc_type", "PML").lower()
    if abc_type == "split_pml":
        assert prop.damp is None and hasattr(prop, "split_profiles")
        return prop
    power = config.get("pml_power", 2)
    reflection = config.get("pml_reflection", 1.0e-6)
    if power != 2 or reflection != 1.0e-6:
        length_m = (config["nabc"] - 1) * config["dx_m"]
        native_peak = -3.0 * 4800.0 * math.log(1.0e-6) / (2.0 * length_m)
        new_peak = -(power + 1.0) * 4800.0 * math.log(reflection) / (2.0 * length_m)
        prop.damp = (prop.damp / native_peak).clamp(0.0, 1.0).pow(power / 2.0) * new_peak
    return prop


def predict_compat(velocity, data, config, wavelet, device, batch_shots=None):
    """输入 SI 速度/密度/子波；返回 [炮, 时间, 道] 压力。支持按炮分批防止大边界 OOM。"""
    n_shots = len(data["source_x"])
    if batch_shots is None or batch_shots >= n_shots:
        model = imaging.make_model(velocity, data["rho"], config, device, trainable=False)
        survey = imaging.make_survey(data, config, wavelet)
        prop = make_propagator_compat(model, survey, device, config)
        with torch.no_grad():
            pressure = prop.forward(checkpoint_segments=0)["p"].cpu().numpy()
        del model, survey, prop
        if not np.isfinite(pressure).all():
            raise RuntimeError("正演压力包含非有限值")
        return pressure
    chunks = []
    for start in range(0, n_shots, batch_shots):
        idx = np.arange(start, min(n_shots, start + batch_shots))
        local = coarse.shard_data(data, idx)
        chunks.append(predict_compat(velocity, local, config, wavelet, device, batch_shots=None))
    return np.concatenate(chunks, axis=0)


def rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(small.rms(a - b) / max(small.rms(b), 1.0e-30))


def waveform_metrics(pred: np.ndarray, ref: np.ndarray, t: np.ndarray, offset_m: np.ndarray, gain: np.ndarray) -> dict:
    late_mask = t >= 4.8
    far_mask = offset_m >= 4000.0
    g = gain[None, :, None]
    out = dict(
        full_rel_rms=rel_rms(pred, ref),
        late_4p8_6s_rel_rms=rel_rms(pred[:, late_mask, :], ref[:, late_mask, :]),
        weighted_l2_rel_rms=rel_rms(pred * g, ref * g),
        far_offset_rel_rms=rel_rms(pred.transpose(0, 2, 1)[far_mask], ref.transpose(0, 2, 1)[far_mask]),
        far_late_rel_rms=rel_rms(
            pred[:, late_mask, :].transpose(0, 2, 1)[far_mask],
            ref[:, late_mask, :].transpose(0, 2, 1)[far_mask],
        ),
        max_abs_diff=float(np.max(np.abs(pred - ref))),
        finite=bool(np.isfinite(pred).all()),
    )
    return out


def run_waveform_qc(device: str) -> dict:
    torch.cuda.set_device(device)
    t0 = time.perf_counter()
    data, config = inc.load_data(inc.ROOT)
    hd_data, _ = hd.load_data(hd.ROOT)

    shot_idx = np.array([0, 20, 39])
    local = coarse.shard_data(data, shot_idx)
    t = data["t"]
    gain = inc.late_gain(t)
    offsets = local["offset_m"]

    models = {
        "truth": data["vp_true"],
        "start_ws": data["vp_start_dip_ws_duot"],
        "upper_4800": np.full_like(data["vp_true"], 4800.0),
    }
    wavelets = {
        "8": data["wavelet_8"],
        "11": data["wavelet_11"],
        "3": hd_data["wavelet_3"],  # 低频压力测试
    }

    # 1) 厚参考解收敛检查（old320 vs split120 vs split160）
    ref_cfgs = {
        "old_320": dict(config, abc_type="PML", nabc=320, pml_power=2, pml_reflection=1.0e-6),
        "split_120": dict(config, abc_type="split_pml", nabc=120),
        "split_160": dict(config, abc_type="split_pml", nabc=160),
    }
    refs = {}
    for rname, rcfg in ref_cfgs.items():
        for mname, vel in models.items():
            for band, wav in wavelets.items():
                refs[(rname, mname, band)] = predict_compat(vel, local, rcfg, wav, device)
    torch.cuda.empty_cache()

    ref_convergence = {}
    for mname in models:
        for band in ("8", "11", "3"):
            ref_convergence[f"{mname}_{band}Hz"] = dict(
                split120_vs_split160_full=rel_rms(refs[("split_120", mname, band)], refs[("split_160", mname, band)]),
                split120_vs_split160_late=rel_rms(
                    refs[("split_120", mname, band)][:, t >= 4.8, :],
                    refs[("split_160", mname, band)][:, t >= 4.8, :],
                ),
                split160_vs_old320_full=rel_rms(refs[("split_160", mname, band)], refs[("old_320", mname, band)]),
                split160_vs_old320_late=rel_rms(
                    refs[("split_160", mname, band)][:, t >= 4.8, :],
                    refs[("old_320", mname, band)][:, t >= 4.8, :],
                ),
            )
    print("[Part A] 参考解收敛检查完成:", json.dumps(ref_convergence, indent=2), flush=True)

    # 2) 候选边界测试（先 32，再 24 / 40 / 48，另附 old 160 对比）
    candidate_specs = [
        ("split_32", dict(config, abc_type="split_pml", nabc=32)),
        ("split_24", dict(config, abc_type="split_pml", nabc=24)),
        ("split_40", dict(config, abc_type="split_pml", nabc=40)),
        ("split_48", dict(config, abc_type="split_pml", nabc=48)),
        ("old_160_p4", dict(config, abc_type="PML", nabc=160, pml_power=4, pml_reflection=1.0e-6)),
    ]
    candidates_6s = {}
    for cname, ccfg in candidate_specs:
        vs_old320 = {}
        vs_sp160 = {}
        tails = {}
        for mname, vel in models.items():
            for band, wav in wavelets.items():
                pred = predict_compat(vel, local, ccfg, wav, device)
                key = f"{mname}_{band}Hz"
                vs_old320[key] = waveform_metrics(pred, refs[("old_320", mname, band)], t, offsets, gain)
                vs_sp160[key] = waveform_metrics(pred, refs[("split_160", mname, band)], t, offsets, gain)
                if mname == "upper_4800":
                    tails[f"{band}Hz"] = float(
                        small.rms(pred[:, -100:, :]) / max(small.rms(pred[:, : config["nt"] // 2, :]), 1.0e-30)
                    )
        # 8/11 Hz 正式门槛（沿用历史 1% 全炮集 + 尾波 <1%）
        formal_keys = [f"{m}_{b}Hz" for m in models for b in ("8", "11")]
        max_full_8_11 = max(vs_old320[k]["full_rel_rms"] for k in formal_keys)
        max_late_8_11 = max(vs_old320[k]["late_4p8_6s_rel_rms"] for k in formal_keys)
        max_w_8_11 = max(vs_old320[k]["weighted_l2_rel_rms"] for k in formal_keys)
        max_far_8_11 = max(vs_old320[k]["far_offset_rel_rms"] for k in formal_keys)
        max_far_late_8_11 = max(vs_old320[k]["far_late_rel_rms"] for k in formal_keys)
        max_tail_8_11 = max(tails["8Hz"], tails["11Hz"])
        max_full_3 = max(vs_sp160[f"{m}_3Hz"]["full_rel_rms"] for m in models)
        summary_row = dict(
            abc_type=ccfg["abc_type"],
            nabc=ccfg["nabc"],
            max_full_8_11_vs_old320=max_full_8_11,
            max_late_4p8_6s_8_11_vs_old320=max_late_8_11,
            max_weighted_l2_8_11_vs_old320=max_w_8_11,
            max_far_8_11_vs_old320=max_far_8_11,
            max_far_late_8_11_vs_old320=max_far_late_8_11,
            max_tail_8_11=max_tail_8_11,
            max_full_3Hz_vs_sp160=max_full_3,
            tail_3Hz=tails["3Hz"],
            passed_historical_1pct=bool(max_full_8_11 < 0.01 and max_tail_8_11 < 0.01),
            passed_strict_weighted_1pct=bool(max_full_8_11 < 0.01 and max_w_8_11 < 0.01 and max_tail_8_11 < 0.01),
            tails=tails,
            vs_old320=vs_old320,
            vs_split160=vs_sp160,
        )
        candidates_6s[cname] = summary_row
        print(
            f"[Part A][6s] {cname:10s} | full(8/11)={100*max_full_8_11:.3f}% | "
            f"late4.8-6s={100*max_late_8_11:.3f}% | wL2={100*max_w_8_11:.3f}% | "
            f"far={100*max_far_8_11:.3f}% | far_late={100*max_far_late_8_11:.3f}% | "
            f"tail={100*max_tail_8_11:.4f}% | 3Hz_full={100*max_full_3:.3f}%",
            flush=True,
        )

    # 3) 9 s 延拓记录复验（nt=6000，对应 S3 9 s 几何诊断）
    nt9 = 6000
    t9 = np.arange(nt9, dtype=np.float64) * config["dt_s"]
    cfg9 = dict(config, nt=nt9)
    wav9 = {
        b: np.pad(wavelets[b], (0, nt9 - len(wavelets[b]))) for b in ("8", "11")
    }
    models9 = {"truth": models["truth"], "upper_4800": models["upper_4800"]}
    refs9 = {}
    for rname, rnabc in (("split_120", 120), ("split_160", 160)):
        rcfg = dict(cfg9, abc_type="split_pml", nabc=rnabc)
        for mname, vel in models9.items():
            for band in ("8", "11"):
                refs9[(rname, mname, band)] = predict_compat(vel, local, rcfg, wav9[band], device)

    ref9_conv = {
        f"{m}_{b}Hz": dict(
            full_0_9s=rel_rms(refs9[("split_120", m, b)], refs9[("split_160", m, b)]),
            late_6_9s=rel_rms(refs9[("split_120", m, b)][:, t9 >= 6.0, :], refs9[("split_160", m, b)][:, t9 >= 6.0, :]),
        )
        for m in models9
        for b in ("8", "11")
    }
    candidates_9s = {}
    for nabc in (32, 24, 40, 48):
        cname = f"split_{nabc}"
        ccfg = dict(cfg9, abc_type="split_pml", nabc=nabc)
        rec = {}
        for mname, vel in models9.items():
            for band in ("8", "11"):
                pred = predict_compat(vel, local, ccfg, wav9[band], device)
                ref = refs9[("split_160", mname, band)]
                key = f"{mname}_{band}Hz"
                rec[key] = dict(
                    full_0_9s_rel_rms=rel_rms(pred, ref),
                    late_6_9s_rel_rms=rel_rms(pred[:, t9 >= 6.0, :], ref[:, t9 >= 6.0, :]),
                    far_6_9s_rel_rms=rel_rms(
                        pred[:, t9 >= 6.0, :].transpose(0, 2, 1)[offsets >= 4000.0],
                        ref[:, t9 >= 6.0, :].transpose(0, 2, 1)[offsets >= 4000.0],
                    ),
                    tail_ratio_9s=float(small.rms(pred[:, -100:, :]) / max(small.rms(pred[:, :2000, :]), 1.0e-30)),
                    finite=bool(np.isfinite(pred).all()),
                )
        max_full = max(v["full_0_9s_rel_rms"] for v in rec.values())
        max_late = max(v["late_6_9s_rel_rms"] for v in rec.values())
        max_tail = max(rec[f"upper_4800_{b}Hz"]["tail_ratio_9s"] for b in ("8", "11"))
        candidates_9s[cname] = dict(
            nabc=nabc,
            max_full_0_9s=max_full,
            max_late_6_9s=max_late,
            max_upper_tail_9s=max_tail,
            details=rec,
        )
        print(
            f"[Part A][9s] {cname:10s} | full(0-9s)={100*max_full:.3f}% | late(6-9s)={100*max_late:.3f}% | upper_tail={100*max_tail:.4f}%",
            flush=True,
        )

    payload = dict(
        seconds=round(time.perf_counter() - t0, 2),
        device=device,
        test_shots=shot_idx.tolist(),
        reference_convergence_6s=ref_convergence,
        candidates_6s=candidates_6s,
        reference_convergence_9s=ref9_conv,
        candidates_9s=candidates_9s,
    )
    small.save_json(OUT_DIR / "waveform_qc.json", payload)
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def measure_gradient_compat(velocity, data, config, high, device, segments, batch_shots=None):
    """计算全 40 炮 LateWeightedL2 原始物理 Vp 数据梯度；支持炮分批严格求和（L2 为纯求和）。"""
    torch.cuda.set_device(device)
    n_shots = len(data["source_x"])
    if batch_shots is None or batch_shots >= n_shots:
        batches = [np.arange(n_shots)]
    else:
        batches = [np.arange(s, min(n_shots, s + batch_shots)) for s in range(0, n_shots, batch_shots)]

    gain_t = torch.as_tensor(inc.late_gain(data["t"]), device=device)
    loss_fn = LateWeightedL2(config["dt_s"], gain_t)
    total_loss = 0.0
    grad_sum = np.zeros_like(velocity, dtype=np.float64)
    illum_sum = np.zeros_like(velocity, dtype=np.float64)

    for idx in batches:
        local = coarse.shard_data(data, idx)
        model = ScaledGrid(velocity, data["rho"], config, inc.depth_scale(config), device)
        survey = imaging.make_survey(local, config, data[f"wavelet_{high}"])
        prop = make_propagator_compat(model, survey, device, config)
        out = prop.forward(checkpoint_segments=segments)
        obs = torch.as_tensor(data[f"p_{high}"][idx], device=device)
        loss = loss_fn.forward(out["p"], obs)
        loss.backward()
        total_loss += float(loss.detach().cpu())
        grad_sum += model.vp.grad.detach().cpu().numpy().astype(np.float64)
        illum_sum += out["forward_wavefield_p"].detach().cpu().numpy().astype(np.float64)
        del model, survey, prop, out, obs, loss
        gc.collect()
        torch.cuda.empty_cache()

    return total_loss, grad_sum.astype(np.float32), illum_sum.astype(np.float32)


def compare_gradients(g_cand: np.ndarray, g_ref: np.ndarray, x_m: np.ndarray, z_m: np.ndarray) -> dict:
    nz, nx = g_ref.shape
    center_x = (x_m >= 7000.0) & (x_m < 11000.0)
    side_x = np.zeros(nx, dtype=bool)
    side_x[:8] = True
    side_x[-8:] = True

    regions = {
        "full": np.ones((nz, nx), dtype=bool),
        "center": np.broadcast_to(center_x[None, :], (nz, nx)),
        "shallow_500_1500": np.ix_((z_m >= 500.0) & (z_m < 1500.0), center_x),
        "middle_1500_2500": np.ix_((z_m >= 1500.0) & (z_m < 2500.0), center_x),
        "deep_2500_3500": np.ix_(z_m >= 2500.0, center_x),
        "bottom500_full_3000_3500": np.ix_(z_m >= 3000.0, np.ones(nx, dtype=bool)),
        "bottom500_center_3000_3500": np.ix_(z_m >= 3000.0, center_x),
        "bottom10_rows": np.ix_(np.arange(nz) >= nz - 10, np.ones(nx, dtype=bool)),
        "side_8_cols": np.broadcast_to(side_x[None, :], (nz, nx)),
    }
    res = {}
    for rname, mask in regions.items():
        a = g_cand[mask].astype(np.float64).ravel()
        b = g_ref[mask].astype(np.float64).ravel()
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        cos = float(np.dot(a, b) / max(na * nb, 1.0e-30))
        rel = float(np.linalg.norm(a - b) / max(nb, 1.0e-30))
        res[rname] = dict(
            rel_l2_error=rel,
            cosine_similarity=cos,
            rms_ratio_cand_over_ref=float(na / max(nb, 1.0e-30)),
        )
    return res


def central_diff_checks(velocity, gradient, data, config, device) -> dict:
    """在 4 个空间区域方向上验证自动微分方向导数（含底部 10 行与近侧边 8 列）。"""
    nz, nx = gradient.shape
    gain_t = torch.as_tensor(inc.late_gain(data["t"]), device=device)
    loss_fn = LateWeightedL2(config["dt_s"], gain_t)
    obs_t = torch.as_tensor(data["p_11"], device=device)

    masks = {
        "interior": np.zeros((nz, nx), dtype=bool),
        "bottom_10": np.zeros((nz, nx), dtype=bool),
        "side_8": np.zeros((nz, nx), dtype=bool),
        "full_domain": np.ones((nz, nx), dtype=bool),
    }
    masks["interior"][20:-10, 8:-8] = True
    masks["bottom_10"][nz - 10 :, :] = True
    masks["side_8"][:, :8] = True
    masks["side_8"][:, -8:] = True

    checks = {}
    step = 1.0
    for name, mask in masks.items():
        direction = np.zeros_like(gradient, dtype=np.float32)
        direction[mask] = gradient[mask]
        peak = float(np.abs(direction).max())
        direction /= max(peak, 1.0e-30)
        analytic = float(np.sum(gradient.astype(np.float64) * direction.astype(np.float64)))
        vals = []
        for sign in (-1.0, 1.0):
            vel_pert = (velocity + sign * step * direction).astype(np.float32)
            pred = predict_compat(vel_pert, data, config, data["wavelet_11"], device)
            val = float(loss_fn.forward(torch.as_tensor(pred, device=device), obs_t).detach().cpu())
            vals.append(val)
        numerical = (vals[1] - vals[0]) / (2.0 * step)
        rel_err = abs(numerical - analytic) / max(abs(analytic), 1.0e-30)
        checks[name] = dict(
            autodiff=analytic,
            finite_difference=numerical,
            relative_error=rel_err,
            step_m_s=step,
            passed=bool(np.isfinite(rel_err) and rel_err < 0.01),
        )
        print(f"[Part B][FD][nabc={config['nabc']}] {name:11s}: rel_err={100*rel_err:.4f}% (pass={checks[name]['passed']})", flush=True)
    return checks


def run_gradient_qc(ref_grad_pack: tuple, device: str) -> dict:
    torch.cuda.set_device(device)
    t0 = time.perf_counter()
    data, config = inc.load_data(inc.ROOT)
    start_vp = data["vp_start_dip_ws_duot"]
    ref_loss, ref_grad, ref_illum = ref_grad_pack

    results = dict(
        old_160_loss=ref_loss,
        candidates={},
    )
    for nabc in (32, 40):
        ccfg = dict(config, abc_type="split_pml", nabc=nabc)
        t_g = time.perf_counter()
        loss_val, cand_grad, cand_illum = measure_gradient_compat(
            start_vp, data, ccfg, 11, device, segments=12, batch_shots=40
        )
        g_sec = time.perf_counter() - t_g
        fd_checks = central_diff_checks(start_vp, cand_grad, data, ccfg, device)
        consistency = compare_gradients(cand_grad, ref_grad, data["x_m"], data["z_m"])
        illum_rel = float(
            np.linalg.norm(cand_illum.astype(np.float64) - ref_illum.astype(np.float64))
            / max(np.linalg.norm(ref_illum.astype(np.float64)), 1.0e-30)
        )
        results["candidates"][f"split_{nabc}"] = dict(
            nabc=nabc,
            loss=loss_val,
            loss_rel_diff_vs_old160=abs(loss_val - ref_loss) / max(abs(ref_loss), 1.0e-30),
            grad_seconds=round(g_sec, 2),
            illumination_rel_l2=illum_rel,
            finite_difference=fd_checks,
            all_fd_passed=all(v["passed"] for v in fd_checks.values()),
            gradient_consistency_vs_old160=consistency,
        )
        b500 = consistency["bottom500_center_3000_3500"]
        full_c = consistency["full"]
        print(
            f"[Part B][Grad] split_{nabc} | full_rel={100*full_c['rel_l2_error']:.3f}% cos={full_c['cosine_similarity']:.6f} | "
            f"bottom500_center_rel={100*b500['rel_l2_error']:.3f}% cos={b500['cosine_similarity']:.6f} ratio={b500['rms_ratio_cand_over_ref']:.4f}",
            flush=True,
        )

    results["seconds"] = round(time.perf_counter() - t0, 2)
    small.save_json(OUT_DIR / "gradient_qc.json", results)
    return results


def bench_update_worker(abc_type: str, nabc: int, batch_size: int, segments: int, device: str, out_file: Path):
    """独立子进程：同口径完整 FWI 更新（ScaledGrid + DepthTaperTV + PhysicalIllumination + Adam）。"""
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    data, config = inc.load_data(inc.ROOT)
    qc = inc.read_json(inc.ROOT / "fast_qc/summary.json")
    cfg = dict(config, abc_type=abc_type, nabc=nabc)
    if abc_type.lower() == "pml":
        cfg["pml_power"] = 4
        cfg["pml_reflection"] = 1.0e-6

    start_vp = data["vp_start_dip_ws_duot"]
    model = ScaledGrid(start_vp, data["rho"], cfg, inc.depth_scale(cfg), device)
    survey = imaging.make_survey(data, cfg, data["wavelet_11"])
    obs = imaging.SeismicData(survey)
    obs.data = {"p": data["p_11"]}
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr_start"])
    optimizer.register_step_post_hook(model.after_update)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
    gain = torch.as_tensor(inc.late_gain(data["t"]), device=device)

    fwi = coarse.DistributedScaledFWI(
        propagator=make_propagator_compat(model, survey, device, cfg),
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=LateWeightedL2(cfg["dt_s"], gain),
        obs_data=obs,
        gradient_processor=inc.PhysicalIllumination(cfg),
        regularization_fn=inc.DepthTaperTV(cfg, qc["tv_weights"]["11"]["final_weight"]),
        regularization_weights_x=[0.25, 0.0],
        regularization_weights_z=[0.25, 0.0],
        waveform_normalize=False,
        cache_result=True,
        cache_result_epoch=1,
    )

    durations = []
    peak_alloc = 0
    peak_res = 0
    for idx in range(3):  # 1 warmup + 2 measured
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        fwi.forward(iteration=1, start_iter=idx, batch_size=batch_size, checkpoint_segments=segments)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated(device))
        peak_res = max(peak_res, torch.cuda.max_memory_reserved(device))
        if idx > 0:
            durations.append(dt)
        for field in ("iter_vp", "iter_rho", "iter_loss", "cache_iter_index", "iter_vp_grad"):
            getattr(fwi, field).clear()
        print(f"[Part C] {abc_type}_{nabc} bs={batch_size} ck={segments} step={idx} {dt:.2f}s alloc={peak_alloc/2**30:.2f}GiB", flush=True)

    payload = dict(
        status="ok",
        abc_type=abc_type,
        nabc=nabc,
        batch_size=batch_size,
        checkpoint_segments=segments,
        device=device,
        gpu_name=torch.cuda.get_device_name(device),
        seconds_per_iteration=float(np.median(durations)),
        measured_durations=durations,
        peak_allocated_bytes=int(peak_alloc),
        peak_allocated_gib=round(peak_alloc / (1024**3), 3),
        peak_reserved_gib=round(peak_res / (1024**3), 3),
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def run_update_bench(device: str) -> list:
    specs = [
        ("split_pml", 32, 40, 12),
        ("split_pml", 40, 40, 12),
        ("PML", 160, 40, 12),
    ]
    results = []
    for abc_type, nabc, bs, ck in specs:
        tag = f"{abc_type}_{nabc}_bs{bs}_ck{ck}"
        out_file = OUT_DIR / "bench" / f"{tag}.json"
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--bench-worker", "--abc-type", abc_type, "--nabc", str(nabc),
            "--batch-size", str(bs), "--checkpoint-segments", str(ck),
            "--device", device, "--out-file", str(out_file),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0 and out_file.is_file():
            r = json.loads(out_file.read_text())
            results.append(r)
            print(f"[Part C][OK ] {tag}: {r['seconds_per_iteration']:.2f} s/it, {r['peak_allocated_gib']:.2f} GiB (res {r['peak_reserved_gib']:.2f} GiB)", flush=True)
        else:
            err = (proc.stderr or proc.stdout or "")[-500:]
            is_oom = "OutOfMemoryError" in err or "CUDA out of memory" in err
            r = dict(status="OOM" if is_oom else f"ERR({proc.returncode})", abc_type=abc_type, nabc=nabc, batch_size=bs, checkpoint_segments=ck, error_tail=err.strip())
            results.append(r)
            print(f"[Part C][{r['status']}] {tag}", flush=True)
            if abc_type == "PML" and bs == 40 and ck == 12 and is_oom:
                # 若旧 160 格 bs=40 ck=12 在 23 GB A10 上恰好超 reserved 显存，自动补测 ck=16 同卡全 40 炮对照
                fb_file = OUT_DIR / "bench" / "PML_160_bs40_ck16.json"
                fb_cmd = [
                    sys.executable, "-u", str(Path(__file__).resolve()),
                    "--bench-worker", "--abc-type", "PML", "--nabc", "160",
                    "--batch-size", "40", "--checkpoint-segments", "16",
                    "--device", device, "--out-file", str(fb_file),
                ]
                fb = subprocess.run(fb_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if fb.returncode == 0 and fb_file.is_file():
                    r2 = json.loads(fb_file.read_text())
                    results.append(r2)
                    print(f"[Part C][OK ] PML_160_bs40_ck16 (fallback): {r2['seconds_per_iteration']:.2f} s/it, {r2['peak_allocated_gib']:.2f} GiB", flush=True)
    small.save_json(OUT_DIR / "update_bench.json", dict(device=device, results=results))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-bench", action="store_true")
    parser.add_argument("--bench-worker", action="store_true")
    parser.add_argument("--abc-type", default="split_pml")
    parser.add_argument("--nabc", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--checkpoint-segments", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    if args.bench_worker:
        bench_update_worker(args.abc_type, args.nabc, args.batch_size, args.checkpoint_segments, args.device, args.out_file)
        return
    if args.only_bench:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        run_update_bench(args.device)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    print(f"[verify_20m_split_pml] 启动全套验收，输出目录：{OUT_DIR}", flush=True)

    # 并行启动：cuda:0 跑 Part A（波形与 9 s 复验），cuda:1 同步算旧 160 格 40 炮参考梯度
    data, config = inc.load_data(inc.ROOT)
    old_cfg = dict(config, abc_type="PML", nabc=160, pml_power=4, pml_reflection=1.0e-6)
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_wave = ex.submit(run_waveform_qc, "cuda:0")
        fut_refg = ex.submit(
            measure_gradient_compat, data["vp_start_dip_ws_duot"], data, old_cfg, 11, "cuda:1", 12, 20
        )
        wave_res = fut_wave.result()
        ref_grad_pack = fut_refg.result()

    print("[verify_20m_split_pml] Part A 与旧 160 格参考梯度完成，开始 Part B（split_pml 梯度与 4 向中心差分）...", flush=True)
    grad_res = run_gradient_qc(ref_grad_pack, "cuda:0")

    print("[verify_20m_split_pml] Part B 完成，开始 Part C（同一块 A10 cuda:0 完整 FWI 更新 1:1 测速）...", flush=True)
    bench_res = run_update_bench("cuda:0")

    summary = dict(
        total_seconds=round(time.perf_counter() - t_all, 2),
        waveform_qc=str(OUT_DIR / "waveform_qc.json"),
        gradient_qc=str(OUT_DIR / "gradient_qc.json"),
        update_bench=str(OUT_DIR / "update_bench.json"),
    )
    small.save_json(OUT_DIR / "summary.json", summary)
    print(f"[verify_20m_split_pml] 全部验收完成，总耗时 {summary['total_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
