"""执行 S1a（Deepwave 主线）六类受控机理消融、数值精度与优化诊断实验（双卡并行 + 高吞吐向量化版）。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

import common_s1a as c

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _eval_shift_scan(
    loss_fn,
    base_wavelet: torch.Tensor,
    taper: torch.Tensor,
    obs: torch.Tensor,
    shifts: np.ndarray,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """批量向量化扫描一维时间偏移，返回精确损失与 autograd 走时梯度 dL/d(dt)。"""
    n = len(shifts)
    dt_vec = torch.tensor(shifts, device=device, dtype=dtype, requires_grad=True)
    syn = (c.shift_trace(base_wavelet, dt_vec) * taper).unsqueeze(-1)
    obs_b = obs.expand(n, -1, -1)
    vals = loss_fn(syn, obs_b).squeeze(-1)
    (grads,) = torch.autograd.grad(vals.sum(), dt_vec)
    return (
        vals.detach().cpu().numpy().astype(np.float64),
        grads.detach().cpu().numpy().astype(np.float64),
    )


def run_exp1(device: torch.device) -> dict:
    """实验 1：单事件纯时移（2.5–8.5 Hz 与 2.5–15 Hz）、频点覆盖敏感性与极性反转。"""
    t0 = time.perf_counter()
    base_8p5, taper, stats_8p5 = c.load_frozen_wavelet("8p5", device=device, dtype=torch.float32)
    base_15, _, stats_15 = c.load_frozen_wavelet("15", device=device, dtype=torch.float32)
    obs_8p5 = base_8p5.view(1, -1, 1)
    obs_15 = base_15.view(1, -1, 1)

    suite_8p5 = c.AblationLossSuite("8p5", device=device, dtype=torch.float32, chunk_size=2048, bin10_chunk_size=256)
    suite_15 = c.AblationLossSuite("15", device=device, dtype=torch.float32, chunk_size=2048, bin10_chunk_size=256)

    shifts_global = np.round(np.linspace(-1.0, 1.0, 401), 6)
    shifts_fine = np.round(np.linspace(-0.06, 0.06, 61), 6)

    methods_8p5 = [
        "M1", "M2", "M3a", "M3b_bin69", "M3b_bin10",
        "M4", "M5", "M6a", "M6b", "M7_0.17", "M7_0.35", "M7_0.86",
    ]
    res_8p5_g, res_8p5_f, metrics_8p5 = {}, {}, {}
    for m in methods_8p5:
        fn = lambda s, o, m=m: suite_8p5.trace_loss(m, s, o)
        lg, gg = _eval_shift_scan(fn, base_8p5, taper, obs_8p5, shifts_global, device=device, dtype=torch.float32)
        lf, gf = _eval_shift_scan(fn, base_8p5, taper, obs_8p5, shifts_fine, device=device, dtype=torch.float32)
        res_8p5_g[m] = (lg, gg)
        res_8p5_f[m] = (lf, gf)
        met = c.analyze_1d_curve(shifts_global, lg, gg, t0_period_s=stats_8p5["T_centroid_s"])
        met_fine = c.analyze_1d_curve(shifts_fine, lf, gf, t0_period_s=stats_8p5["T_centroid_s"])
        met["fine_curvature_0p02_s2"] = met_fine["curvature_0p02_s2"]
        met["fine_curvature_0p05_s2"] = met_fine["curvature_0p05_s2"]
        met["fine_grad_at_pos_0p02"] = met_fine["grad_at_pos_0p02"]
        met["fine_grad_at_pos_0p05"] = met_fine["grad_at_pos_0p05"]
        metrics_8p5[m] = met

    methods_15 = ["M1", "M2", "M3a", "M3b_bin69", "M4", "M5", "M6a", "M6b", "M7_0.35"]
    res_15_g, res_15_f, metrics_15 = {}, {}, {}
    for m in methods_15:
        fn = lambda s, o, m=m: suite_15.trace_loss(m, s, o)
        lg, gg = _eval_shift_scan(fn, base_15, taper, obs_15, shifts_global, device=device, dtype=torch.float32)
        lf, gf = _eval_shift_scan(fn, base_15, taper, obs_15, shifts_fine, device=device, dtype=torch.float32)
        res_15_g[m] = (lg, gg)
        res_15_f[m] = (lf, gf)
        met = c.analyze_1d_curve(shifts_global, lg, gg, t0_period_s=stats_15["T_centroid_s"])
        met_fine = c.analyze_1d_curve(shifts_fine, lf, gf, t0_period_s=stats_15["T_centroid_s"])
        met["fine_curvature_0p02_s2"] = met_fine["curvature_0p02_s2"]
        met["fine_curvature_0p05_s2"] = met_fine["curvature_0p05_s2"]
        metrics_15[m] = met

    freq_axis = np.linspace(0.5, 12.0, 461)

    def _morlet_amp_sq(freqs_hz: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        per_band = []
        for f0 in freqs_hz:
            bw = f0 / 4.0
            dc = np.exp(-0.5 * (f0 / bw) ** 2)
            resp = np.exp(-0.5 * ((freq_axis - f0) / bw) ** 2) - dc * np.exp(-0.5 * (freq_axis / bw) ** 2)
            per_band.append(resp ** 2)
        arr = np.stack(per_band, axis=0)
        return arr, arr.mean(axis=0)

    pb_def, mean_def = _morlet_amp_sq((4.4, 6.4, 8.0))
    pb_low, mean_low = _morlet_amp_sq((2.8, 4.8, 7.2))
    pb_mid, mean_mid = _morlet_amp_sq((3.0, 5.0, 7.5))

    wav_np = base_8p5.detach().cpu().numpy().astype(np.float64)
    w_freqs = np.fft.rfftfreq(c.NT, d=c.DT_S)
    w_pow = np.abs(np.fft.rfft(wav_np)) ** 2
    band_low_mask = (w_freqs >= 2.5) & (w_freqs <= 3.5)
    e_low_in = float(w_pow[band_low_mask].sum())

    def _retention_stats(freqs_hz: tuple[float, ...]) -> dict:
        out_pow_list = []
        for f0 in freqs_hz:
            bw = f0 / 4.0
            dc = np.exp(-0.5 * (f0 / bw) ** 2)
            resp = np.exp(-0.5 * ((w_freqs - f0) / bw) ** 2) - dc * np.exp(-0.5 * (w_freqs / bw) ** 2)
            resp[0] = 0.0
            out_pow_list.append(w_pow * (resp ** 2))
        mean_out = np.mean(out_pow_list, axis=0)
        e_low_out = float(mean_out[band_low_mask].sum())
        e_tot_out = float(mean_out[w_freqs > 0].sum())
        fmin = min(freqs_hz)
        bw_min = fmin / 4.0
        dc_min = math.exp(-0.5 * (fmin / bw_min) ** 2)
        amp_2p5 = math.exp(-0.5 * ((2.5 - fmin) / bw_min) ** 2) - dc_min * math.exp(-0.5 * (2.5 / bw_min) ** 2)
        amp_3p0 = math.exp(-0.5 * ((3.0 - fmin) / bw_min) ** 2) - dc_min * math.exp(-0.5 * (3.0 / bw_min) ** 2)
        return {
            "min_band_amp_at_2p5hz": amp_2p5,
            "min_band_energy_at_2p5hz": amp_2p5 ** 2,
            "min_band_amp_at_3p0hz": amp_3p0,
            "min_band_energy_at_3p0hz": amp_3p0 ** 2,
            "band_2p5_3p5_retention_vs_input": e_low_out / max(e_low_in, 1e-30),
            "band_2p5_3p5_share_of_scattered_energy": e_low_out / max(e_tot_out, 1e-30),
        }

    ws_low_fixed, p_low_fixed = c.make_canonical_ws(
        "8p5",
        ws_overrides={"frequencies": (2.8, 4.8, 7.2), "J": suite_8p5.params_m5["J"],
                      "epsilon": suite_8p5.params_m5["epsilon"], "rho": suite_8p5.params_m5["rho"],
                      "time_bin": suite_8p5.params_m5["time_bin"], "chunk_size": 2048},
        device=device,
        dtype=torch.float32,
    )
    ws_low_recal, p_low_recal = c.make_canonical_ws(
        (2.8, 4.8, 7.2), ws_overrides={"frequencies": (2.8, 4.8, 7.2), "chunk_size": 2048},
        device=device, dtype=torch.float32,
    )
    ws_mid_recal, p_mid_recal = c.make_canonical_ws(
        (3.0, 5.0, 7.5), ws_overrides={"frequencies": (3.0, 5.0, 7.5), "chunk_size": 2048},
        device=device, dtype=torch.float32,
    )
    perband_inst, perband_specs = c.build_perband_matched_ws((2.8, 4.8, 7.2), device=device, dtype=torch.float32)
    for w_i in perband_inst:
        w_i.chunk_size = 2048

    freq_variants = {
        "M5_default_4p4_6p4_8p0": (lambda s, o: suite_8p5.trace_loss("M5", s, o), (4.4, 6.4, 8.0), suite_8p5.params_m5),
        "M5_lowfreq_fixed_2p8_4p8_7p2": (lambda s, o: ws_low_fixed.trace_losses(s, o), (2.8, 4.8, 7.2), p_low_fixed),
        "M5_lowfreq_recal_2p8_4p8_7p2": (lambda s, o: ws_low_recal.trace_losses(s, o), (2.8, 4.8, 7.2), p_low_recal),
        "M5_mid_recal_3p0_5p0_7p5": (lambda s, o: ws_mid_recal.trace_losses(s, o), (3.0, 5.0, 7.5), p_mid_recal),
        "M5_perband_matched_2p8_4p8_7p2": (lambda s, o: c.eval_perband_ws(perband_inst, s, o), (2.8, 4.8, 7.2), perband_specs),
    }

    base_lowpulse = c.make_bandlimited_pulse(2.5, 3.5, device=device, dtype=torch.float32)
    obs_lowpulse = base_lowpulse.view(1, -1, 1)
    T_lowpulse = 1.0 / 3.0

    freq_comp_8p5, freq_comp_low, freq_metrics = {}, {}, {}
    for name, (fn, f_tuple, spec) in freq_variants.items():
        l85, g85 = _eval_shift_scan(fn, base_8p5, taper, obs_8p5, shifts_global, device=device, dtype=torch.float32)
        llp, glp = _eval_shift_scan(fn, base_lowpulse, taper, obs_lowpulse, shifts_global, device=device, dtype=torch.float32)
        freq_comp_8p5[name] = (l85, g85)
        freq_comp_low[name] = (llp, glp)
        m85 = c.analyze_1d_curve(shifts_global, l85, g85, t0_period_s=stats_8p5["T_centroid_s"])
        mlp = c.analyze_1d_curve(shifts_global, llp, glp, t0_period_s=T_lowpulse)
        freq_metrics[name] = {
            "frequencies_hz": list(f_tuple),
            "params": spec if isinstance(spec, list) else {k: list(v) if isinstance(v, tuple) else v for k, v in spec.items()},
            "retention": _retention_stats(f_tuple),
            "band_8p5_metrics": m85,
            "lowpulse_2p5_3p5_metrics": mlp,
        }

    shifts_pol = np.round(np.linspace(-0.10, 0.10, 41), 6)
    polarity_summary = {}
    polarity_curves = {}
    for m in ["M1", "M2", "M3a", "M3b_bin69", "M4", "M5", "M6a", "M6b", "M7_0.17", "M7_0.35", "M7_0.86"]:
        fn = lambda s, o, m=m: suite_8p5.trace_loss(m, s, o)
        syn_pos = obs_8p5.clone().detach().requires_grad_(True)
        val_pos = fn(syn_pos, obs_8p5).sum()
        syn_neg = (-obs_8p5).clone().detach().requires_grad_(True)
        val_neg = fn(syn_neg, obs_8p5).sum()
        (g_neg,) = torch.autograd.grad(val_neg, syn_neg)
        lp, gp = _eval_shift_scan(fn, -base_8p5, taper, obs_8p5, shifts_pol, device=device, dtype=torch.float32)
        polarity_curves[m] = (lp, gp)
        polarity_summary[m] = {
            "loss_plus_obs": float(val_pos.item()),
            "loss_minus_obs": float(val_neg.item()),
            "delta_loss_polarity": float(val_neg.item() - val_pos.item()),
            "grad_norm_at_minus_obs": float(g_neg.norm().item()),
            "min_over_pol_scan": float(np.min(lp)),
            "shift_at_pol_scan_min": float(shifts_pol[int(np.argmin(lp))]),
        }

    np.savez(
        OUT_DIR / "exp1_timeshift.npz",
        shifts_global=shifts_global,
        shifts_fine=shifts_fine,
        shifts_pol=shifts_pol,
        freq_axis=freq_axis,
        morlet_mean_def=mean_def,
        morlet_mean_low=mean_low,
        morlet_mean_mid=mean_mid,
        morlet_pb_def=pb_def,
        morlet_pb_low=pb_low,
        **{f"b85_g_loss_{m}": v[0] for m, v in res_8p5_g.items()},
        **{f"b85_g_grad_{m}": v[1] for m, v in res_8p5_g.items()},
        **{f"b85_f_loss_{m}": v[0] for m, v in res_8p5_f.items()},
        **{f"b85_f_grad_{m}": v[1] for m, v in res_8p5_f.items()},
        **{f"b15_g_loss_{m}": v[0] for m, v in res_15_g.items()},
        **{f"b15_g_grad_{m}": v[1] for m, v in res_15_g.items()},
        **{f"freq_b85_loss_{k}": v[0] for k, v in freq_comp_8p5.items()},
        **{f"freq_b85_grad_{k}": v[1] for k, v in freq_comp_8p5.items()},
        **{f"freq_low_loss_{k}": v[0] for k, v in freq_comp_low.items()},
        **{f"freq_low_grad_{k}": v[1] for k, v in freq_comp_low.items()},
        **{f"pol_loss_{m}": v[0] for m, v in polarity_curves.items()},
        **{f"pol_grad_{m}": v[1] for m, v in polarity_curves.items()},
    )
    return {
        "elapsed_s": time.perf_counter() - t0,
        "wavelet_8p5_stats": stats_8p5,
        "wavelet_15_stats": stats_15,
        "metrics_8p5": metrics_8p5,
        "metrics_15": metrics_15,
        "freq_coverage": freq_metrics,
        "polarity_reversal": polarity_summary,
    }


def run_exp2(device: torch.device) -> dict:
    """实验 2：纯振幅缩放与非对称性检验（含 pre_trace_normalize 对比与走时梯度耦合）。"""
    t0 = time.perf_counter()
    base_8p5, taper, _ = c.load_frozen_wavelet("8p5", device=device, dtype=torch.float32)
    obs_raw = base_8p5.view(1, -1, 1)
    obs_unit = (base_8p5 / base_8p5.abs().max()).view(1, -1, 1)
    suite = c.AblationLossSuite("8p5", device=device, dtype=torch.float32, chunk_size=2048)

    alphas = np.round(np.linspace(0.2, 3.0, 57), 6)
    n_a = len(alphas)
    variants = [
        ("M1", obs_raw),
        ("M2", obs_raw),
        ("M4", obs_raw),
        ("M5", obs_raw),
        ("M5_no_pre_unit", obs_unit),
        ("M5_no_pre_raw", obs_raw),
        ("M6a", obs_raw),
        ("M6b", obs_raw),
    ]

    summary = {}
    arrays = {"alphas": alphas}
    for name, obs_cur in variants:
        loss_key = "M5_no_pre" if name.startswith("M5_no_pre") else name
        base_cur = obs_cur[0, :, 0]
        obs_b = obs_cur.expand(n_a, -1, -1)

        a_vec = torch.tensor(alphas, device=device, dtype=torch.float32, requires_grad=True)
        syn0 = (a_vec[:, None] * base_cur[None, :]).unsqueeze(-1)
        v0 = suite.trace_loss(loss_key, syn0, obs_b).squeeze(-1)
        (ga,) = torch.autograd.grad(v0.sum(), a_vec)
        l0 = v0.detach().cpu().numpy().astype(np.float64)
        g_alpha = ga.detach().cpu().numpy().astype(np.float64)

        dt_vec = torch.full((n_a,), 0.05, device=device, dtype=torch.float32, requires_grad=True)
        a_const = torch.tensor(alphas, device=device, dtype=torch.float32)[:, None]
        syn_s = (a_const * (c.shift_trace(base_cur, dt_vec) * taper)).unsqueeze(-1)
        vs = suite.trace_loss(loss_key, syn_s, obs_b).squeeze(-1)
        (gt,) = torch.autograd.grad(vs.sum(), dt_vec)
        l_shift = vs.detach().cpu().numpy().astype(np.float64)
        g_shift = gt.detach().cpu().numpy().astype(np.float64)

        g_log_alpha = alphas * g_alpha
        arrays[f"loss0_{name}"] = l0
        arrays[f"grad_alpha_{name}"] = g_alpha
        arrays[f"grad_log_alpha_{name}"] = g_log_alpha
        arrays[f"loss_dt05_{name}"] = l_shift
        arrays[f"grad_dt05_{name}"] = g_shift

        def _at(val):
            idx = int(np.argmin(np.abs(alphas - val)))
            return float(l0[idx]), float(g_alpha[idx]), float(g_log_alpha[idx]), float(g_shift[idx])

        v05, v10, v20 = _at(0.5), _at(1.0), _at(2.0)
        v07, v13 = _at(0.7), _at(1.3)
        idx_opt = int(np.argmin(l0))
        summary[name] = {
            "alpha_opt": float(alphas[idx_opt]),
            "loss_at_opt": float(l0[idx_opt]),
            "loss_at_0p5": v05[0],
            "loss_at_1p0": v10[0],
            "loss_at_2p0": v20[0],
            "asym_ratio_L0p5_over_L2p0": v05[0] / max(v20[0], 1e-18),
            "asym_ratio_L0p7_over_L1p3": v07[0] / max(v13[0], 1e-18),
            "grad_alpha_at_0p5": v05[1],
            "grad_alpha_at_1p0": v10[1],
            "grad_alpha_at_2p0": v20[1],
            "grad_log_alpha_at_0p5": v05[2],
            "grad_log_alpha_at_2p0": v20[2],
            "traveltime_grad_dt05_at_0p5": v05[3],
            "traveltime_grad_dt05_at_1p0": v10[3],
            "traveltime_grad_dt05_at_2p0": v20[3],
            "traveltime_grad_ratio_0p5_over_1p0": v05[3] / max(v10[3], 1e-18),
            "traveltime_grad_ratio_2p0_over_1p0": v20[3] / max(v10[3], 1e-18),
        }

    np.savez(OUT_DIR / "exp2_amplitude.npz", **arrays)
    return {"elapsed_s": time.perf_counter() - t0, "methods": summary}


def run_exp3(device: torch.device) -> dict:
    """实验 3：双事件差异时移、跨事件错配边界与 rho 敏感性扫描。"""
    t0 = time.perf_counter()
    base_8p5, taper, _ = c.load_frozen_wavelet("8p5", device=device, dtype=torch.float32)
    suite = c.AblationLossSuite("8p5", device=device, dtype=torch.float32, chunk_size=2048, bin10_chunk_size=256)
    t1_s = 1.8
    orig_center = 2.5
    e1_obs = c.shift_trace(base_8p5, t1_s - orig_center) * taper

    delta_t2_grid = np.round(np.linspace(-0.8, 0.8, 161), 6)
    n_g = len(delta_t2_grid)
    zero_idx = int(np.argmin(np.abs(delta_t2_grid)))
    methods = ["M1", "M2", "M3a", "M3b_bin69", "M3b_bin10", "M5", "M6a", "M6b"]
    arrays = {"delta_t2_grid": delta_t2_grid}
    summary = {"by_spacing": {}, "rho_scan": {}}

    for spacing in (0.4, 0.8):
        t2_s = t1_s + spacing
        obs = (e1_obs + c.shift_trace(base_8p5, t2_s - orig_center) * taper).view(1, -1, 1)
        obs_b = obs.expand(n_g, -1, -1)
        sp_key = f"dT_{str(spacing).replace('.', 'p')}"
        summary["by_spacing"][sp_key] = {}

        for m in methods:
            p1 = torch.zeros(n_g, device=device, dtype=torch.float32, requires_grad=True)
            p2 = torch.tensor(delta_t2_grid, device=device, dtype=torch.float32, requires_grad=True)
            s1 = c.shift_trace(base_8p5, (t1_s - orig_center) + p1) * taper
            s2 = c.shift_trace(base_8p5, (t2_s - orig_center) + p2) * taper
            syn = (s1 + s2).unsqueeze(-1)
            vals = suite.trace_loss(m, syn, obs_b).squeeze(-1)
            grad1, grad2 = torch.autograd.grad(vals.sum(), (p1, p2))
            losses = vals.detach().cpu().numpy().astype(np.float64)
            g_dt1 = grad1.detach().cpu().numpy().astype(np.float64)
            g_dt2 = grad2.detach().cpu().numpy().astype(np.float64)

            arrays[f"{sp_key}_loss_{m}"] = losses
            arrays[f"{sp_key}_g2_{m}"] = g_dt2
            arrays[f"{sp_key}_g1_{m}"] = g_dt1

            left_idx = zero_idx
            while left_idx > 0 and g_dt2[left_idx - 1] < 0.0:
                left_idx -= 1
            right_idx = zero_idx
            while right_idx < n_g - 1 and g_dt2[right_idx + 1] > 0.0:
                right_idx += 1

            near_e1_mask = np.abs(delta_t2_grid + spacing) <= 0.15
            wrong_sign_neg = bool(np.any(g_dt2[delta_t2_grid < -0.02] > 0.0))
            wrong_sign_pos = bool(np.any(g_dt2[delta_t2_grid > 0.02] < 0.0))
            eval_mask = np.abs(delta_t2_grid) >= 0.05
            crosstalk_ratio = np.abs(g_dt1[eval_mask]) / np.maximum(np.abs(g_dt2[eval_mask]), 1e-12)
            idx_m02 = int(np.argmin(np.abs(delta_t2_grid + 0.2)))
            idx_p02 = int(np.argmin(np.abs(delta_t2_grid - 0.2)))
            summary["by_spacing"][sp_key][m] = {
                "safe_dt2_left_s": float(delta_t2_grid[left_idx]),
                "safe_dt2_right_s": float(delta_t2_grid[right_idx]),
                "safe_dt2_width_s": float(delta_t2_grid[right_idx] - delta_t2_grid[left_idx]),
                "wrong_sign_for_neg_dt2": wrong_sign_neg,
                "wrong_sign_for_pos_dt2": wrong_sign_pos,
                "loss_at_cross_match_minus_dT": float(losses[int(np.argmin(np.abs(delta_t2_grid + spacing)))]),
                "min_loss_near_minus_dT": float(np.min(losses[near_e1_mask])),
                "max_abs_g1_spurious": float(np.max(np.abs(g_dt1))),
                "median_crosstalk_ratio": float(np.median(crosstalk_ratio)),
                "g2_at_minus_0p2": float(g_dt2[idx_m02]),
                "g1_at_minus_0p2": float(g_dt1[idx_m02]),
                "g2_at_plus_0p2": float(g_dt2[idx_p02]),
                "g1_at_plus_0p2": float(g_dt1[idx_p02]),
            }

        rho_values = [0.02, 0.05, 0.10, 0.20, 0.3300135808057945, 0.60, 1.50, 5.00]
        summary["rho_scan"][sp_key] = {}
        for rho_val in rho_values:
            ws_rho, _ = c.make_canonical_ws(
                "8p5", ws_overrides={"rho": rho_val, "max_iter": 4096, "chunk_size": 2048},
                device=device, dtype=torch.float32,
            )
            p1 = torch.zeros(n_g, device=device, dtype=torch.float32, requires_grad=True)
            p2 = torch.tensor(delta_t2_grid, device=device, dtype=torch.float32, requires_grad=True)
            s1 = c.shift_trace(base_8p5, (t1_s - orig_center) + p1) * taper
            s2 = c.shift_trace(base_8p5, (t2_s - orig_center) + p2) * taper
            vals = ws_rho.trace_losses((s1 + s2).unsqueeze(-1), obs_b).squeeze(-1)
            grad1, grad2 = torch.autograd.grad(vals.sum(), (p1, p2))
            l_r = vals.detach().cpu().numpy().astype(np.float64)
            g1_r = grad1.detach().cpu().numpy().astype(np.float64)
            g2_r = grad2.detach().cpu().numpy().astype(np.float64)
            rho_key = f"rho_{rho_val:.4g}".replace(".", "p")
            arrays[f"{sp_key}_{rho_key}_loss"] = l_r
            arrays[f"{sp_key}_{rho_key}_g2"] = g2_r
            arrays[f"{sp_key}_{rho_key}_g1"] = g1_r
            li = zero_idx
            while li > 0 and g2_r[li - 1] < 0.0:
                li -= 1
            ri = zero_idx
            while ri < n_g - 1 and g2_r[ri + 1] > 0.0:
                ri += 1
            summary["rho_scan"][sp_key][f"{rho_val:.6g}"] = {
                "safe_dt2_left_s": float(delta_t2_grid[li]),
                "safe_dt2_right_s": float(delta_t2_grid[ri]),
                "safe_dt2_width_s": float(delta_t2_grid[ri] - delta_t2_grid[li]),
                "max_abs_g1": float(np.max(np.abs(g1_r))),
                "wrong_sign_neg": bool(np.any(g2_r[delta_t2_grid < -0.02] > 0.0)),
            }

    np.savez(OUT_DIR / "exp3_dual_event.npz", **arrays)
    return {"elapsed_s": time.perf_counter() - t0, **summary}


def _summarize_exp4_curve(shifts: np.ndarray, losses: np.ndarray, grads: np.ndarray, clean_grads: np.ndarray) -> dict:
    idx_min = int(np.argmin(losses))
    pos_mask = shifts > 0.015
    neg_mask = shifts < -0.015
    sign_acc = float(0.5 * (np.mean(grads[pos_mask] > 0.0) + np.mean(grads[neg_mask] < 0.0)))

    def _ratio_at(val: float) -> float:
        idx = int(np.argmin(np.abs(shifts - val)))
        denom = clean_grads[idx]
        return float(grads[idx] / denom) if abs(denom) > 1e-12 else float("nan")

    return {
        "global_min_shift_s": float(shifts[idx_min]),
        "abs_bias_s": abs(float(shifts[idx_min])),
        "sign_accuracy_away_from_zero": sign_acc,
        "grad_fidelity_ratio_at_m0p15": _ratio_at(-0.15),
        "grad_fidelity_ratio_at_m0p05": _ratio_at(-0.05),
        "grad_fidelity_ratio_at_p0p05": _ratio_at(0.05),
        "grad_fidelity_ratio_at_p0p15": _ratio_at(0.15),
    }


def run_exp4(device: torch.device) -> dict:
    """实验 4：事件缺失（4A）与虚假事件新增（4B）。"""
    t0 = time.perf_counter()
    base_8p5, taper, _ = c.load_frozen_wavelet("8p5", device=device, dtype=torch.float32)
    suite = c.AblationLossSuite("8p5", device=device, dtype=torch.float32, chunk_size=2048)
    t1_s = 1.8
    orig_center = 2.5
    e1_ref = c.shift_trace(base_8p5, t1_s - orig_center) * taper
    obs_clean = e1_ref.view(1, -1, 1)

    shifts = np.round(np.linspace(-0.5, 0.5, 101), 6)
    n_s = len(shifts)
    methods = ["M1", "M2", "M4", "M5", "M6a", "M6b"]
    arrays = {"shifts": shifts}
    summary = {"missing_event": {}, "spurious_event": {}, "clean_ref_grads": {}}

    clean_g = {}
    for m in methods:
        lc, gc = _eval_shift_scan(
            lambda s, o, m=m: suite.trace_loss(m, s, o),
            e1_ref, taper, obs_clean, shifts, device=device, dtype=torch.float32
        )
        clean_g[m] = gc
        arrays[f"clean_loss_{m}"] = lc
        arrays[f"clean_grad_{m}"] = gc
        summary["clean_ref_grads"][m] = {
            "g_at_p0p05": float(gc[int(np.argmin(np.abs(shifts - 0.05)))]),
            "g_at_p0p15": float(gc[int(np.argmin(np.abs(shifts - 0.15)))]),
        }

    for spacing in (1.0, 0.5):
        t2_s = t1_s + spacing
        e2_ref = c.shift_trace(base_8p5, t2_s - orig_center) * taper
        sp_key = f"dT_{str(spacing).replace('.', 'p')}"

        obs_2ev = (e1_ref + e2_ref).view(1, -1, 1)
        summary["missing_event"][sp_key] = {}
        for m in methods:
            lm, gm = _eval_shift_scan(
                lambda s, o, m=m: suite.trace_loss(m, s, o),
                e1_ref, taper, obs_2ev, shifts, device=device, dtype=torch.float32
            )
            arrays[f"miss_{sp_key}_loss_{m}"] = lm
            arrays[f"miss_{sp_key}_grad_{m}"] = gm
            summary["missing_event"][sp_key][m] = _summarize_exp4_curve(shifts, lm, gm, clean_g[m])

        summary["spurious_event"][sp_key] = {}
        obs_clean_b = obs_clean.expand(n_s, -1, -1)
        for m in methods:
            p1 = torch.tensor(shifts, device=device, dtype=torch.float32, requires_grad=True)
            syn = (c.shift_trace(e1_ref, p1) * taper + 0.8 * e2_ref[None, :]).unsqueeze(-1)
            vals = suite.trace_loss(m, syn, obs_clean_b).squeeze(-1)
            (g,) = torch.autograd.grad(vals.sum(), p1)
            ls = vals.detach().cpu().numpy().astype(np.float64)
            gs = g.detach().cpu().numpy().astype(np.float64)
            arrays[f"spur_{sp_key}_loss_{m}"] = ls
            arrays[f"spur_{sp_key}_grad_{m}"] = gs
            summary["spurious_event"][sp_key][m] = _summarize_exp4_curve(shifts, ls, gs, clean_g[m])

    np.savez(OUT_DIR / "exp4_missing_spurious.npz", **arrays)
    return {"elapsed_s": time.perf_counter() - t0, **summary}


def run_exp5a(device: torch.device) -> dict:
    """实验 5A：带限加噪鲁棒性（10 种子 × 161 偏移全张量 1610 道单批打满 GPU）。"""
    t0 = time.perf_counter()
    base_8p5, taper, stats_8p5 = c.load_frozen_wavelet("8p5", device=device, dtype=torch.float32)
    wav_np = base_8p5.detach().cpu().numpy().astype(np.float64)
    taper_np = taper.detach().cpu().numpy().astype(np.float64)
    sig_energy = float(np.sum(wav_np ** 2))
    sos = butter(4, [2.5, 8.5], btype="bandpass", fs=1.0 / c.DT_S, output="sos")

    suite = c.AblationLossSuite("8p5", device=device, dtype=torch.float32, chunk_size=4096)
    shifts_noise = np.round(np.linspace(-0.8, 0.8, 161), 6)
    n_n = len(shifts_noise)
    seeds = list(range(1000, 1010))
    n_seeds = len(seeds)

    with torch.no_grad():
        shifts_t = torch.tensor(shifts_noise, device=device, dtype=torch.float32)
        syn_161 = (c.shift_trace(base_8p5, shifts_t) * taper)  # [161, NT]
        syn_1610 = syn_161.unsqueeze(0).expand(n_seeds, -1, -1).reshape(n_seeds * n_n, c.NT, 1).detach()

    noise_methods = ["M1", "M2", "M3a", "M3b_bin69", "M4", "M5", "M6a", "M6b", "M7_0.35"]
    snrs = (20, 10, 5)
    noise_summary = {}
    noise_arrays = {"shifts_noise": shifts_noise}

    for snr_db in snrs:
        snr_key = f"snr_{snr_db}db"
        obs_seeds = []
        for seed in seeds:
            rng = np.random.default_rng(seed + snr_db * 100)
            raw_n = rng.standard_normal(c.NT)
            bn = sosfiltfilt(sos, raw_n) * taper_np
            target_e = sig_energy / (10.0 ** (snr_db / 10.0))
            bn = bn * math.sqrt(target_e / max(float(np.sum(bn ** 2)), 1e-30))
            obs_seeds.append((wav_np + bn).astype(np.float32))
        obs_seeds_t = torch.as_tensor(np.stack(obs_seeds, axis=0), device=device)  # [10, NT]
        obs_1610 = obs_seeds_t.unsqueeze(1).expand(-1, n_n, -1).reshape(n_seeds * n_n, c.NT, 1)

        agg = {}
        for m in noise_methods:
            with torch.no_grad():
                vals = suite.trace_loss(m, syn_1610, obs_1610).squeeze(-1)
                arr_c = vals.reshape(n_seeds, n_n).cpu().numpy().astype(np.float64)
            noise_arrays[f"{snr_key}_curves_{m}"] = arr_c
            ms = [
                c.analyze_1d_curve(
                    shifts_noise,
                    arr_c[si],
                    np.gradient(arr_c[si], shifts_noise),
                    t0_period_s=stats_8p5["T_centroid_s"],
                )
                for si in range(n_seeds)
            ]
            agg[m] = {
                "abs_bias_mean_s": float(np.mean([x["abs_min_bias_s"] for x in ms])),
                "abs_bias_std_s": float(np.std([x["abs_min_bias_s"] for x in ms])),
                "basin_width_mean_s": float(np.mean([x["basin_width_s"] for x in ms])),
                "basin_width_std_s": float(np.std([x["basin_width_s"] for x in ms])),
                "basin_width_mean_cycles": float(np.mean([x["basin_width_cycles"] for x in ms])),
                "local_minima_mean": float(np.mean([x["local_minima_count_prom"] for x in ms])),
                "local_minima_raw_mean": float(np.mean([x["local_minima_count_raw"] for x in ms])),
            }
        noise_summary[snr_key] = agg

    np.savez(OUT_DIR / "exp5_noise.npz", **noise_arrays)
    return {"elapsed_s": time.perf_counter() - t0, "noise_robustness": noise_summary}


def run_exp5b(device: torch.device) -> dict:
    """实验 5B：梯度有限差分 2×2 诊断（含 FP32 ULP 下限探测与半步滞后修复）。"""
    t0 = time.perf_counter()
    sos = butter(4, [2.5, 8.5], btype="bandpass", fs=1.0 / c.DT_S, output="sos")
    fd_results = {}

    for band_tag, shift_val in [("8p5", 0.15), ("8p5", 0.03), ("15", 0.15)]:
        case_key = f"band_{band_tag}_dt_{str(shift_val).replace('.', 'p')}"
        b64, tap64, _ = c.load_frozen_wavelet(band_tag, device=device, dtype=torch.float64)
        obs64 = b64.view(1, -1, 1)
        syn64_const = (c.shift_trace(b64, shift_val) * tap64).view(1, -1, 1).detach()

        ws_gold, _ = c.make_canonical_ws(
            band_tag,
            ws_overrides={"relative_tolerance": True, "tolerance": 1e-10, "max_iter": 4096},
            device=device,
            dtype=torch.float64,
        )
        syn_g = syn64_const.clone().requires_grad_(True)
        loss_g = ws_gold.trace_losses(syn_g, obs64).sum()
        (g_ref,) = torch.autograd.grad(loss_g, syn_g)
        g_ref_np = g_ref.detach().cpu().numpy().ravel()
        g_ref_norm = float(np.linalg.norm(g_ref_np))

        rng_dir = np.random.default_rng(2026)
        dirs_np = []
        for _ in range(16):
            v = rng_dir.standard_normal(c.NT)
            v = sosfiltfilt(sos, v) * tap64.detach().cpu().numpy()
            v = v / max(float(np.linalg.norm(v)), 1e-30)
            dirs_np.append(v)
        dirs_64 = torch.as_tensor(np.stack(dirs_np, axis=0), device=device, dtype=torch.float64).unsqueeze(-1)
        dirs_32 = dirs_64.to(torch.float32)

        configs = [
            ("FP32_abs_1e-5_current", torch.float32, {"relative_tolerance": False, "tolerance": 1e-5}, False),
            ("FP32_rel_1e-6", torch.float32, {"relative_tolerance": True, "tolerance": 1e-6, "max_iter": 2048}, False),
            ("FP32_rel_1e-8_probe", torch.float32, {"relative_tolerance": True, "tolerance": 1e-8, "max_iter": 2048}, False),
            ("FP64_abs_1e-5", torch.float64, {"relative_tolerance": False, "tolerance": 1e-5}, False),
            ("FP64_rel_1e-8", torch.float64, {"relative_tolerance": True, "tolerance": 1e-8, "max_iter": 2048}, False),
            ("FP32_abs_1e-5_halfstep_fix", torch.float32, {"relative_tolerance": False, "tolerance": 1e-5}, True),
            ("FP64_rel_1e-10_gold", torch.float64, {"relative_tolerance": True, "tolerance": 1e-10, "max_iter": 4096}, False),
        ]
        case_out = {}
        for cname, dt_type, ov, use_halfstep in configs:
            ws_c, _ = c.make_canonical_ws(band_tag, ws_overrides=ov, device=device, dtype=dt_type)
            syn_c = syn64_const.to(dt_type).clone().detach().requires_grad_(True)
            obs_c = obs64.to(dt_type)
            try:
                if use_halfstep:
                    loss_c = c.sinkhorn_extra_halfstep_trace_loss(ws_c, syn_c, obs_c).sum()
                else:
                    loss_c = ws_c.trace_losses(syn_c, obs_c).sum()
                (g_c,) = torch.autograd.grad(loss_c, syn_c)
            except RuntimeError as exc:
                case_out[cname] = {"converged": False, "error": str(exc)}
                continue

            g_c64 = g_c.detach().to(torch.float64).cpu().numpy().ravel()
            rel_err_vs_gold = float(np.linalg.norm(g_c64 - g_ref_np) / max(g_ref_norm, 1e-30))
            cos_vs_gold = float(np.dot(g_c64, g_ref_np) / max(np.linalg.norm(g_c64) * g_ref_norm, 1e-30))

            with torch.no_grad():
                obs_st = ws_c._prepare_observed(obs_c)
                a_st, times_st = ws_c.scattering_weights(syn_c.detach() / obs_st["safe_peak"])
                a_st = (a_st / obs_st["obs_mass"]).clamp_min(1e-12).flatten(0, 1)
                b_st = obs_st["weights"]
                cost_st = 0.5 * (times_st[:, None] - times_st[None, :]).square()
                eps_v, rho_v = ws_c.epsilon, ws_c.rho
                con_v = rho_v / (rho_v + eps_v)
                sc_v = cost_st / eps_v
                la, lb = a_st.log(), b_st.log()
                f_v, g_v = torch.zeros_like(a_st), torch.zeros_like(b_st)
                for it in range(1, ws_c.max_iter + 1):
                    uf = -con_v * eps_v * torch.logsumexp((lb + g_v / eps_v)[:, None, :] - sc_v, dim=2)
                    ug = -con_v * eps_v * torch.logsumexp((la + uf / eps_v)[:, :, None] - sc_v, dim=1)
                    if it % 8 == 0 or it == ws_c.max_iter:
                        r_v = float(torch.maximum((uf - f_v).abs().amax(dim=1), (ug - g_v).abs().amax(dim=1)).max())
                        met_v = r_v / eps_v if ws_c.relative_tolerance else r_v
                        if met_v <= ws_c.tolerance:
                            f_v, g_v = uf, ug
                            break
                    f_v, g_v = uf, ug
                f_next = -con_v * eps_v * torch.logsumexp((lb + g_v / eps_v)[:, None, :] - sc_v, dim=2)
                halfstep_gap_rel_eps = float((f_next - f_v).abs().max().item() / eps_v)

            h_list = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4] if dt_type == torch.float32 else [1e-4, 1e-5, 1e-6, 1e-7]
            d_batch = dirs_32 if dt_type == torch.float32 else dirs_64
            dir_auto = (g_c.detach().expand(16, -1, -1) * d_batch).sum(dim=(1, 2)).cpu().numpy()
            obs_16 = obs_c.expand(16, -1, -1)
            fd_sweep = {}
            best_fd = float("inf")
            best_h = None
            fd_failed = None
            for h in h_list:
                try:
                    with torch.no_grad():
                        syn_p = syn_c.detach().expand(16, -1, -1) + h * d_batch
                        syn_m = syn_c.detach().expand(16, -1, -1) - h * d_batch
                        if use_halfstep:
                            lp = c.sinkhorn_extra_halfstep_trace_loss(ws_c, syn_p, obs_16).squeeze(-1)
                            lm = c.sinkhorn_extra_halfstep_trace_loss(ws_c, syn_m, obs_16).squeeze(-1)
                        else:
                            lp = ws_c.trace_losses(syn_p, obs_16).squeeze(-1)
                            lm = ws_c.trace_losses(syn_m, obs_16).squeeze(-1)
                    dir_fd = ((lp - lm) / (2.0 * h)).cpu().numpy()
                    rel_errs = np.abs(dir_auto - dir_fd) / np.maximum(np.abs(dir_fd), 1e-12)
                    rms_rel = float(np.sqrt(np.mean(np.square(rel_errs))))
                    max_rel = float(np.max(rel_errs))
                    fd_sweep[f"{h:.0e}"] = {"rms_rel_err": rms_rel, "max_rel_err": max_rel}
                    if rms_rel < best_fd:
                        best_fd = rms_rel
                        best_h = f"{h:.0e}"
                except RuntimeError as exc:
                    fd_sweep[f"{h:.0e}"] = {"converged": False, "error": str(exc)}
                    fd_failed = str(exc)

            case_out[cname] = {
                "converged": True,
                "loss": float(loss_c.item()),
                "last_iterations": int(ws_c.last_iterations or 0),
                "last_residual": float(ws_c.last_residual or 0.0),
                "last_relative_residual": float(ws_c.last_relative_residual or 0.0),
                "halfstep_f_gap_over_eps": halfstep_gap_rel_eps,
                "grad_rel_err_vs_gold": rel_err_vs_gold,
                "grad_cos_vs_gold": cos_vs_gold,
                "best_fd_h": best_h,
                "best_fd_rms_rel_err": best_fd if best_h is not None else None,
                "fd_sweep": fd_sweep,
                "fd_note": fd_failed,
            }
        fd_results[case_key] = case_out

    return {"elapsed_s": time.perf_counter() - t0, "gradient_fd_2x2": fd_results}


def run_exp5c(device: torch.device) -> dict:
    """实验 5C：cache_observed=True vs False 等价性与 12×5501×151 提速基准（标准 chunk_size=128，独享单卡测时）。"""
    t0 = time.perf_counter()
    _, taper, _ = c.load_frozen_wavelet("8p5", device=device, dtype=torch.float32)
    with np.load(c.BAND_8P5_PATH) as zf:
        obs_batch = torch.as_tensor(zf["obs"][:12], device=device, dtype=torch.float32)
    taper_batch = taper.view(1, -1, 1)
    syn_batch_base = (c.shift_trace(obs_batch.transpose(1, 2), 0.08).transpose(1, 2) * taper_batch).detach()

    ws_nocache, _ = c.make_canonical_ws("8p5", ws_overrides={"cache_observed": False}, device=device, dtype=torch.float32)
    ws_cache, _ = c.make_canonical_ws("8p5", ws_overrides={"cache_observed": True}, device=device, dtype=torch.float32)

    s_nc = syn_batch_base.clone().requires_grad_(True)
    l_nc = ws_nocache.forward(s_nc, obs_batch)
    (g_nc,) = torch.autograd.grad(l_nc, s_nc)

    ws_cache.clear_observation_cache(reset_stats=True)
    s_c1 = syn_batch_base.clone().requires_grad_(True)
    l_c1 = ws_cache.forward(s_c1, obs_batch)
    (g_c1,) = torch.autograd.grad(l_c1, s_c1)

    s_c2 = syn_batch_base.clone().requires_grad_(True)
    l_c2 = ws_cache.forward(s_c2, obs_batch)
    (g_c2,) = torch.autograd.grad(l_c2, s_c2)

    loss_abs_diff = abs(float(l_c2.item()) - float(l_nc.item()))
    loss_rel_diff = loss_abs_diff / max(abs(float(l_nc.item())), 1e-12)
    grad_rel_diff = float((g_c2 - g_nc).norm().item() / max(g_nc.norm().item(), 1e-12))

    def _bench(fn_call, n_warmup=2, n_iters=10):
        for _ in range(n_warmup):
            fn_call()
        torch.cuda.synchronize(device)
        t_start = time.perf_counter()
        for _ in range(n_iters):
            fn_call()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t_start) / n_iters

    def _fwd_nc():
        with torch.no_grad():
            _ = ws_nocache.forward(syn_batch_base, obs_batch)

    def _fwd_c():
        with torch.no_grad():
            _ = ws_cache.forward(syn_batch_base, obs_batch)

    def _fwdbwd_nc():
        x = syn_batch_base.clone().requires_grad_(True)
        v = ws_nocache.forward(x, obs_batch)
        v.backward()

    def _fwdbwd_c():
        x = syn_batch_base.clone().requires_grad_(True)
        v = ws_cache.forward(x, obs_batch)
        v.backward()

    t_fwd_nc = _bench(_fwd_nc)
    t_fwd_c = _bench(_fwd_c)
    t_fb_nc = _bench(_fwdbwd_nc)
    t_fb_c = _bench(_fwdbwd_c)

    return {
        "elapsed_s": time.perf_counter() - t0,
        "cache_observed_bench": {
            "batch_shape": list(obs_batch.shape),
            "loss_nocache": float(l_nc.item()),
            "loss_cache_miss": float(l_c1.item()),
            "loss_cache_hit": float(l_c2.item()),
            "loss_abs_diff": loss_abs_diff,
            "loss_rel_diff": loss_rel_diff,
            "grad_rel_l2_diff": grad_rel_diff,
            "cache_hits_after_bench": int(ws_cache.observation_cache_hits),
            "cache_misses_after_bench": int(ws_cache.observation_cache_misses),
            "fwd_nocache_ms": t_fwd_nc * 1e3,
            "fwd_cache_ms": t_fwd_c * 1e3,
            "fwd_speedup": t_fwd_nc / max(t_fwd_c, 1e-12),
            "fwdbwd_nocache_ms": t_fb_nc * 1e3,
            "fwdbwd_cache_ms": t_fb_c * 1e3,
            "fwdbwd_speedup": t_fb_nc / max(t_fb_c, 1e-12),
        },
    }


def run_exp6(device: torch.device) -> dict:
    """实验 6：只读真实冻结道检查（全 28 炮偏移距统计 + 3 步留出预测近/中/远代表道诊断）。"""
    t0 = time.perf_counter()
    with np.load(c.BAND_8P5_PATH) as zf:
        obs_all = np.asarray(zf["obs"], dtype=np.float32)
    with np.load(c.MODELS_GEOM_PATH) as zf:
        source_x = np.asarray(zf["source_x"], dtype=np.int64)
        receiver_x = np.asarray(zf["receiver_x"], dtype=np.int64)
        dx_m = 12.5
    offsets_m = np.abs(source_x[:, None] - receiver_x[None, :]) * dx_m

    obs_flat = obs_all.transpose(0, 2, 1).reshape(-1, c.NT).astype(np.float64)
    off_flat = offsets_m.reshape(-1)
    specs = np.abs(np.fft.rfft(obs_flat, axis=1)) ** 2
    freqs = np.fft.rfftfreq(c.NT, d=c.DT_S)
    pos = freqs > 0.0
    tot_pow = np.maximum(specs[:, pos].sum(axis=1), 1e-30)
    e_2p5_3p5 = specs[:, (freqs >= 2.5) & (freqs <= 3.5)].sum(axis=1) / tot_pow
    e_2p5_4p0 = specs[:, (freqs >= 2.5) & (freqs <= 4.0)].sum(axis=1) / tot_pow

    obs_t = torch.as_tensor(obs_all, device=device, dtype=torch.float32)
    ws_def, _ = c.make_canonical_ws("8p5", ws_overrides={"chunk_size": 2048}, device=device, dtype=torch.float32)
    ws_low, _ = c.make_canonical_ws(
        (2.8, 4.8, 7.2), ws_overrides={"frequencies": (2.8, 4.8, 7.2), "chunk_size": 2048},
        device=device, dtype=torch.float32,
    )

    def _band_mass_and_floor_stats(ws_obj: c.Misfit_WS_dUOT) -> dict:
        with torch.no_grad():
            peak = obs_t.abs().amax(dim=1, keepdim=True)
            safe_peak = torch.where(peak > 0, peak, torch.ones_like(peak))
            o_in = obs_t / safe_peak  # 全 28×5501×151 一次性 GPU 批处理
            w, _ = ws_obj.scattering_weights(o_in)  # [4228, 3, bins]
            m_arr = w.sum(dim=-1).cpu().numpy()
            tr = o_in.transpose(1, 2).reshape(-1, c.NT)
            f_t = tr.new_tensor(ws_obj.frequencies)[:, None]
            bw_t = f_t / 4.0
            s_max = 1.0 / (2.0 * math.pi * min(ws_obj.frequencies) / 4.0)
            pad = math.ceil(5.0 * s_max / ws_obj.dt)
            nfft = 1 << (c.NT + 2 * pad - 1).bit_length()
            f_hz = torch.fft.rfftfreq(nfft, ws_obj.dt, device=tr.device, dtype=tr.dtype)
            sp = torch.fft.rfft(torch.nn.functional.pad(tr, (pad, pad)), n=nfft)
            mor = torch.exp(-0.5 * ((f_hz - f_t) / bw_t).square()) - torch.exp(-0.5 * (f_t / bw_t).square()) * torch.exp(-0.5 * (f_hz / bw_t).square())
            mor[:, 0] = 0.0
            mor[:, -1] = 0.0
            an = torch.fft.ifft(torch.nn.functional.pad(2.0 * sp[:, None, :] * mor, (0, nfft - sp.shape[-1])))[..., pad : pad + c.NT]
            b_peak = an.abs().amax(dim=-1).clamp_min(1e-12)
            fr_arr = (ws_obj.amplitude_floor / b_peak).cpu().numpy()
        m_share = m_arr / np.maximum(m_arr.sum(axis=1, keepdims=True), 1e-30)
        return {"m_share": m_share, "floor_over_band_peak": fr_arr}

    st_def = _band_mass_and_floor_stats(ws_def)
    st_low = _band_mass_and_floor_stats(ws_low)

    bins_km = [(0.0, 1000.0, "0-1km"), (1000.0, 2500.0, "1-2.5km"), (2500.0, 4500.0, "2.5-4.5km"), (4500.0, 1e9, ">4.5km")]
    offset_stats = {}
    for lo, hi, lbl in bins_km:
        msk = (off_flat >= lo) & (off_flat < hi)
        fr_d = st_def["floor_over_band_peak"][msk]
        offset_stats[lbl] = {
            "count": int(msk.sum()),
            "e_2p5_3p5_mean": float(np.mean(e_2p5_3p5[msk])),
            "e_2p5_3p5_median": float(np.median(e_2p5_3p5[msk])),
            "e_2p5_4p0_mean": float(np.mean(e_2p5_4p0[msk])),
            "default_band_mass_share_mean": [float(x) for x in np.mean(st_def["m_share"][msk], axis=0)],
            "lowfreq_band_mass_share_mean": [float(x) for x in np.mean(st_low["m_share"][msk], axis=0)],
            "default_floor_over_band_peak_p90": [float(x) for x in np.percentile(fr_d, 90, axis=0)],
            "default_weak_band_gt10pct_floor_rate": [float(x) for x in np.mean(fr_d > 0.10, axis=0)],
            "default_weak_band_gt20pct_floor_rate": [float(x) for x in np.mean(fr_d > 0.20, axis=0)],
        }

    with np.load(c.HOLDOUT_PRED_PATH) as zf:
        pred_h = np.asarray(zf["prediction"], dtype=np.float32)
        shot_ids_h = np.asarray(zf["shot_ids"], dtype=np.int64)
    obs_h = obs_all[24:28]
    off_h = offsets_m[24:28]

    s_idx = 1
    rep_targets = [("near_~0.5km", 500.0), ("mid_~2.0km", 2000.0), ("far_~4.0km", 4000.0)]
    suite = c.AblationLossSuite("8p5", device=device, dtype=torch.float32)
    rep_methods = ["M1", "M2", "M3a", "M3b_bin69", "M4", "M5", "M6a", "M6b", "M7_0.35"]
    rep_traces = {}
    rep_arrays = {}

    for label, target_off in rep_targets:
        r_idx = int(np.argmin(np.abs(off_h[s_idx] - target_off)))
        actual_off = float(off_h[s_idx, r_idx])
        obs_tr = torch.as_tensor(obs_h[s_idx : s_idx + 1, :, r_idx : r_idx + 1], device=device, dtype=torch.float32)
        syn_tr = torch.as_tensor(pred_h[s_idx : s_idx + 1, :, r_idx : r_idx + 1], device=device, dtype=torch.float32)

        grads_vec = {}
        losses_val = {}
        for m in rep_methods:
            x = syn_tr.clone().detach().requires_grad_(True)
            v = suite.trace_loss(m, x, obs_tr).sum()
            (g,) = torch.autograd.grad(v, x)
            losses_val[m] = float(v.item())
            grads_vec[m] = g.detach().cpu().numpy().ravel().astype(np.float64)

        cos_vs_m1 = {}
        cos_vs_m5 = {}
        grad_norms = {}
        for m in rep_methods:
            gv = grads_vec[m]
            gn = float(np.linalg.norm(gv))
            grad_norms[m] = gn
            cos_vs_m1[m] = float(np.dot(gv, grads_vec["M1"]) / max(gn * float(np.linalg.norm(grads_vec["M1"])), 1e-30))
            cos_vs_m5[m] = float(np.dot(gv, grads_vec["M5"]) / max(gn * float(np.linalg.norm(grads_vec["M5"])), 1e-30))

        rep_arrays[f"{label}_obs"] = obs_h[s_idx, :, r_idx]
        rep_arrays[f"{label}_syn"] = pred_h[s_idx, :, r_idx]
        rep_arrays[f"{label}_grad_M1"] = grads_vec["M1"]
        rep_arrays[f"{label}_grad_M5"] = grads_vec["M5"]
        rep_traces[label] = {
            "shot_id": int(shot_ids_h[s_idx]),
            "receiver_idx": r_idx,
            "offset_m": actual_off,
            "obs_peak": float(np.max(np.abs(obs_h[s_idx, :, r_idx]))),
            "syn_peak": float(np.max(np.abs(pred_h[s_idx, :, r_idx]))),
            "rel_l2_trace": float(np.linalg.norm(pred_h[s_idx, :, r_idx] - obs_h[s_idx, :, r_idx]) / np.linalg.norm(obs_h[s_idx, :, r_idx])),
            "losses": losses_val,
            "grad_norms": grad_norms,
            "grad_cos_vs_M1": cos_vs_m1,
            "grad_cos_vs_M5": cos_vs_m5,
        }

    np.savez(
        OUT_DIR / "exp6_real_traces.npz",
        offsets_m=offsets_m,
        e_2p5_3p5=e_2p5_3p5,
        e_2p5_4p0=e_2p5_4p0,
        m_share_def=st_def["m_share"],
        m_share_low=st_low["m_share"],
        floor_over_band_peak_def=st_def["floor_over_band_peak"],
        **rep_arrays,
    )
    return {
        "elapsed_s": time.perf_counter() - t0,
        "prediction_source": "b_grid_ws step-3 holdout_prediction.npz (rel_l2=0.7941 vs init 0.7997)",
        "offset_binned_stats": offset_stats,
        "representative_traces": rep_traces,
    }


def write_summary_csv(summary: dict) -> None:
    """导出实验 1 核心指标汇总 CSV 表格。"""
    csv_path = OUT_DIR / "summary_tables.csv"
    rows = []
    for m, d in summary["exp1"]["metrics_8p5"].items():
        rows.append([
            "exp1_8p5hz", m, d["abs_min_bias_s"], d["local_minima_count_prom"],
            d["basin_width_s"], d["basin_width_cycles"], d["fine_curvature_0p02_s2"],
            d["norm_curvature_0p02"], d["fine_grad_at_pos_0p02"], d["grad_at_pos_0p20"],
        ])
    for m, d in summary["exp1"]["metrics_15"].items():
        rows.append([
            "exp1_15hz", m, d["abs_min_bias_s"], d["local_minima_count_prom"],
            d["basin_width_s"], d["basin_width_cycles"], d["fine_curvature_0p02_s2"],
            d["norm_curvature_0p02"], d["grad_at_pos_0p02"], d["grad_at_pos_0p20"],
        ])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "experiment", "method", "abs_min_bias_s", "local_minima_prom",
            "basin_width_s", "basin_width_cycles", "curvature_0p02_s2",
            "norm_curvature_0p02", "grad_at_0p02s", "grad_at_0p20s",
        ])
        w.writerows(rows)


def _run_worker(worker_id: str) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu"
    print(f"[{worker_id}] Active on {gpu_name} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)
    if worker_id == "gpu0":
        self_check = c.self_check_identities(device)
        print(f"[gpu0] Self-check passed: {self_check}", flush=True)
        exp1 = run_exp1(device)
        print(f"[gpu0] Exp 1 done in {exp1['elapsed_s']:.2f}s", flush=True)
        exp2 = run_exp2(device)
        print(f"[gpu0] Exp 2 done in {exp2['elapsed_s']:.2f}s", flush=True)
        exp5b = run_exp5b(device)
        print(f"[gpu0] Exp 5B done in {exp5b['elapsed_s']:.2f}s", flush=True)
        payload = {"self_check": self_check, "exp1": exp1, "exp2": exp2, "exp5b": exp5b}
    elif worker_id == "gpu1":
        exp3 = run_exp3(device)
        print(f"[gpu1] Exp 3 done in {exp3['elapsed_s']:.2f}s", flush=True)
        exp4 = run_exp4(device)
        print(f"[gpu1] Exp 4 done in {exp4['elapsed_s']:.2f}s", flush=True)
        exp5a = run_exp5a(device)
        print(f"[gpu1] Exp 5A done in {exp5a['elapsed_s']:.2f}s", flush=True)
        exp6 = run_exp6(device)
        print(f"[gpu1] Exp 6 done in {exp6['elapsed_s']:.2f}s", flush=True)
        payload = {"exp3": exp3, "exp4": exp4, "exp5a": exp5a, "exp6": exp6}
    else:
        raise ValueError(f"Unknown worker: {worker_id}")
    (OUT_DIR / f"worker_{worker_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["gpu0", "gpu1"], default=None)
    args = parser.parse_args()
    if args.worker is not None:
        _run_worker(args.worker)
        return

    t_all = time.perf_counter()
    n_gpus = torch.cuda.device_count()
    print(f"[S1a] Master launching dual-GPU execution (detected GPUs={n_gpus})", flush=True)
    provenance = c.collect_provenance()
    provenance["gpu_count_used"] = min(2, n_gpus) if n_gpus >= 2 else n_gpus

    script_path = str(Path(__file__).resolve())
    if n_gpus >= 2:
        env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
        env1 = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
        p0 = subprocess.Popen([sys.executable, "-u", script_path, "--worker", "gpu0"], env=env0)
        p1 = subprocess.Popen([sys.executable, "-u", script_path, "--worker", "gpu1"], env=env1)
        rc0 = p0.wait()
        rc1 = p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Dual-GPU worker failed: rc0={rc0}, rc1={rc1}")
        w0 = json.loads((OUT_DIR / "worker_gpu0.json").read_text(encoding="utf-8"))
        w1 = json.loads((OUT_DIR / "worker_gpu1.json").read_text(encoding="utf-8"))
    else:
        _run_worker("gpu0")
        _run_worker("gpu1")
        w0 = json.loads((OUT_DIR / "worker_gpu0.json").read_text(encoding="utf-8"))
        w1 = json.loads((OUT_DIR / "worker_gpu1.json").read_text(encoding="utf-8"))

    # 独立单卡执行 Exp 5C 缓存测速，确保测时不与其它计算争抢 GPU
    dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    exp5c = run_exp5c(dev0)
    print(f"[S1a] Exp 5C (isolated cuda:0) done in {exp5c['elapsed_s']:.2f}s", flush=True)

    exp5 = {
        "elapsed_s": w1["exp5a"]["elapsed_s"] + w0["exp5b"]["elapsed_s"] + exp5c["elapsed_s"],
        "noise_robustness": w1["exp5a"]["noise_robustness"],
        "gradient_fd_2x2": w0["exp5b"]["gradient_fd_2x2"],
        "cache_observed_bench": exp5c["cache_observed_bench"],
    }
    summary = {
        "total_elapsed_s": time.perf_counter() - t_all,
        "provenance": provenance,
        "self_check": w0["self_check"],
        "exp1": w0["exp1"],
        "exp2": w0["exp2"],
        "exp3": w1["exp3"],
        "exp4": w1["exp4"],
        "exp5": exp5,
        "exp6": w1["exp6"],
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_summary_csv(summary)
    print(f"[S1a] Dual-GPU S1a suite finished in {summary['total_elapsed_s']:.2f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
