"""高清冻结算例的诊断输入、Oracle 初模和分层指标。"""
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import run_sc_wsuot_imaging as imaging

INPUT = imaging.DATA_ROOT / "sc_wsuot_imaging"
OUTPUT = imaging.DATA_ROOT / "sc_wsuot_diag"
BASEMENT_ROW = 52
DEEP_ROW = 34
ORACLES = ("oracle_p1a", "oracle_p1b", "oracle_p1c", "oracle_p1c_frozen")


def inputs(root=INPUT):
    """读取已验指纹的炮集和 Stage 1/2 物理 Vp（m/s）。"""
    data, config = imaging.load_hd(Path(root))
    models = []
    for case in ("dip_ws_duot", "grid_full_tv"):
        with np.load(root / "hd" / case / "final.npz") as archive:
            models.append(archive["vp"])
    return data, config, models[0], models[1]


def oracle_init(mode, truth):
    """以真值 [z,x]（m/s）生成只改变指定地质目标的初模。"""
    background = truth.copy()
    background[14:34] = 2450.
    if mode == "oracle_p1a":
        return background
    if mode == "oracle_p1b":
        return gaussian_filter(background, 6.)
    if mode in ("oracle_p1c", "oracle_p1c_frozen"):
        vp = truth.copy()
        vp[DEEP_ROW:] = background[DEEP_ROW, 0] - 250.
        return vp
    raise ValueError(mode)


def metrics(vp, truth):
    """保留既有平滑背景指标，同时计算内部域原始分层 Vp 偏差（m/s）。"""
    result = imaging.imaging_metrics(vp, truth, imaging.HD_INTERVALS)
    residual = vp - truth
    interior = residual[:, 8:-8]
    profile = np.median(vp[:, 8:-8], axis=1)
    ridge_rows = np.arange(47, 55)
    slope = profile[ridge_rows] - profile[ridge_rows - 1]
    ridge_index = int(slope.argmax())
    iz, ix = np.mgrid[:vp.shape[0], :vp.shape[1]]
    anomaly = ((iz - 24) / 7) ** 2 + ((ix - 80) / 10) ** 2 <= 1
    result.update(rmse_shallow_50_425=imaging.small.rms(interior[4:DEEP_ROW]),
                  rmse_deep_425_650=imaging.small.rms(interior[DEEP_ROW:BASEMENT_ROW]),
                  mean_bias_425_650=float(interior[DEEP_ROW:BASEMENT_ROW].mean()),
                  mean_bias_425_500=float(interior[DEEP_ROW:40].mean()),
                  mean_bias_500_650=float(interior[40:BASEMENT_ROW].mean()),
                  mean_bias_below_650=float(interior[BASEMENT_ROW:-4].mean()),
                  basement_ridge_depth_m=float(ridge_rows[ridge_index]*imaging.small.DZ) if slope[ridge_index] > 0 else None,
                  basement_ridge_amp_m_s=float(profile[48:55].max()-profile[46:51].min()),
                  anomaly_rel_l2_err=imaging.small.rms(residual[anomaly]) / imaging.small.rms(truth[anomaly]),
                  anomaly_contrast_relative_l2_err=imaging.small.rms(residual[anomaly]) / 350.)
    return result


def objective_gradient(vp, data, config, wavelet, observed, device, tv_scale=1., time_gain=None, tv_z=1.):
    """原生 L2/SmoothTV 的 m/s 网格梯度，分别求导以核对目标值和预条件前梯度。"""
    survey = imaging.make_survey(data, config, wavelet)
    model = imaging.make_model(vp, data["rho"], config, device, trainable=True)
    wavefield = imaging.make_propagator(model, survey, device).forward(
        checkpoint_segments=imaging.small.CHECKPOINT_SEGMENTS)
    obs = torch.as_tensor(observed, device=device)
    syn = wavefield["p"]
    if time_gain is not None:
        gain = torch.as_tensor(time_gain, device=device, dtype=syn.dtype)[None, :, None]
        syn, obs = syn * gain, obs * gain
    data_loss = imaging.Misfit_waveform_L2(dt=config["dt_s"]).forward(syn, obs)
    # 原生 checkpoint 走 reentrant 路径，沿用 backward 以兼容其反传。
    data_loss.backward()
    g_data = model.vp.grad.detach().cpu().numpy().copy()
    model.vp.grad = None
    regularizer = imaging.SmoothTV()
    regularizer.alphaz = tv_z
    tv = tv_scale * regularizer.forward(model.vp)
    tv.backward()
    g_tv = model.vp.grad.detach().cpu().numpy().copy()
    return float(data_loss.detach()), float(tv.detach()), g_data, g_tv


def gradient_metrics(g_data, g_tv):
    """650 m 与 175 m 各取 ±25 m，同一横向内部域比较 RMS 及梯度方向。"""
    g1 = g_data[:, 8:-8]
    g2 = g_tv[:, 8:-8]
    shallow, deep = slice(12, 17), slice(50, 55)
    rms = imaging.small.rms
    deep_data = rms(g1[deep])
    deep_tv = rms(g2[deep])
    return dict(grad_ratio_deep_to_shallow=deep_data / max(rms(g1[shallow]), 1e-12),
                tv_to_data_grad_ratio_deep=deep_tv / max(deep_data, 1e-12),
                deep_data_tv_cosine=float((g1[deep]*g2[deep]).sum()) /
                max(float(np.linalg.norm(g1[deep])*np.linalg.norm(g2[deep])), 1e-30))


def depth_weight(config, alpha=1.2):
    """返回 [z,1] 无量纲有界幂律权重，归一化后固定上部 50 m。"""
    z = np.arange(imaging.small.NZ) * config["dz_m"]
    weight = np.maximum(z / 175., .2) ** alpha
    active = z >= 50.
    weight /= weight[active].mean()
    return np.where(active, np.minimum(weight, 6.), 0.)[:, None].astype(np.float32)
