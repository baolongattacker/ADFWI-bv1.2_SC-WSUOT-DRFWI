"""纯 NumPy 评价。速度 [z,x] 用 m/s，波形 [炮,时间,道] 使用共同处理口径。"""

import numpy as np

from .data import _mask, _velocity, validate_results


def model_metrics(vp, truth, mask, *, pcc=False, snr=False):
    """返回有效域节点数、RMSE、Bias（m/s）和相对 L2（%），可选 PCC、SNR（dB）。"""
    truth = _velocity("truth", truth)
    vp = _velocity("vp", vp, truth.shape)
    mask = _mask("mask", mask, truth.shape)
    target = truth[mask].astype(np.float64)
    model = vp[mask].astype(np.float64)
    # 先升精度再相减。正偏差代表高估，固定区域不进入归一化分母。
    error = model - target
    relative = np.linalg.norm(error) / np.linalg.norm(target)
    values = dict(nodes=int(error.size), rmse_m_s=float(np.sqrt(np.mean(error ** 2))),
                  bias_m_s=float(error.mean()), relative_l2_pct=float(100 * relative))
    if pcc:
        a, b = model - model[0], target - target[0]
        a -= a.mean()
        b -= b.mean()
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        values["pcc"] = float(np.dot(a, b) / denominator) if denominator else None
    if snr:
        values["snr_db"] = float(-20 * np.log10(relative)) if relative else float("inf")
    return values


def evaluate_models(reference, results, *, pcc=False, snr=False):
    """返回各状态、各区域的模型指标行。公共初模只计一次，缺失的接力初模不代填。"""
    results = validate_results(reference, results)
    fields = [("initial", "initial", reference.vp_initial)]
    for result in results:
        if result.vp_start is not None:
            fields.append((result.method_id, "start", result.vp_start))
        fields.append((result.method_id, "final", result.vp_final))
    masks = {"effective": reference.eval_mask, **reference.regions}
    return [
        dict(method_id=method, state=state, region=region,
             **model_metrics(vp, reference.vp_true, mask, pcc=pcc, snr=snr))
        for method, state, vp in fields for region, mask in masks.items()
    ]


def mean_cc(waveforms, *, relative_threshold=1e-12):
    """逐道去均值 Pearson 相关系数的等权均值。返回两端阈值、保留及剔除道数。"""
    if not 0 <= relative_threshold < 1:
        raise ValueError("invalid CC relative threshold")
    obs = waveforms.observed.astype(np.float64)
    pred = waveforms.predicted.astype(np.float64)
    # 先平移到首样点，避免非整数常值道因均值舍入产生假能量。
    obs -= obs[:, :1, :]
    pred -= pred[:, :1, :]
    obs -= obs.mean(axis=1, keepdims=True)
    pred -= pred.mean(axis=1, keepdims=True)
    # 每端单独定标，任一端低能量均剔除。无有效道时均值没有定义。
    obs_std = np.sqrt(np.mean(obs ** 2, axis=1))
    pred_std = np.sqrt(np.mean(pred ** 2, axis=1))
    obs_cut = float(relative_threshold * obs_std.max())
    pred_cut = float(relative_threshold * pred_std.max())
    valid = (obs_std > obs_cut) & (pred_std > pred_cut)
    n = int(valid.sum())
    cc = None
    if n:
        covariance = np.mean(obs * pred, axis=1)
        cc = float(np.mean(covariance[valid] / (obs_std[valid] * pred_std[valid])))
    return dict(mean_cc=cc, n_valid=n, n_excluded=int(valid.size - n),
                relative_threshold=relative_threshold, observed_std_threshold=obs_cut,
                predicted_std_threshold=pred_cut)


def waveform_metrics(pair, *, relative_threshold=1e-12):
    """全炮、全时窗整体相对 L2（比值）与逐道 CC，无任何显示增益或裁剪。"""
    obs = pair.observed.astype(np.float64)
    norm = np.linalg.norm(obs)
    if not norm > 0:
        raise ValueError("zero energy observed data")
    ratio = float(np.linalg.norm(pair.predicted - obs) / norm)
    return dict(relative_l2=ratio, **mean_cc(pair, relative_threshold=relative_threshold))
