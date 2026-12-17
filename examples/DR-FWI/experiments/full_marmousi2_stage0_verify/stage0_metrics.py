"""与 full_marmousi2_17km_overnight/full_metrics.py 100% 同口径的 12.5 m 评测指标。

额外补充左半区 (x <= 8 km) 深度分层指标，且绝不改动原有 8 区域 / 6 深度 / 6 DCT 定义。
"""

import numpy as np

from stage0_common import (
    EVAL_BANDS_12P5M,
    FROZEN_12P5M,
    HOLD,
    SAFE_WS_EVAL,
    base_12p5m_overnight,
    now,
)
from workflow.data_io import load_data, read_json, require, sha256
from workflow.evaluate import holdout_fields, paper_model_metrics
from workflow.model_loss import _build_ws_misfit, resolve_ws_params

DEPTH = ["0.45–1.0", "1.0–1.5", "1.5–2.0", "2.0–2.5", "2.5–3.0", "3.0–3.5"]


def inputs_12p5m():
    """只读加载细网真值、解析初模 [z, x] 与速度上下界 (m/s)，并校验 SHA-256。"""
    manifest = read_json(FROZEN_12P5M / "manifest.json")
    model_path = FROZEN_12P5M / "models_and_geometry.npz"
    actual_sha = sha256(model_path)
    expected_sha = manifest["files"]["models_and_geometry.npz"]
    require(actual_sha == expected_sha, f"frozen_full_12p5m models SHA-256 不匹配: {actual_sha} != {expected_sha}")
    with np.load(model_path, allow_pickle=False) as m:
        vp_true = m["vp_true"].copy()
        vp_start = m["vp_start"].copy()
    return vp_true, vp_start, manifest["vp_bounds_m_s"]


def refine(vp, truth, bounds):
    """将 25 m 粗网 Vp 双线性插值到 2:1 嵌套 12.5 m 节点，限幅、复冻 37 行水层并校验公共节点。"""
    vp = np.asarray(vp, dtype=np.float32)
    require(
        vp.shape == (141, 681)
        and truth.shape == (281, 1361)
        and np.isfinite(vp).all()
        and bounds[0] <= vp.min() <= vp.max() <= bounds[1],
        "粗网模型异常",
    )
    out = np.empty(truth.shape, np.float32)
    out[::2, ::2] = vp
    out[::2, 1::2] = 0.5 * (vp[:, :-1] + vp[:, 1:])
    out[1::2] = 0.5 * (out[:-1:2] + out[2::2])
    np.clip(out, *bounds, out=out)
    out[:37] = truth[:37]
    np.testing.assert_array_equal(out[::2, ::2], vp)
    return out


def _stats(err, keep):
    values = err[keep]
    return dict(
        n=int(values.size),
        rmse=float(np.sqrt(np.mean(values ** 2))),
        bias=float(values.mean()),
    )


def measure(vp, truth, initial):
    """与 full_metrics.py 完全一致：返回 8 区域、6 深度、正交 DCT-II 误差与净位移 (m/s)。"""
    require(
        vp.shape == truth.shape == (281, 1361)
        and np.isfinite(vp).all()
        and np.array_equal(vp[:37], truth[:37]),
        "评测网格或水层变化",
    )
    x, z = np.arange(1361) * 12.5, np.arange(281) * 12.5
    X, Z = x[None, :], z[:, None]
    sed = np.broadcast_to(Z > 450, truth.shape)
    deep = sed & (Z >= 2500)
    masks = dict(
        sediment=sed,
        core=sed & (X >= 2000) & (X <= 15000) & (Z <= 2500),
        deep=deep,
        deep_left=deep & (X < 3000),
        deep_center=deep & (X >= 3000) & (X <= 14000),
        deep_right=deep & (X > 14000),
        high=sed & (truth >= 4000),
        low=sed & (truth < 1400),
    )
    err = vp.astype(float) - truth
    regions = {k: _stats(err, v) for k, v in masks.items() if v.any()}
    bounds = [450, 1000, 1500, 2000, 2500, 3000, 3500]
    layers = {
        k: _stats(err, sed & (Z >= a) & ((Z < b) if b < 3500 else (Z <= b)))
        for k, a, b in zip(DEPTH, bounds[:-1], bounds[1:], strict=True)
    }
    require(sum(d["n"] for d in layers.values()) == int(sed.sum()), "深度分层未闭合")
    spec = paper_model_metrics(vp, truth, x, z, sed)
    dct = spec["wavelength_rmse_m_s"]
    return dict(
        regions=regions,
        depth=layers,
        dct=dct,
        parseval_m2_s2=spec["parseval_difference_m2_s2"],
        long_rmse=float(np.hypot(dct[">800"], dct["400–800"])),
        net_rms=float(np.sqrt(np.mean((vp[sed].astype(float) - initial[sed]) ** 2))),
    )


def measure_left_depth(vp, truth, x_max_m=8000.0):
    """统计左半区 (x <= 8 km) 6 层深度分层及上覆层 (0.45-2.0 km) / 深层 (2.5-3.5 km) 聚合指标。"""
    x, z = np.arange(1361) * 12.5, np.arange(281) * 12.5
    X, Z = x[None, :], z[:, None]
    left_sed = (Z > 450) & (X <= x_max_m)
    err = vp.astype(float) - truth
    bounds = [450, 1000, 1500, 2000, 2500, 3000, 3500]
    layers = {
        k: _stats(err, left_sed & (Z >= a) & ((Z < b) if b < 3500 else (Z <= b)))
        for k, a, b in zip(DEPTH, bounds[:-1], bounds[1:], strict=True)
    }
    require(sum(d["n"] for d in layers.values()) == int(left_sed.sum()), "左半区深度分层未闭合")
    return dict(
        x_max_m=float(x_max_m),
        all=_stats(err, left_sed),
        overburden_0p45_2p0=_stats(err, left_sed & (Z < 2000)),
        mid_2p0_2p5=_stats(err, left_sed & (Z >= 2000) & (Z < 2500)),
        deep_2p5_3p5=_stats(err, left_sed & (Z >= 2500)),
        layers=layers,
    )


def holdout_12p5m(models, entries, *, bands=None, max_vel=4800.0):
    """在 frozen_full_12p5m 的 band_8p5 / band_15 12 炮留出集上做同口径相对 L2 与 WS-dUOT 评测。"""
    import torch
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache

    cfg = base_12p5m_overnight(max_vel=max_vel)
    selected_bands = EVAL_BANDS_12P5M if bands is None else bands
    params = {}
    for key, hz in selected_bands.items():
        print(now(), "holdout_12p5m", key, flush=True)
        stage = dict(file=key, band_hz=hz)
        b = load_data(cfg, stage=stage)
        np.testing.assert_array_equal(b["holdout_ids"] - 1, HOLD)
        ref, predict = holdout_fields(cfg, b, "cuda:0", stage=stage)
        mask = b["holdout_mask"]
        params[key] = resolve_ws_params(0.001, 9001, hz, SAFE_WS_EVAL)
        ws = _build_ws_misfit(0.001, 9001, hz, torch.as_tensor(mask, device="cuda:0"), SAFE_WS_EVAL)
        den = np.array([np.sum(x.astype(float) ** 2) for x in ref])
        require((den > 0).all(), "留出炮无能量")
        for entry, vp in zip(entries, models, strict=True):
            pred = predict(vp)
            num = np.array([np.sum((x.astype(float) - y) ** 2) for x, y in zip(pred, ref, strict=True)])
            scores = []
            with torch.no_grad():
                for ids in np.array_split(np.arange(12), 6):
                    val = ws.trace_losses(
                        torch.as_tensor(pred[ids], device="cuda:0"),
                        torch.as_tensor(ref[ids], device="cuda:0"),
                        shot_index=ids,
                    )
                    scores.extend(val.double().sum(1).cpu().tolist())
            require(np.isfinite(scores).all() and np.isfinite(num).all(), "留出误差非有限")
            shots = [
                dict(
                    index_0based=int(s),
                    x_m=float(b["holdout"]["source_x"][i] * 12.5),
                    valid=int(mask[i].sum()),
                    relative_l2=float(np.sqrt(num[i] / den[i])),
                    ws_duot=float(scores[i]),
                )
                for i, s in enumerate(HOLD)
            ]
            entry.setdefault("holdout", {})[key] = dict(
                relative_l2=float(np.sqrt(num.sum() / den.sum())),
                ws_duot=float(sum(scores)),
                per_shot=shots,
            )
        del ws, predict, b
        release_cuda_cache()
    return params
