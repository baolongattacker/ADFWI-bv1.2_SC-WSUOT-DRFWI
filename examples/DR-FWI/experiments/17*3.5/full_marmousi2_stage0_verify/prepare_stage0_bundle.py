"""步骤一：在 mars GPU 1 上构建 1.5–4.5 Hz 双偏移距冻结归档 (frozen_stage0_25m/)。

特性：
1. 只读复用 frozen_full_12p5m/models_and_geometry.npz 并核对 SHA-256；
2. 沉积层施加 sigma=0.7 细格抗混叠低通平滑后 [::2, ::2] 重采样（水层 19 行零跨海底平滑）；
3. 3.5 Hz Ricker + 4 阶零相位 Butterworth [1.5, 4.5] Hz 带通，生成 band_4p5_off6km 与 band_4p5_off11km；
4. 120 格 CPML 合成参考散射场、32 格 CPML 合成均匀水直达波、4 炮 32 vs 120 CPML 与 25 m vs 12.5 m 跨网 QC；
5. 通过 workflow.data_io.write_observation_bundle 落盘并按 load_data 复读验收。
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage0_common import (  # noqa: E402
    BAND_HZ,
    FROZEN_12P5M,
    FROZEN_25M,
    GPU_UUID,
    HOLD,
    base_25m,
    bind_gpu1,
    environment,
    now,
)
from workflow.data_io import (  # noqa: E402
    backend_fingerprint,
    cosine_record_taper,
    load_data,
    read_json,
    require,
    save_json,
    sha256,
    write_observation_bundle,
)

SAMPLE_SHOTS = [0, 27, 56, 83]
ANTI_ALIAS_SIGMA_FINE = 0.7
RICKER_HZ = 3.5
PADDING_S = 2.0
SOURCE_TAPER_S = 0.25
RECORD_TAPER_S = 0.50
REF_PML_25M = 120
INV_PML_25M = 32
REF_PML_12P5M = 160
CPML_LIMIT = 0.02
PPW_LIMIT = 8.5


def build_wavelet(delay_s=1.0):
    """在 1 ms (nt=9001, T=9.0 s) 生成 3.5 Hz Ricker + 4 阶零相位 [1.5, 4.5] Hz 带通子波，并返回细/粗子波与 QC。"""
    dt_fine = 0.001
    nt_fine = 9001
    pad = int(round(PADDING_S / dt_fine))
    t = np.arange(nt_fine, dtype=np.float64) * dt_fine
    q = (np.pi * RICKER_HZ * (t - delay_s)) ** 2
    master = ((1.0 - 2.0 * q) * np.exp(-q)).astype(np.float32)
    sos = butter(4, BAND_HZ, btype="bandpass", fs=1.0 / dt_fine, output="sos")
    w_raw = sosfiltfilt(sos, np.pad(master, pad))[pad:-pad].astype(np.float32)
    taper = 0.5 * (1.0 - np.cos(np.pi * np.clip(t / SOURCE_TAPER_S, 0.0, 1.0)))
    w_fine = (w_raw * taper).astype(np.float32)
    w_coarse = w_fine[::2].copy()
    require(w_fine.shape == (9001,) and w_coarse.shape == (4501,), "子波长度异常")
    require(np.isfinite(w_fine).all() and np.isfinite(w_coarse).all(), "子波非有限")
    require(abs(float(w_coarse[0])) < 1e-4 and abs(float(w_fine[0])) < 1e-4, f"|wavelet[0]| 超限: {w_coarse[0]}")

    freqs = np.fft.rfftfreq(len(w_coarse), d=0.002)
    power = np.abs(np.fft.rfft(w_coarse.astype(np.float64))) ** 2
    total_e = float(power.sum())
    peak_hz = float(freqs[int(np.argmax(power))])
    e_1p5_3p5 = float(power[(freqs >= 1.5) & (freqs <= 3.5)].sum() / total_e)
    e_1p5_4p5 = float(power[(freqs >= 1.5) & (freqs <= 4.5)].sum() / total_e)
    e_above_4p5 = float(power[freqs > 4.5].sum() / total_e)
    require(2.5 <= peak_hz <= 3.8, f"子波谱峰 {peak_hz:.4f} Hz 未落在 [2.5, 3.8] Hz")

    info = dict(
        ricker_hz=RICKER_HZ,
        delay_s=float(delay_s),
        padding_s=PADDING_S,
        source_taper_s=SOURCE_TAPER_S,
        butter_order=4,
        zero_phase=True,
        band_hz=BAND_HZ,
        dt_fine_s=dt_fine,
        nt_fine=nt_fine,
        dt_coarse_s=0.002,
        nt_coarse=4501,
        duration_s=9.0,
        max_abs=float(np.max(np.abs(w_coarse))),
        abs_t0=float(abs(w_coarse[0])),
        abs_t0_before_taper=float(abs(w_raw[0])),
        peak_freq_hz=peak_hz,
        energy_frac_1p5_3p5=e_1p5_3p5,
        energy_frac_1p5_4p5=e_1p5_4p5,
        energy_frac_above_4p5=e_above_4p5,
        peak_in_target_range=bool(2.5 <= peak_hz <= 3.8),
        t0_lt_1e4=bool(abs(float(w_coarse[0])) < 1e-4),
    )
    return w_fine, w_coarse, info


def load_and_resample():
    """只读读取 frozen_full_12p5m 并构造抗混叠 25 m 粗网模型与几何。"""
    manifest_path = FROZEN_12P5M / "manifest.json"
    qc_path = FROZEN_12P5M / "qc_report.json"
    model_path = FROZEN_12P5M / "models_and_geometry.npz"

    manifest = read_json(manifest_path)
    qc_12p5m = read_json(qc_path)
    manifest_sha = sha256(manifest_path)
    model_sha = sha256(model_path)
    require(qc_12p5m.get("passed") is True, "上游 frozen_full_12p5m QC 未通过")
    require(qc_12p5m.get("manifest_sha256") == manifest_sha, "上游 manifest SHA-256 校验失败")
    require(manifest["files"]["models_and_geometry.npz"] == model_sha, "上游 models_and_geometry.npz SHA-256 校验失败")

    with np.load(model_path, allow_pickle=False) as m:
        vp_true_f = m["vp_true"].astype(np.float32).copy()
        vp_start_f = m["vp_start"].astype(np.float32).copy()
        rho_f = m["rho"].astype(np.float32).copy()
        sx_f = m["source_x"].astype(np.int64).copy()
        sz_f = m["source_z"].astype(np.int64).copy()
        rx_f = m["receiver_x"].astype(np.int64).copy()
        rz_f = m["receiver_z"].astype(np.int64).copy()
        train_idx = m["train_indices"].astype(np.int64).copy()
        hold_idx = m["holdout_indices"].astype(np.int64).copy()

    bounds = [float(v) for v in manifest["vp_bounds_m_s"]]
    require(bounds == [900.0, 4800.0], f"vp_bounds 异常: {bounds}")
    require(vp_true_f.shape == (281, 1361), f"细网尺寸异常: {vp_true_f.shape}")
    require(len(train_idx) == 72 and len(hold_idx) == 12, "训练/留出炮数异常")
    np.testing.assert_array_equal(hold_idx, HOLD)
    require(np.all(sx_f % 2 == 0) and np.all(rx_f % 2 == 0), "炮检 x 索引非偶数，无法精确折半")
    require(np.all(sz_f == 2) and np.all(rz_f == 2), "炮检 z 索引非 2")
    require(np.all(vp_true_f[:37] == 1500.0), "细网水层速度非 1500 m/s")
    water_rho = float(rho_f[0, 0])
    require(np.all(rho_f[:37] == water_rho), "细网水层密度非均匀")

    # 抗混叠重采样：仅对沉积层 [37:] 施加高斯低通，不跨海底 (row 36 -> 37) 平滑
    vp_aa = vp_true_f.astype(np.float64).copy()
    rho_aa = rho_f.astype(np.float64).copy()
    vp_aa[37:] = gaussian_filter(vp_true_f[37:].astype(np.float64), sigma=ANTI_ALIAS_SIGMA_FINE, mode="nearest")
    rho_aa[37:] = gaussian_filter(rho_f[37:].astype(np.float64), sigma=ANTI_ALIAS_SIGMA_FINE, mode="nearest")
    vp_true_c = vp_aa[::2, ::2].astype(np.float32).copy()
    rho_c = rho_aa[::2, ::2].astype(np.float32).copy()
    np.clip(vp_true_c, bounds[0], bounds[1], out=vp_true_c)
    vp_true_c[:19] = 1500.0
    rho_c[:19] = rho_f[0, 0]

    # 粗网初模：沿用上游 manifest 中同一全精度 1D 线性公式（1093.6899 + 0.8862013 * z）并冻结 19 行水层
    slope, intercept = manifest["preparation"]["source"]["linear_slope_intercept"]
    z_c = np.arange(141, dtype=np.float64) * 25.0
    vp_start_c = np.broadcast_to((intercept + slope * z_c)[:, None], (141, 681)).astype(np.float32).copy()
    vp_start_c[:19] = 1500.0
    np.clip(vp_start_c, bounds[0], bounds[1], out=vp_start_c)
    np.testing.assert_array_equal(vp_start_c, vp_start_f[::2, ::2])

    sx_c = (sx_f // 2).astype(np.int64)
    rx_c = (rx_f // 2).astype(np.int64)
    sz_c = np.ones_like(sx_c, dtype=np.int64)
    rz_c = np.ones_like(rx_c, dtype=np.int64)

    require(vp_true_c.shape == (141, 681) and rho_c.shape == (141, 681), "粗网尺寸异常")
    require(np.all(vp_true_c[:19] == 1500.0) and np.all(rho_c[:19] == rho_f[0, 0]), "粗网水层未精确锁定")
    require(np.all(vp_start_c[:19] == 1500.0), "粗网初模水层未锁定")
    require(np.all(vp_true_c[19:] > 1500.0) or vp_true_c[19].min() > 1500.0, "海底速度跃变异常")

    coarse = dict(
        vp_true=vp_true_c,
        vp_start=vp_start_c,
        rho=rho_c,
        dx_m=25.0,
        dz_m=25.0,
        dt_s=0.002,
        water_rows=19,
        bounds=bounds,
        source_x=sx_c,
        source_z=sz_c,
        receiver_x=rx_c,
        receiver_z=rz_c,
        train_indices=train_idx,
        holdout_indices=hold_idx,
    )
    fine = dict(
        vp_true=vp_true_f,
        vp_start=vp_start_f,
        rho=rho_f,
        dx_m=12.5,
        dz_m=12.5,
        dt_s=0.001,
        water_rows=37,
        bounds=bounds,
        source_x=sx_f,
        source_z=sz_f,
        receiver_x=rx_f,
        receiver_z=rz_f,
        train_indices=train_idx,
        holdout_indices=hold_idx,
    )
    provenance = dict(
        source_bundle=str(FROZEN_12P5M),
        source_manifest_sha256=manifest_sha,
        source_models_sha256=model_sha,
        source_qc_sha256=sha256(qc_path),
        anti_alias_sigma_fine=ANTI_ALIAS_SIGMA_FINE,
        anti_alias_mode="nearest",
        anti_alias_sediment_only=True,
        linear_slope_intercept=[float(slope), float(intercept)],
        vp_start_exact_match_fine_even_nodes=True,
        fine_vp_min_max=[float(vp_true_f.min()), float(vp_true_f.max())],
        coarse_vp_min_max=[float(vp_true_c.min()), float(vp_true_c.max())],
        water_vp_m_s=1500.0,
        water_rho_kg_m3=water_rho,
    )
    return coarse, fine, provenance


def propagate_batched(torch, model, wavelet, cells, ids, *, water, cfg, batch_size):
    """在单卡 cuda:0 (GPU 1) 分批无梯度正演，返回压力 [len(ids), nt, nrec] FP32。"""
    from ADFWI.propagator.acoustic_deepwave import release_cuda_cache
    from workflow.model_loss import operator

    vp, rho = model["vp_true"], model["rho"]
    if water:
        vp = np.full_like(vp, vp[0, 0])
        rho = np.full_like(rho, rho[0, 0])

    ids = np.asarray(ids, dtype=np.int64)
    out = np.empty((len(ids), len(wavelet), len(model["receiver_x"])), dtype=np.float32)
    pos = 0
    for chunk in np.array_split(ids, max(1, int(np.ceil(len(ids) / batch_size)))):
        case = dict(model, rho=rho, source_x=model["source_x"][chunk], source_z=model["source_z"][chunk])
        with torch.no_grad():
            prop, _ = operator(case, vp, wavelet, cells, "cuda:0", cfg=cfg, bounds=model["bounds"])
            p = prop.forward(checkpoint_segments=0)["p"].cpu().numpy()
            require(
                prop.last_run_info.step_ratio == 1
                and p.shape == (len(chunk), len(wavelet), len(model["receiver_x"]))
                and np.isfinite(p).all(),
                f"CFL 或压力异常 (cells={cells}, dx={model['dx_m']})",
            )
        out[pos : pos + len(chunk)] = p
        pos += len(chunk)
        del prop, p
    release_cuda_cache()
    return out


def rel_l2_masked(a, b, valid):
    """计算逐炮及合并有效道相对 L2，FP64 能量规约。"""
    sums = []
    for x, y, keep in zip(a, b, valid, strict=True):
        ref = y[:, keep].astype(np.float64)
        diff = x[:, keep].astype(np.float64) - ref
        sums.append([np.square(diff).sum(), np.square(ref).sum()])
    n, d = np.array(sums, dtype=np.float64).T
    require(np.isfinite(n + d).all() and (d > 0).all(), "散射场非有限或零能量")
    return dict(relative_l2=float(np.sqrt(n.sum() / d.sum())), per_shot=np.sqrt(n / d).tolist())


def scalar_fit_residual(coarse_field, fine_field, valid):
    """与 full_marmousi2_17km_overnight/audit_grids.py 100% 一致的标量拟合后相对残差。"""
    x = coarse_field.transpose(0, 2, 1)[valid].astype(np.float64).ravel()
    y = fine_field.transpose(0, 2, 1)[valid].astype(np.float64).ravel()
    alpha = float((x @ y) / (x @ x))
    return dict(
        raw_relative_l2=float(np.linalg.norm(x - y) / np.linalg.norm(y)),
        norm_ratio=float(np.linalg.norm(x) / np.linalg.norm(y)),
        scale_coarse_to_fine=alpha,
        residual_after_scalar_fit=float(np.linalg.norm(alpha * x - y) / np.linalg.norm(y)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay-s", type=float, default=1.0)
    args = parser.parse_args()

    require(not FROZEN_25M.exists(), f"目标归档已存在，拒绝覆盖: {FROZEN_25M}")
    torch, gpu_info = bind_gpu1()
    runtime = environment()
    t_start = time.perf_counter()

    print(f"{now()} GPU locked: {gpu_info['device_name']} {gpu_info['device_uuid']}", flush=True)
    coarse, fine, model_prov = load_and_resample()
    w_fine, w_coarse, wave_info = build_wavelet(delay_s=args.delay_s)
    print(
        f"{now()} Wavelet QC: peak={wave_info['peak_freq_hz']:.4f} Hz, "
        f"E[1.5-3.5]={wave_info['energy_frac_1p5_3p5']:.2%}, "
        f"E[1.5-4.5]={wave_info['energy_frac_1p5_4p5']:.2%}, "
        f"|w[0]|={wave_info['abs_t0']:.2e}",
        flush=True,
    )

    # 双偏移距掩码
    offsets_m = np.abs(coarse["source_x"][:, None] - coarse["receiver_x"][None, :]) * coarse["dx_m"]
    mask_6km = offsets_m <= 6000.0
    mask_11km = offsets_m <= 11000.0
    print(
        f"{now()} Masks: <=6km valid={int(mask_6km.sum())} "
        f"(train={int(mask_6km[coarse['train_indices']].sum())}), "
        f"<=11km valid={int(mask_11km.sum())} "
        f"(train={int(mask_11km[coarse['train_indices']].sum())})",
        flush=True,
    )

    # PPW 门禁
    vp_min_gas_sand = float(fine["vp_true"].min())
    vp_min_coarse = float(coarse["vp_true"].min())
    ppw_gas_sand = vp_min_gas_sand / (BAND_HZ[1] * coarse["dx_m"])
    ppw_coarse_min = vp_min_coarse / (BAND_HZ[1] * coarse["dx_m"])
    ppw_passed = bool(ppw_gas_sand >= PPW_LIMIT)
    print(
        f"{now()} PPW @ 4.5 Hz / 25 m: gas_sand({vp_min_gas_sand:.2f} m/s)={ppw_gas_sand:.3f}, "
        f"coarse_min({vp_min_coarse:.2f} m/s)={ppw_coarse_min:.3f} (limit>={PPW_LIMIT}, passed={ppw_passed})",
        flush=True,
    )

    cfg_25m = base_25m(max_vel=coarse["bounds"][1])
    cfg_12p5m_low = dict(
        dataset="custom_acoustic",
        backend="deepwave",
        pml=dict(
            type="deepwave_cpml",
            cells=REF_PML_12P5M,
            max_vel_m_s=float(fine["bounds"][1]),
            pml_freq_hz=3.5,
            accuracy=4,
            strict_step_ratio_one=True,
            free_surface=False,
        ),
    )

    ids_all = np.arange(84, dtype=np.int64)
    sample = np.asarray(SAMPLE_SHOTS, dtype=np.int64)
    taper_25m = cosine_record_taper(len(w_coarse), coarse["dt_s"], RECORD_TAPER_S)[None, :, None]
    taper_12p5m = cosine_record_taper(len(w_fine), fine["dt_s"], RECORD_TAPER_S)[None, :, None]

    # 1. 25 m 120 格 CPML 全 84 炮参考场：p_true_120 - p_direct_120 并加 0.5 s 末端窗
    print(f"{now()} Forward 25m 120-CPML direct (84 shots)...", flush=True)
    p_direct_120 = propagate_batched(torch, coarse, w_coarse, REF_PML_25M, ids_all, water=True, cfg=cfg_25m, batch_size=14)
    print(f"{now()} Forward 25m 120-CPML true (84 shots)...", flush=True)
    obs_120 = propagate_batched(torch, coarse, w_coarse, REF_PML_25M, ids_all, water=False, cfg=cfg_25m, batch_size=14)
    obs_120 -= p_direct_120
    obs_120 *= taper_25m
    del p_direct_120

    # 2. 25 m 32 格 CPML 全 84 炮均匀水直达波
    print(f"{now()} Forward 25m 32-CPML direct (84 shots)...", flush=True)
    direct_32 = propagate_batched(torch, coarse, w_coarse, INV_PML_25M, ids_all, water=True, cfg=cfg_25m, batch_size=28)

    # 3. 25 m 32 格 CPML 4 炮抽检：32 vs 120 CPML 门禁 (< 2.0%)
    print(f"{now()} Forward 25m 32-CPML true (4 sample shots {SAMPLE_SHOTS})...", flush=True)
    p_true_32_s = propagate_batched(torch, coarse, w_coarse, INV_PML_25M, sample, water=False, cfg=cfg_25m, batch_size=4)
    scat_32_s = (p_true_32_s - direct_32[sample]) * taper_25m
    cpml_11km = rel_l2_masked(scat_32_s, obs_120[sample], mask_11km[sample])
    cpml_6km = rel_l2_masked(scat_32_s, obs_120[sample], mask_6km[sample])
    cpml_passed = bool(cpml_11km["relative_l2"] < CPML_LIMIT and cpml_6km["relative_l2"] < CPML_LIMIT)
    print(
        f"{now()} CPML QC (32 vs 120, 4 shots): off11km={cpml_11km['relative_l2']:.4%}, "
        f"off6km={cpml_6km['relative_l2']:.4%} (limit<{CPML_LIMIT:.1%}, passed={cpml_passed})",
        flush=True,
    )

    # 4. 12.5 m 160 格 CPML 4 炮抽检：跨网格标量拟合后相对残差
    print(f"{now()} Forward 12.5m 160-CPML direct+true (4 sample shots {SAMPLE_SHOTS})...", flush=True)
    p_direct_f_s = propagate_batched(torch, fine, w_fine, REF_PML_12P5M, sample, water=True, cfg=cfg_12p5m_low, batch_size=2)
    p_true_f_s = propagate_batched(torch, fine, w_fine, REF_PML_12P5M, sample, water=False, cfg=cfg_12p5m_low, batch_size=2)
    scat_f_s = (p_true_f_s - p_direct_f_s) * taper_12p5m
    scat_f_s_dec = scat_f_s[:, ::2, :].copy()
    del p_direct_f_s, p_true_f_s, scat_f_s

    cross_120_11km = scalar_fit_residual(obs_120[sample], scat_f_s_dec, mask_11km[sample])
    cross_120_6km = scalar_fit_residual(obs_120[sample], scat_f_s_dec, mask_6km[sample])
    cross_32_11km = scalar_fit_residual(scat_32_s, scat_f_s_dec, mask_11km[sample])
    # 同时记录逐炮标量拟合残差
    cross_per_shot_11km = [
        scalar_fit_residual(obs_120[s : s + 1], scat_f_s_dec[i : i + 1], mask_11km[s : s + 1])["residual_after_scalar_fit"]
        for i, s in enumerate(SAMPLE_SHOTS)
    ]
    print(
        f"{now()} Cross-grid QC (25m/120 vs 12.5m/160 dec, 4 shots): "
        f"off11km scalar_fit_res={cross_120_11km['residual_after_scalar_fit']:.4%} "
        f"(alpha={cross_120_11km['scale_coarse_to_fine']:.4f}, overnight_8p5hz=23.03%), "
        f"off6km={cross_120_6km['residual_after_scalar_fit']:.4%}, "
        f"25m/32_off11km={cross_32_11km['residual_after_scalar_fit']:.4%}",
        flush=True,
    )

    # 5. 写入冻结归档 frozen_stage0_25m/（两个共享波形、仅掩码不同的 band 条目）
    prep = dict(subtract_direct=True, record_taper_s=RECORD_TAPER_S)
    bands = dict(
        band_4p5_off6km=dict(
            obs=obs_120,
            direct=direct_32,
            wavelet=w_coarse,
            mask=mask_6km,
            band_hz=BAND_HZ,
            obs_preprocessed=True,
            preprocessing=prep,
        ),
        band_4p5_off11km=dict(
            obs=obs_120,
            direct=direct_32,
            wavelet=w_coarse,
            mask=mask_11km,
            band_hz=BAND_HZ,
            obs_preprocessed=True,
            preprocessing=prep,
        ),
    )
    fp = dict(
        backend_fingerprint(cfg_25m),
        reference_pml_cells=REF_PML_25M,
        inversion_pml_cells=INV_PML_25M,
    )
    print(f"{now()} Writing observation bundle to {FROZEN_25M}...", flush=True)
    write_observation_bundle(
        FROZEN_25M,
        backend_fp=fp,
        **coarse,
        bands=bands,
        provenance=dict(
            model=model_prov,
            wavelet=wave_info,
            runtime=runtime,
            gpu=gpu_info,
            script_sha256=sha256(__file__),
            reference_dx_m=25.0,
        ),
    )

    # 6. 按训练接口 load_data 逐 band 复读验收
    print(f"{now()} Verifying bundle via workflow.data_io.load_data...", flush=True)
    for key, payload in bands.items():
        b = load_data(cfg_25m, stage=dict(file=key, band_hz=BAND_HZ))
        for prefix, ids in (("", coarse["train_indices"]), ("holdout_", coarse["holdout_indices"])):
            np.testing.assert_array_equal(b[prefix + "ids"] - 1, ids)
            for field in ("mask", "obs", "direct"):
                np.testing.assert_array_equal(b[prefix + field], payload[field][ids])
        require(b["obs_preprocessed"] is True and np.array_equal(b["pulse"], payload["wavelet"]), f"{key} 复读失败")
        del b

    overall_passed = bool(
        wave_info["peak_in_target_range"]
        and wave_info["t0_lt_1e4"]
        and ppw_passed
        and cpml_passed
    )
    qc = dict(
        passed=overall_passed,
        finished=now(),
        elapsed_seconds=float(time.perf_counter() - t_start),
        gpu=gpu_info,
        runtime=runtime,
        model=model_prov,
        wavelet=wave_info,
        masks=dict(
            off6km_total=int(mask_6km.sum()),
            off6km_train=int(mask_6km[coarse["train_indices"]].sum()),
            off6km_holdout=int(mask_6km[coarse["holdout_indices"]].sum()),
            off11km_total=int(mask_11km.sum()),
            off11km_train=int(mask_11km[coarse["train_indices"]].sum()),
            off11km_holdout=int(mask_11km[coarse["holdout_indices"]].sum()),
        ),
        ppw=dict(
            f_max_hz=BAND_HZ[1],
            dx_m=coarse["dx_m"],
            vp_min_gas_sand_m_s=vp_min_gas_sand,
            vp_min_coarse_aa_m_s=vp_min_coarse,
            ppw_gas_sand=ppw_gas_sand,
            ppw_coarse_aa=ppw_coarse_min,
            limit=PPW_LIMIT,
            passed=ppw_passed,
        ),
        cpml=dict(
            sample_shots=SAMPLE_SHOTS,
            inversion_cells=INV_PML_25M,
            reference_cells=REF_PML_25M,
            pml_freq_hz=3.5,
            limit=CPML_LIMIT,
            passed=cpml_passed,
            off11km=cpml_11km,
            off6km=cpml_6km,
        ),
        cross_grid=dict(
            sample_shots=SAMPLE_SHOTS,
            coarse_ref="25m/120 (anti-aliased sigma=0.7 fine)",
            fine_ref=f"12.5m/{REF_PML_12P5M} (decimated [::2], pml_freq=3.5)",
            overnight_8p5hz_scalar_fit_residual=0.23029157304169073,
            off11km_25m120_vs_12p5m160=cross_120_11km,
            off6km_25m120_vs_12p5m160=cross_120_6km,
            off11km_25m32_vs_12p5m160=cross_32_11km,
            off11km_per_shot_scalar_fit_residual=cross_per_shot_11km,
        ),
        manifest_sha256=sha256(FROZEN_25M / "manifest.json"),
        load_data_verified=True,
        step_ratio=1,
    )
    save_json(FROZEN_25M / "qc_report.json", qc)
    print(f"{now()} DONE frozen_stage0_25m passed={overall_passed} elapsed={qc['elapsed_seconds']:.1f}s", flush=True)
    require(overall_passed, "Stage 0 冻结归档 QC 门禁未通过，请检查 qc_report.json")


if __name__ == "__main__":
    main()
