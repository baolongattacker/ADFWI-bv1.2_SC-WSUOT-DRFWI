"""Step 1b：完整 12.5 m Marmousi-2（17 km × 3 km 去水层，1361×241）12 s 长记录 split_pml 复核。

验证 32 / 40 / 64 格（400 / 500 / 800 m 物理厚度）在 16.9 km 超大偏移距掠入射与 12 s 长记录下的精度与稳定性，
同时统计真值模型各时间窗（0–6 / 6–8 / 8–10 / 10–12 s）的地震波能量分布以辅助确定记录时长。
"""

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import obspy
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfilt
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPT_DIR))

from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator
from ADFWI.survey import Receiver, Source, Survey

MODEL_DIR = SCRIPT_DIR.parents[0] / "datasets" / "marmousi2_source"
OUT_DIR = SCRIPT_DIR / "data" / "marmousi_12p5m_split_pml_qc"


def rms(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))


def rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(rms(a - b) / max(rms(b), 1.0e-30))


def make_ricker(nt: int, dt: float, f0: float, t0: float = 0.45) -> np.ndarray:
    t = np.arange(nt, dtype=np.float64) * dt
    arg = math.pi * f0 * (t - t0)
    return (1.0 - 2.0 * arg * arg) * np.exp(-arg * arg)


def load_full_marmousi_12p5m(z_start_m: float = 500.0):
    """从原始 1.25 m SEG-Y 做变密度等效介质（1/K 与 rho）抗混叠 10× 下采样到 12.5 m，零过冲。"""
    vp_raw = np.array(
        [tr.data for tr in obspy.read(str(MODEL_DIR / "vp_marmousi-ii.segy.gz"), format="segy")],
        dtype=np.float64,
    ) * 1.0e3  # (13601, 2801) [x, z]
    rho_raw = np.array(
        [tr.data for tr in obspy.read(str(MODEL_DIR / "density_marmousi-ii.segy.gz"), format="segy")],
        dtype=np.float64,
    ) * 1.0e3

    # 等效体积压缩率 invK = 1 / (rho * vp^2) 与密度 rho 做抗混叠高斯滤波（sigma=4.0 对应 10× 下采样）
    inv_k_raw = 1.0 / (rho_raw * vp_raw * vp_raw)
    rho_filt = gaussian_filter(rho_raw, sigma=4.0, mode="nearest")
    inv_k_filt = gaussian_filter(inv_k_raw, sigma=4.0, mode="nearest")
    del vp_raw, rho_raw, inv_k_raw

    iz0 = int(round(z_start_m / 1.25))  # 400 -> 500.0 m
    rho_12p5 = rho_filt[::10, iz0::10].T.astype(np.float32)  # [z, x] -> (241, 1361)
    inv_k_12p5 = inv_k_filt[::10, iz0::10].T
    vp_12p5 = np.sqrt(1.0 / (rho_12p5.astype(np.float64) * inv_k_12p5)).astype(np.float32)
    return vp_12p5, rho_12p5


def forward_split(vp, rho, src_x, rcv_x, acq_z, dx, dt, f0, wavelet, nabc, vmax, device):
    nz, nx = vp.shape
    nt = len(wavelet)
    source = Source(nt, dt, f0)
    for ix in src_x:
        source.add_source(int(ix), acq_z, wavelet, "mt", np.eye(3))
    receiver = Receiver(nt, dt)
    receiver.add_receivers(rcv_x, np.full(len(rcv_x), acq_z, dtype=int), "pr")
    survey = Survey(source, receiver)

    model = AcousticModel(
        0, 0, nx, nz, dx, dx, vp, rho,
        vp_bound=[1000.0, vmax], vp_grad=False,
        auto_update_rho=False, auto_update_vp=False,
        free_surface=False, abc_type="split_pml", nabc=nabc, device=device,
    )
    prop = AcousticPropagator(model, survey, device=device)
    prop.boundary_condition(vmax=vmax)
    prop.record_velocity = False
    with torch.no_grad():
        p = prop.forward(checkpoint_segments=0)["p"].cpu().numpy()
    del model, survey, prop
    torch.cuda.empty_cache()
    if not np.isfinite(p).all():
        raise RuntimeError(f"12.5 m nabc={nabc} 正演出现非有限值")
    return p


def eval_metrics(pred, ref, t, offsets):
    m_8_12 = t >= 8.0
    m_10_12 = t >= 10.0
    far = offsets >= 10000.0
    return dict(
        full_0_12s_rel_rms=rel_rms(pred, ref),
        late_8_12s_rel_rms=rel_rms(pred[:, m_8_12, :], ref[:, m_8_12, :]),
        late_10_12s_rel_rms=rel_rms(pred[:, m_10_12, :], ref[:, m_10_12, :]),
        far_10km_rel_rms=rel_rms(pred.transpose(0, 2, 1)[far], ref.transpose(0, 2, 1)[far]),
        far_10km_late_8_12s_rel_rms=rel_rms(
            pred[:, m_8_12, :].transpose(0, 2, 1)[far],
            ref[:, m_8_12, :].transpose(0, 2, 1)[far],
        ),
        tail_ratio_12s=float(rms(pred[:, -200:, :]) / max(rms(pred[:, : len(t) // 2, :]), 1.0e-30)),
        finite=bool(np.isfinite(pred).all()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.device)
    torch.set_num_threads(4)
    t_all = time.perf_counter()

    dx = 12.5
    dt = 0.0009375
    nt = 12801  # 12.0 s
    t = np.arange(nt, dtype=np.float64) * dt
    acq_z = 4
    vmax = 4800.0

    print("[Step 1b] 加载原始 1.25 m Marmousi-2 并执行等效介质抗混叠下采样到 12.5 m (z>=500 m)...", flush=True)
    vp_true, rho = load_full_marmousi_12p5m(z_start_m=500.0)
    nz, nx = vp_true.shape
    print(f"[Step 1b] 12.5 m 真值网格 {nx}x{nz} | Vp={vp_true.min():.2f}–{vp_true.max():.2f} m/s | rho={rho.min():.1f}–{rho.max():.1f} kg/m³", flush=True)

    # 3 代表炮（左 100 m、中 8500 m、右 16900 m）× 341 检波器（0–17000 m，间距 50 m）
    src_x = np.array([8, 680, 1352], dtype=int)
    rcv_x = np.arange(0, nx, 4, dtype=int)  # 341 receivers
    offsets = np.abs(src_x[:, None] - rcv_x[None, :]) * dx

    raw_wav = make_ricker(nt, dt, f0=10.0, t0=0.45)
    wav_11 = sosfilt(butter(16, [1.5, 11.0], fs=1.0 / dt, btype="bandpass", output="sos"), raw_wav)
    wav_8 = sosfilt(butter(8, 8.0, fs=1.0 / dt, btype="lowpass", output="sos"), wav_11)
    wav_3 = sosfilt(butter(8, 3.0, fs=1.0 / dt, btype="lowpass", output="sos"), wav_11)
    wavelets = {"11": wav_11, "8": wav_8, "3": wav_3}

    models = {
        "truth": vp_true,
        "upper_4800": np.full_like(vp_true, 4800.0),
    }

    # 1) 厚参考解（128 vs 160 格收敛核验）
    refs = {}
    for rnabc in (128, 160):
        for mname, vel in models.items():
            for band, wav in wavelets.items():
                refs[(rnabc, mname, band)] = forward_split(
                    vel, rho, src_x, rcv_x, acq_z, dx, dt, 10.0, wav, rnabc, vmax, args.device
                )

    ref_conv = {}
    for mname in models:
        for band in ("11", "8", "3"):
            ref_conv[f"{mname}_{band}Hz"] = eval_metrics(
                refs[(128, mname, band)], refs[(160, mname, band)], t, offsets
            )
    print("[Step 1b] 参考解 128 vs 160 格收敛检查:", flush=True)
    for k, v in ref_conv.items():
        print(f"  {k:16s}: full={100*v['full_0_12s_rel_rms']:.5f}% late8-12={100*v['late_8_12s_rel_rms']:.5f}%", flush=True)

    # 统计真值模型各时间窗能量占比（辅助确定最优记录时长 8/10/12 s）
    energy_windows = {}
    for band in ("11", "8", "3"):
        p_ref = refs[(160, "truth", band)].astype(np.float64)
        e_tot = float(np.sum(p_ref ** 2))
        energy_windows[f"{band}Hz"] = {
            f"{lo}_{hi}s_frac": float(np.sum(p_ref[:, (t >= lo) & (t < hi), :] ** 2) / max(e_tot, 1.0e-30))
            for lo, hi in ((0, 6), (6, 8), (8, 10), (10, 12))
        }
        energy_windows[f"{band}Hz"]["after_8s_frac"] = float(np.sum(p_ref[:, t >= 8.0, :] ** 2) / max(e_tot, 1.0e-30))
        energy_windows[f"{band}Hz"]["after_10s_frac"] = float(np.sum(p_ref[:, t >= 10.0, :] ** 2) / max(e_tot, 1.0e-30))
    print("[Step 1b] 真值 12 s 记录各时间窗能量占比:", json.dumps(energy_windows, indent=2), flush=True)

    # 2) 候选厚度：32 / 40 / 64 格（400 / 500 / 800 m 物理厚度）
    candidates = {}
    for nabc in (32, 40, 64):
        rec = {}
        for mname, vel in models.items():
            for band, wav in wavelets.items():
                pred = forward_split(
                    vel, rho, src_x, rcv_x, acq_z, dx, dt, 10.0, wav, nabc, vmax, args.device
                )
                rec[f"{mname}_{band}Hz"] = eval_metrics(pred, refs[(160, mname, band)], t, offsets)
        real_keys = [f"truth_{b}Hz" for b in ("11", "8", "3")]
        all_keys = [f"{m}_{b}Hz" for m in models for b in ("11", "8", "3")]
        summary_row = dict(
            nabc=nabc,
            physical_thickness_m=nabc * dx,
            truth_max_full=max(rec[k]["full_0_12s_rel_rms"] for k in real_keys),
            truth_max_late_8_12s=max(rec[k]["late_8_12s_rel_rms"] for k in real_keys),
            truth_max_far_10km=max(rec[k]["far_10km_rel_rms"] for k in real_keys),
            upper_max_full=max(rec[f"upper_4800_{b}Hz"]["full_0_12s_rel_rms"] for b in ("11", "8", "3")),
            upper_max_late_8_12s=max(rec[f"upper_4800_{b}Hz"]["late_8_12s_rel_rms"] for b in ("11", "8", "3")),
            upper_max_tail_12s=max(rec[f"upper_4800_{b}Hz"]["tail_ratio_12s"] for b in ("11", "8", "3")),
            details=rec,
        )
        candidates[f"split_{nabc}"] = summary_row
        print(
            f"[Step 1b] split_{nabc:2d} ({nabc*dx:3.0f} m) | "
            f"truth: full={100*summary_row['truth_max_full']:.4f}% late8-12={100*summary_row['truth_max_late_8_12s']:.4f}% far10km={100*summary_row['truth_max_far_10km']:.4f}% | "
            f"upper4800: full={100*summary_row['upper_max_full']:.3f}% late8-12={100*summary_row['upper_max_late_8_12s']:.3f}% tail={100*summary_row['upper_max_tail_12s']:.5f}%",
            flush=True,
        )

    payload = dict(
        seconds=round(time.perf_counter() - t_all, 2),
        device=args.device,
        grid=f"{nx}x{nz}",
        dx_m=dx,
        dt_s=dt,
        nt=nt,
        record_s=float(t[-1]),
        vp_true_range=[float(vp_true.min()), float(vp_true.max())],
        rho_range=[float(rho.min()), float(rho.max())],
        test_shots_x_m=(src_x * dx).tolist(),
        max_offset_m=float(offsets.max()),
        reference_convergence_128_vs_160=ref_conv,
        truth_energy_by_time_window=energy_windows,
        candidates=candidates,
    )
    (OUT_DIR / "waveform_qc_12s.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[Step 1b] 全部完成 ({payload['seconds']:.1f} s) -> {OUT_DIR / 'waveform_qc_12s.json'}", flush=True)


if __name__ == "__main__":
    main()
