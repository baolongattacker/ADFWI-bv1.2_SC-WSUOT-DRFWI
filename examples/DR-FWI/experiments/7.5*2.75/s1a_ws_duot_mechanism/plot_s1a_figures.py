"""绘制 S1a（Deepwave 主线）六张 300 DPI 科研对比诊断图。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Noto Sans CJK HK", "Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
})

COLORS = {
    "M1": "#4c566a",
    "M2": "#d08770",
    "M3a": "#ebcb8b",
    "M3b_bin69": "#a3be8c",
    "M3b_bin10": "#5e81ac",
    "M4": "#b48ead",
    "M5": "#bf616a",
    "M6a": "#008080",
    "M6b": "#2e3440",
    "M7_0.17": "#e07a5f",
    "M7_0.35": "#1d3557",
    "M7_0.86": "#457b9d",
}

LABELS = {
    "M1": "M1 L2_peak",
    "M2": "M2 WS-L2",
    "M3a": "M3a 宽带Env-dUOT",
    "M3b_bin69": "M3b Morlet(J=0,bin69)",
    "M3b_bin10": "M3b Morlet(J=0,bin10)",
    "M4": "M4 WS-UOT(无去偏)",
    "M5": "M5 WS-dUOT(基准)",
    "M6a": "M6a 质量归一dUOT",
    "M6b": "M6b 平衡dBOT(ρ→∞)",
    "M7_0.17": "M7 Hybrid(λ=0.17)",
    "M7_0.35": "M7 Hybrid(λ=0.35)",
    "M7_0.86": "M7 Hybrid(λ=0.86)",
}


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    return (arr - lo) / max(hi - lo, 1e-18)


def plot_fig1(summary: dict) -> None:
    d = np.load(RES_DIR / "exp1_timeshift.npz")
    sg = d["shifts_global"]
    sf = d["shifts_fine"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)

    # (a) 2.5-8.5 Hz 全局时移失配（归一化至 [0,1] 便于拓扑形态对比）
    ax = axes[0, 0]
    for m in ["M1", "M2", "M3a", "M3b_bin69", "M3b_bin10", "M4", "M5", "M6a", "M6b", "M7_0.35"]:
        lw = 2.4 if m in ("M5", "M7_0.35") else 1.5
        ls = "--" if m in ("M1", "M4", "M6b") else "-"
        ax.plot(sg, _norm01(d[f"b85_g_loss_{m}"]), color=COLORS[m], lw=lw, ls=ls, label=LABELS[m])
    ax.set_title("(a) 2.5–8.5 Hz 单事件时移失配曲线（归一化对比跳周与吸引域）")
    ax.set_xlabel("时间偏移 Δt (s)")
    ax.set_ylabel("归一化失配 [0, 1]")
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.set_ylim(-0.04, 1.34)
    ax.legend(ncol=2, loc="upper center", framealpha=0.92, fontsize=7.6)

    # (b) 2.5-8.5 Hz 小位移局部放大 [-0.06, +0.06] s 与走时梯度
    ax = axes[0, 1]
    for m in ["M1", "M2", "M3a", "M3b_bin69", "M3b_bin10", "M5", "M6a", "M6b", "M7_0.17", "M7_0.35", "M7_0.86"]:
        lw = 2.3 if m in ("M5", "M7_0.35") else 1.4
        # 归一化为相对 ±0.06 s 处最大梯度的相对灵敏度，或直接画原始走时梯度
        ax.plot(sf * 1e3, d[f"b85_f_grad_{m}"], color=COLORS[m], lw=lw, label=LABELS[m])
    ax.set_title("(b) 2.5–8.5 Hz 小位移区走时梯度 ∂L/∂(Δt) 局部放大")
    ax.set_xlabel("时间偏移 Δt (ms)")
    ax.set_ylabel("走时梯度 ∂L/∂(Δt)")
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.legend(ncol=2, loc="upper left", framealpha=0.9, fontsize=7.5)

    # (c) 2.5-15 Hz 高频参照吸引域
    ax = axes[1, 0]
    for m in ["M1", "M2", "M3a", "M3b_bin69", "M4", "M5", "M6a", "M6b", "M7_0.35"]:
        lw = 2.4 if m in ("M5", "M7_0.35") else 1.5
        ls = "--" if m in ("M1", "M4", "M6b") else "-"
        ax.plot(sg, _norm01(d[f"b15_g_loss_{m}"]), color=COLORS[m], lw=lw, ls=ls, label=LABELS[m])
    ax.set_title("(c) 2.5–15 Hz 高频参照：归一化时移失配曲线")
    ax.set_xlabel("时间偏移 Δt (s)")
    ax.set_ylabel("归一化失配 [0, 1]")
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.set_ylim(-0.04, 1.34)
    ax.legend(ncol=2, loc="upper center", framealpha=0.92, fontsize=7.6)

    # (d) 吸引域宽度（主周期数 T0）与小位移曲率对比柱状图
    ax = axes[1, 1]
    ms_bar = ["M1", "M2", "M3a", "M3b_bin69", "M3b_bin10", "M4", "M5", "M6a", "M6b", "M7_0.35"]
    cyc85 = [summary["exp1"]["metrics_8p5"][m]["basin_width_cycles"] for m in ms_bar]
    curv85 = [summary["exp1"]["metrics_8p5"][m]["norm_curvature_0p02"] for m in ms_bar]
    x = np.arange(len(ms_bar))
    w = 0.38
    b1 = ax.bar(x - w / 2, cyc85, width=w, color="#457b9d", label="单调吸引域宽度 (T0 周期数)")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, curv85, width=w, color="#bf616a", alpha=0.85, label="小位移归一化曲率 L''(0)/L(0.5)")
    ax.set_xticks(x)
    short_ticks = {"M3b_bin69": "M3b(b69)", "M3b_bin10": "M3b(b10)"}
    ax.set_xticklabels([short_ticks.get(m, LABELS[m].split()[0]) for m in ms_bar], rotation=28, ha="right")
    ax.set_ylabel("吸引域宽度 (T0 周期数)", color="#457b9d")
    ax2.set_ylabel("归一化曲率 (s$^{-2}$)", color="#bf616a")
    ax2.spines["top"].set_visible(False)
    ax.set_title("(d) 2.5–8.5 Hz 吸引域宽度 vs 小位移曲率（Hybrid 互补验证）")
    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", framealpha=0.9)

    fig.savefig(FIG_DIR / "fig1_timeshift_ablation_8p5_and_15hz.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2(summary: dict) -> None:
    d = np.load(RES_DIR / "exp1_timeshift.npz")
    fa = d["freq_axis"]
    sg = d["shifts_global"]
    sp = d["shifts_pol"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)

    # (a) Morlet 通道幅频平方响应与 2.5-3.5 Hz 低频窗口
    ax = axes[0, 0]
    ax.axvspan(2.5, 3.5, color="#88c0d0", alpha=0.22, label="核心抗跳周低频带 (2.5–3.5 Hz)")
    ax.axvspan(2.5, 8.5, color="#e5e9f0", alpha=0.35, label="冻结频带 [2.5, 8.5] Hz")
    for idx, f0 in enumerate((4.4, 6.4, 8.0)):
        ax.plot(fa, d["morlet_pb_def"][idx], "--", alpha=0.7, lw=1.2, label=f"默认通道 {f0} Hz")
    for idx, f0 in enumerate((2.8, 4.8, 7.2)):
        ax.plot(fa, d["morlet_pb_low"][idx], "-", lw=1.6, label=f"低频覆盖 {f0} Hz")
    ax.plot(fa, d["morlet_mean_def"], "k--", lw=2.0, label="默认三通道平均响应")
    ax.plot(fa, d["morlet_mean_low"], color="#bf616a", lw=2.2, label="低频覆盖平均响应")
    ax.set_title("(a) 默认 (4.4,6.4,8.0) vs (2.8,4.8,7.2) Hz Morlet 频响与低频损失")
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("|W_k(f)|² 能量响应")
    ax.set_xlim(0.5, 11.5)
    ax.legend(ncol=2, fontsize=7.5, loc="upper right", framealpha=0.9)

    # (b) 纯 2.5-3.5 Hz 低频脉冲上的时移失配与吸引域
    ax = axes[0, 1]
    f_keys = [
        ("M5_default_4p4_6p4_8p0", "默认 (4.4,6.4,8.0)", "#4c566a", "--"),
        ("M5_lowfreq_fixed_2p8_4p8_7p2", "改频点固定参数 (2.8,4.8,7.2)", "#d08770", "-"),
        ("M5_lowfreq_recal_2p8_4p8_7p2", "改频点重标定 (2.8,4.8,7.2)", "#bf616a", "-"),
        ("M5_mid_recal_3p0_5p0_7p5", "改频点重标定 (3.0,5.0,7.5)", "#5e81ac", "-."),
        ("M5_perband_matched_2p8_4p8_7p2", "Per-band 尺度匹配 (2.8,4.8,7.2)", "#008080", "-"),
    ]
    for k, lbl, col, ls in f_keys:
        ax.plot(sg, d[f"freq_low_loss_{k}"], color=col, ls=ls, lw=1.9, label=lbl)
    ax.set_title("(b) 2.5–3.5 Hz 纯低频脉冲时移失配（绝对量级与坡度对比）")
    ax.set_xlabel("时间偏移 Δt (s)")
    ax.set_ylabel("失配值 (s²)")
    ax.set_ylim(-0.005, 0.198)
    ax.legend(loc="upper center", framealpha=0.92, fontsize=7.8)

    # (c) 全 2.5-8.5 Hz 子波上的频点方案归一化对比及 2.5-3.5 Hz 能量保留率
    ax = axes[1, 0]
    for k, lbl, col, ls in f_keys:
        ret = summary["exp1"]["freq_coverage"][k]["retention"]["band_2p5_3p5_retention_vs_input"] * 100.0
        ax.plot(sg, _norm01(d[f"freq_b85_loss_{k}"]), color=col, ls=ls, lw=1.9, label=f"{lbl} (2.5–3.5Hz保留 {ret:.1f}%)")
    ax.set_title("(c) 全 2.5–8.5 Hz 冻结子波时移对比与低频保留率")
    ax.set_xlabel("时间偏移 Δt (s)")
    ax.set_ylabel("归一化失配 [0, 1]")
    ax.set_ylim(-0.04, 1.30)
    ax.legend(loc="upper center", fontsize=7.6, framealpha=0.92)

    # (d) 纯极性反转测试 (syn = -obs shifted by dt)
    ax = axes[1, 1]
    for m in ["M1", "M2", "M3a", "M5", "M6a", "M6b", "M7_0.17", "M7_0.35", "M7_0.86"]:
        lw = 2.2 if m in ("M5", "M7_0.35") else 1.5
        ax.plot(sp * 1e3, d[f"pol_loss_{m}"], color=COLORS[m], lw=lw, label=LABELS[m])
    ax.set_title("(d) 纯极性反转测试 syn = -obs(t-Δt)：相位盲区 vs Hybrid 修复")
    ax.set_xlabel("时间偏移 Δt (ms)")
    ax.set_ylabel("失配值")
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.legend(ncol=2, fontsize=7.5, loc="upper center", framealpha=0.9)

    fig.savefig(FIG_DIR / "fig2_freq_coverage_and_polarity.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3(summary: dict) -> None:
    d = np.load(RES_DIR / "exp2_amplitude.npz")
    alphas = d["alphas"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)

    # (a) 损失 L(alpha)
    ax = axes[0, 0]
    m_list = [
        ("M1", "M1 L2_peak", COLORS["M1"], "--"),
        ("M2", "M2 WS-L2", COLORS["M2"], "-"),
        ("M4", "M4 WS-UOT(无去偏)", COLORS["M4"], "--"),
        ("M5", "M5 WS-dUOT(pre=True)", COLORS["M5"], "-"),
        ("M5_no_pre_raw", "M5(pre=False, raw峰0.307)", "#5e81ac", "-."),
        ("M6a", "M6a 质量归一dUOT", COLORS["M6a"], "-"),
        ("M6b", "M6b 平衡dBOT", COLORS["M6b"], ":"),
    ]
    for k, lbl, col, ls in m_list:
        ax.plot(alphas, d[f"loss0_{k}"], color=col, ls=ls, lw=1.9, label=lbl)
    ax.set_title("(a) 零时移纯振幅缩放失配 L(α)")
    ax.set_xlabel("振幅缩放比 α = syn / obs")
    ax.set_ylabel("失配值")
    ax.axvline(1.0, color="k", lw=0.7, alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.9)

    # (b) 对数振幅梯度 dL/d(ln alpha) 检验 alpha<1 vs alpha>1 非对称性
    ax = axes[0, 1]
    for k, lbl, col, ls in m_list:
        if k in ("M6a", "M6b"):
            continue
        ax.plot(alphas, d[f"grad_log_alpha_{k}"], color=col, ls=ls, lw=1.9, label=lbl)
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.4)
    ax.axvline(1.0, color="k", lw=0.7, alpha=0.4)
    ax.set_title("(b) 对数振幅梯度 α·∂L/∂α（α<1 vs α>1 非对称性检验）")
    ax.set_xlabel("振幅缩放比 α")
    ax.set_ylabel("α · ∂L/∂α")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.9)

    # (c) 小位移 dt=0.05 s 走时梯度随振幅比 alpha 的变化
    ax = axes[1, 0]
    for k, lbl, col, ls in m_list:
        g_norm = d[f"grad_dt05_{k}"] / max(abs(float(d[f"grad_dt05_{k}"][np.argmin(np.abs(alphas - 1.0))])), 1e-12)
        ax.plot(alphas, g_norm, color=col, ls=ls, lw=1.9, label=lbl)
    ax.axhline(1.0, color="k", lw=0.7, alpha=0.4)
    ax.axvline(1.0, color="k", lw=0.7, alpha=0.4)
    ax.set_title("(c) Δt=0.05 s 走时梯度相对 α=1 的灵敏度随 α 变化")
    ax.set_xlabel("振幅缩放比 α")
    ax.set_ylabel("相对走时梯度 [∂L/∂Δt](α) / [∂L/∂Δt](1)")
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.9)

    # (d) 非对称比 L(0.5)/L(2.0) 与 L(0.7)/L(1.3) 柱状对比
    ax = axes[1, 1]
    bar_keys = ["M1", "M2", "M4", "M5", "M5_no_pre_unit", "M5_no_pre_raw"]
    r_05_20 = [summary["exp2"]["methods"][k]["asym_ratio_L0p5_over_L2p0"] for k in bar_keys]
    r_07_13 = [summary["exp2"]["methods"][k]["asym_ratio_L0p7_over_L1p3"] for k in bar_keys]
    x = np.arange(len(bar_keys))
    w = 0.36
    ax.bar(x - w / 2, r_05_20, width=w, color="#bf616a", label="L(0.5) / L(2.0)")
    ax.bar(x + w / 2, r_07_13, width=w, color="#5e81ac", label="L(0.7) / L(1.3)")
    ax.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["M1", "M2", "M4", "M5(pre=T)", "M5(no_pre,unit)", "M5(no_pre,raw)"], rotation=22, ha="right")
    ax.set_ylabel("失配比值（<1 表示偏小惩罚更轻）")
    ax.set_title("(d) 幅值偏小 vs 偏大的量化非对称性比值")
    ax.legend(loc="upper right", framealpha=0.9)

    fig.savefig(FIG_DIR / "fig3_amplitude_scaling_asymmetry.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4(summary: dict) -> None:
    d3 = np.load(RES_DIR / "exp3_dual_event.npz")
    d4 = np.load(RES_DIR / "exp4_missing_spurious.npz")
    dt2 = d3["delta_t2_grid"]
    sh4 = d4["shifts"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2), constrained_layout=True)

    # (a) 双事件 dT=0.4 s 时事件 2 恢复梯度 ∂L/∂(δt2)
    ax = axes[0, 0]
    for m in ["M1", "M2", "M3a", "M3b_bin69", "M5", "M6a", "M6b"]:
        lw = 2.3 if m == "M5" else 1.4
        ax.plot(dt2, d3[f"dT_0p4_g2_{m}"], color=COLORS[m], lw=lw, label=LABELS[m])
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.axvline(-0.4, color="#bf616a", lw=0.9, ls=":", label="事件 1 重叠位置 (δt2=-0.4 s)")
    ax.set_title("(a) 双事件间距 ΔT=0.4 s：事件 2 走时梯度 ∂L/∂(δt2)")
    ax.set_xlabel("事件 2 时移 δt2 (s)")
    ax.set_ylabel("梯度 ∂L/∂(δt2)")
    ax.legend(ncol=2, fontsize=7.4, loc="upper left", framealpha=0.9)

    # (b) 双事件 dT=0.4 s 对已对齐事件 1 的虚假串扰 ∂L/∂(δt1)
    ax = axes[0, 1]
    for m in ["M1", "M2", "M3a", "M3b_bin69", "M5", "M6a", "M6b"]:
        lw = 2.3 if m == "M5" else 1.4
        ax.plot(dt2, d3[f"dT_0p4_g1_{m}"], color=COLORS[m], lw=lw, label=LABELS[m])
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.set_title("(b) 双事件间距 ΔT=0.4 s：对事件 1 的虚假串扰 ∂L/∂(δt1)")
    ax.set_xlabel("事件 2 时移 δt2 (s)")
    ax.set_ylabel("串扰梯度 ∂L/∂(δt1)")
    ax.legend(ncol=2, fontsize=7.4, loc="upper right", framealpha=0.9)

    # (c) M5 不同 rho 在 dT=0.4 / 0.8 s 下的安全无错配窗口与最大串扰
    ax = axes[1, 0]
    rho_keys = list(summary["exp3"]["rho_scan"]["dT_0p4"].keys())
    rho_vals = [float(k) for k in rho_keys]
    w04 = [summary["exp3"]["rho_scan"]["dT_0p4"][k]["safe_dt2_width_s"] for k in rho_keys]
    w08 = [summary["exp3"]["rho_scan"]["dT_0p8"][k]["safe_dt2_width_s"] for k in rho_keys]
    g04 = [summary["exp3"]["rho_scan"]["dT_0p4"][k]["max_abs_g1"] for k in rho_keys]
    ax.semilogx(rho_vals, w04, "o-", color="#bf616a", lw=2.0, label="ΔT=0.4 s 安全窗口宽 (s)")
    ax.semilogx(rho_vals, w08, "s-", color="#5e81ac", lw=2.0, label="ΔT=0.8 s 安全窗口宽 (s)")
    ax.axvline(0.33001358, color="k", ls="--", lw=1.0, label="Deepwave 默认 ρ=0.330 s²")
    ax2 = ax.twinx()
    ax2.semilogx(rho_vals, g04, "^--", color="#008080", lw=1.6, label="ΔT=0.4 s 最大串扰 |∂L/∂δt1|")
    ax2.spines["top"].set_visible(False)
    ax.set_title("(c) M5 非平衡参数 ρ 扫描：安全窗口 vs 跨事件串扰")
    ax.set_xlabel("非平衡松弛参数 ρ (s²)")
    ax.set_ylabel("符号正确安全窗口宽 (s)")
    ax2.set_ylabel("最大虚假串扰 |∂L/∂δt1|", color="#008080")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.set_ylim(0.0, 1.72)
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.6, framealpha=0.92)

    # (d) 事件缺失 (4A, dT=1.0 s)：保留事件 1 走时梯度及保真度
    ax = axes[1, 1]
    for m in ["M1", "M2", "M4", "M5", "M6a", "M6b"]:
        lw = 2.3 if m == "M5" else 1.5
        ax.plot(sh4, d4[f"miss_dT_1p0_grad_{m}"], color=COLORS[m], lw=lw, label=LABELS[m])
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.axvline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.set_title("(d) 事件缺失 (obs=e1+e2, syn=e1(t+δt1), ΔT=1.0 s)：保留事件梯度")
    ax.set_xlabel("保留事件 1 时移 δt1 (s)")
    ax.set_ylabel("走时梯度 ∂L/∂(δt1)")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.9)

    fig.savefig(FIG_DIR / "fig4_dual_and_missing_events.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5(summary: dict) -> None:
    d5 = np.load(RES_DIR / "exp5_noise.npz")
    sn = d5["shifts_noise"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), constrained_layout=True)

    # (a) SNR=5 dB 均值±标准差时移失配曲线
    ax = axes[0, 0]
    for m in ["M1", "M2", "M3a", "M4", "M5", "M6a", "M6b", "M7_0.35"]:
        arr = d5[f"snr_5db_curves_{m}"]
        arr_n = np.array([_norm01(r) for r in arr])
        mu = arr_n.mean(axis=0)
        sd = arr_n.std(axis=0)
        lw = 2.2 if m in ("M5", "M7_0.35") else 1.4
        ax.plot(sn, mu, color=COLORS[m], lw=lw, label=LABELS[m])
        if m in ("M1", "M5", "M7_0.35"):
            ax.fill_between(sn, mu - sd, mu + sd, color=COLORS[m], alpha=0.14)
    ax.set_title("(a) SNR = 5 dB（10 随机种子）归一化时移曲线均值±标准差")
    ax.set_xlabel("时间偏移 Δt (s)")
    ax.set_ylabel("归一化失配 [0, 1]")
    ax.set_ylim(-0.04, 1.34)
    ax.legend(ncol=2, fontsize=7.5, loc="upper center", framealpha=0.92)

    # (b) SNR = 20 / 10 / 5 dB 下极小值漂移与局部极小值数量
    ax = axes[0, 1]
    ms_n = ["M1", "M2", "M3a", "M3b_bin69", "M4", "M5", "M6a", "M6b", "M7_0.35"]
    x = np.arange(len(ms_n))
    w = 0.26
    for idx, snr_db in enumerate((20, 10, 5)):
        vals = [summary["exp5"]["noise_robustness"][f"snr_{snr_db}db"][m]["abs_bias_mean_s"] * 1e3 for m in ms_n]
        ax.bar(x + (idx - 1) * w, vals, width=w, label=f"SNR={snr_db} dB")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m].split()[0] for m in ms_n], rotation=28, ha="right")
    ax.set_ylabel("全局极小值偏移 |Δt*| 均值 (ms)")
    ax.set_title("(b) 不同 SNR 下全局极小值漂移对比")
    ax.legend(loc="upper left", framealpha=0.9)

    # (c) 梯度有限差分 2×2 诊断 + 半步修复（相对 Gold 梯度误差与最优 FD 相对误差）
    ax = axes[1, 0]
    fd_cases = [("band_8p5_dt_0p15", "8.5Hz Δt=0.15s"), ("band_8p5_dt_0p03", "8.5Hz Δt=0.03s"), ("band_15_dt_0p15", "15Hz Δt=0.15s")]
    cfg_names = [
        ("FP32_abs_1e-5_current", "FP32+abs 1e-5(现状)"),
        ("FP32_abs_1e-5_halfstep_fix", "FP32+abs 1e-5+半步补齐"),
        ("FP32_rel_1e-6", "FP32+rel 1e-6"),
        ("FP64_abs_1e-5", "FP64+abs 1e-5"),
        ("FP64_rel_1e-8", "FP64+rel 1e-8"),
    ]
    x2 = np.arange(len(cfg_names))
    w2 = 0.26
    for idx, (ck, clbl) in enumerate(fd_cases):
        errs = [summary["exp5"]["gradient_fd_2x2"][ck][cn]["grad_rel_err_vs_gold"] for cn, _ in cfg_names]
        ax.bar(x2 + (idx - 1) * w2, errs, width=w2, label=clbl)
    ax.set_yscale("log")
    ax.axhline(1e-3, color="r", ls="--", lw=0.9, label="1e-3 参考线")
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in cfg_names], rotation=20, ha="right", fontsize=8.0)
    ax.set_ylabel("解析梯度相对 Gold (FP64 rel 1e-10) L2 误差")
    ax.set_title("(c) Sinkhorn 精度 2×2 诊断：绝大部分误差来自停止残差与半步滞后")
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.9)

    # (d) cache_observed=True vs False 耗时对比 (12×5501×151)
    ax = axes[1, 1]
    cb = summary["exp5"]["cache_observed_bench"]
    cats = ["Forward Only\n(仅前向)", "Forward + Backward\n(前向+反传)"]
    t_nc = [cb["fwd_nocache_ms"], cb["fwdbwd_nocache_ms"]]
    t_c = [cb["fwd_cache_ms"], cb["fwdbwd_cache_ms"]]
    xc = np.arange(2)
    wc = 0.32
    b_nc = ax.bar(xc - wc / 2, t_nc, width=wc, color="#d08770", label="cache_observed=False (现状)")
    b_c = ax.bar(xc + wc / 2, t_c, width=wc, color="#008080", label="cache_observed=True (开启缓存)")
    for rect, val in zip(b_nc, t_nc):
        ax.text(rect.get_x() + rect.get_width() / 2, val * 1.02, f"{val:.1f} ms", ha="center", va="bottom", fontsize=8.5)
    for rect, val, sp in zip(b_c, t_c, [cb["fwd_speedup"], cb["fwdbwd_speedup"]]):
        ax.text(rect.get_x() + rect.get_width() / 2, val * 1.02, f"{val:.1f} ms\n({sp:.2f}×)", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, max(t_nc) * 1.25)
    ax.set_ylabel("单批耗时 (ms, 12×5501×151)")
    ax.set_title(f"(d) 观测缓存提速基准 (loss 相对差 {cb['loss_rel_diff']:.1e}, 梯度差 {cb['grad_rel_l2_diff']:.1e})")
    ax.legend(loc="upper left", framealpha=0.9)

    fig.savefig(FIG_DIR / "fig5_noise_fd_cache.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6(summary: dict) -> None:
    d6 = np.load(RES_DIR / "exp6_real_traces.npz")
    bins = ["0-1km", "1-2.5km", "2.5-4.5km", ">4.5km"]
    st = summary["exp6"]["offset_binned_stats"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), constrained_layout=True)

    # (a) 全 28×151 冻结观测各偏移距下默认 (4.4,6.4,8.0) vs 低频 (2.8,4.8,7.2) 通道质量占比
    ax = axes[0, 0]
    x = np.arange(len(bins))
    def_shares = np.array([st[b]["default_band_mass_share_mean"] for b in bins]) * 100.0
    low_shares = np.array([st[b]["lowfreq_band_mass_share_mean"] for b in bins]) * 100.0
    w = 0.35
    ax.bar(x - w / 2, def_shares[:, 0], width=w, color="#81a1c1", label="默认 4.4 Hz 质量占比")
    ax.bar(x - w / 2, def_shares[:, 1], width=w, bottom=def_shares[:, 0], color="#5e81ac", label="默认 6.4 Hz")
    ax.bar(x - w / 2, def_shares[:, 2], width=w, bottom=def_shares[:, 0] + def_shares[:, 1], color="#3b4252", label="默认 8.0 Hz")
    ax.bar(x + w / 2, low_shares[:, 0], width=w, color="#ebcb8b", label="改频 2.8 Hz 质量占比")
    ax.bar(x + w / 2, low_shares[:, 1], width=w, bottom=low_shares[:, 0], color="#d08770", label="改频 4.8 Hz")
    ax.bar(x + w / 2, low_shares[:, 2], width=w, bottom=low_shares[:, 0] + low_shares[:, 1], color="#bf616a", label="改频 7.2 Hz")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel("通道散射质量占比 (%)")
    ax.set_title("(a) 冻结 band_8p5 全 4228 道散射通道质量占比与偏移距分布")
    ax.set_ylim(0, 124)
    ax.legend(ncol=2, fontsize=7.3, loc="upper center", framealpha=0.92)

    # (b) 弱频带触发地板比例 (>10% 与 >20% band peak) + 2.5-3.5 Hz 实际能量占比
    ax = axes[0, 1]
    e_low_mean = [st[b]["e_2p5_3p5_mean"] * 100.0 for b in bins]
    e_4_mean = [st[b]["e_2p5_4p0_mean"] * 100.0 for b in bins]
    wk_8hz_10 = [st[b]["default_weak_band_gt10pct_floor_rate"][2] * 100.0 for b in bins]
    wk_4hz_10 = [st[b]["default_weak_band_gt10pct_floor_rate"][0] * 100.0 for b in bins]
    ax.plot(x, e_low_mean, "o-", color="#008080", lw=2.0, label="观测 2.5–3.5 Hz 能量占比 (%)")
    ax.plot(x, e_4_mean, "s--", color="#5e81ac", lw=1.8, label="观测 2.5–4.0 Hz 能量占比 (%)")
    ax.plot(x, wk_4hz_10, "^-", color="#d08770", lw=1.8, label="4.4 Hz 通道 floor/peak >10% 道比例 (%)")
    ax.plot(x, wk_8hz_10, "D-", color="#bf616a", lw=1.8, label="8.0 Hz 通道 floor/peak >10% 道比例 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("(b) 真实观测低频能量分布及弱通道地板触发率")
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.9)

    # (c) 留出炮 26 近/中/远代表道波形对比（观测 vs 近初模第 3 步预测）
    ax = axes[1, 0]
    t_axis = np.arange(len(d6["near_~0.5km_obs"])) * 0.001
    offsets_rep = [("near_~0.5km", 0.0, "近偏移 (~0.5 km)"), ("mid_~2.0km", 1.8, "中偏移 (~2.0 km)"), ("far_~4.0km", 3.6, "远偏移 (~4.0 km)")]
    for key, yshift, lbl in offsets_rep:
        o_w = d6[f"{key}_obs"]
        s_w = d6[f"{key}_syn"]
        sc = max(float(np.max(np.abs(o_w))), 1e-12)
        ax.plot(t_axis, o_w / sc + yshift, "k", lw=1.1, label="观测 obs" if yshift == 0 else None)
        ax.plot(t_axis, s_w / sc + yshift, "#bf616a", ls="--", lw=1.0, label="近初模预测 (b_grid_ws step3)" if yshift == 0 else None)
        ax.text(0.08, yshift + 0.35, f"{lbl}\nobs_peak={sc:.3e}", fontsize=7.8)
    ax.set_title("(c) 留出炮 26 近/中/远代表道冻结观测与近初模预测波形")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("归一化振幅（纵向平移显示）")
    ax.set_xlim(0.0, 5.5)
    ax.legend(loc="upper right", framealpha=0.9)

    # (d) 代表道各方法波形梯度与 M1 (L2) / M5 (WS-dUOT) 的余弦相似度
    ax = axes[1, 1]
    rep_ms = ["M2", "M3a", "M3b_bin69", "M4", "M5", "M6a", "M6b", "M7_0.35"]
    xr = np.arange(len(rep_ms))
    wr = 0.26
    rt = summary["exp6"]["representative_traces"]
    for idx, (rk, rlbl, col) in enumerate([("near_~0.5km", "近 (~0.5 km)", "#5e81ac"),
                                          ("mid_~2.0km", "中 (~2.0 km)", "#d08770"),
                                          ("far_~4.0km", "远 (~4.0 km)", "#bf616a")]):
        vals = [rt[rk]["grad_cos_vs_M1"][m] for m in rep_ms]
        ax.bar(xr + (idx - 1) * wr, vals, width=wr, color=col, label=f"{rlbl} cos(g, g_M1)")
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.set_xticks(xr)
    ax.set_xticklabels([LABELS[m].split()[0] for m in rep_ms], rotation=24, ha="right")
    ax.set_ylabel("波形梯度与 L2_peak 的余弦相似度")
    ax.set_title("(d) 近/中/远代表道各方法 ∂L/∂syn 与 M1(L2) 的方向相似度")
    ax.set_ylim(-0.42, 0.45)
    ax.legend(loc="upper left", framealpha=0.92)

    fig.savefig(FIG_DIR / "fig6_real_trace_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def main():
    summary = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    plot_fig1(summary)
    plot_fig2(summary)
    plot_fig3(summary)
    plot_fig4(summary)
    plot_fig5(summary)
    plot_fig6(summary)
    print(f"[S1a] Generated 6 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
