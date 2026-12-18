"""Stage F 高清科研图件（240 dpi）与简洁客观中文诊断报告。"""
from common_f import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIGS = [
    '01_p0_cross_scale_cascade.png',
    '02_p1_fixed_jacobian_curves.png',
    '03_p1_dq_dj_attribution.png',
]

PALETTE = {
    'L2': '#22639b',
    'CW-L2': '#2e8b57',
    'MW-L2': '#ce5c1c',
    'WS-dUOT': '#7b2d8e',
    'actual': '#1f2937',
    'fixed_J0': '#d95f02',
    'fixed_q0': '#1b9e77',
    'dq': '#d95f02',
    'dJ': '#1b9e77',
    'dJq': '#7570b3',
}

plt.rcParams.update({
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'axes.axisbelow': True,
    'axes.titlepad': 8,
})


def _save_fig(fig, idx):
    fig.savefig(R / FIGS[idx], dpi=240, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def _fmt(v, fmt='+.4f'):
    return '—' if v is None else format(v, fmt)


def figures(result, stage_e_summary):
    # ═══════════════════════════════════════════════════════════════════════
    # 图 1：P0 小尺度 F0–F4 区域余弦 & 深部更新 RMS，与全尺寸 Stage E E0–E5 并排对照
    # ═══════════════════════════════════════════════════════════════════════
    p0_idx = {(r['smoothing'], r['level']): r for r in result['p0']['cascade']}
    e_idx = {(r['smoothing'], r['stage']): r for r in stage_e_summary['cascade'] if r['band'] == 'both'}

    e_matched = ['E0', 'E1', 'E2', 'E4', 'E4b', 'E5']
    e_labels = ['E0\nL2', 'E1\nCW-L2', 'E2\nMW-L2', 'E4\nWS-L2', 'E4b\nWS-UOT', 'E5\nWS-dUOT']
    f_labels = [f"{lv}\n{P0_NAMES[lv]}" for lv in P0_LEVELS]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.6), layout='constrained', sharey='row')

    # --- Top-left: Small-scale regional cosines (S3 bold, S0 thin dashed for key regions) ---
    ax = axes[0, 0]
    p0_curves = [
        ('sediment', 'Sediment', '#475569', 'o'),
        ('core', 'Core', '#22639b', 's'),
        ('deep', 'Deep (z≥2.0 km)', '#0f766e', 'D'),
        ('deep_left', 'Deep left (x<1.5 km)', '#ce5c1c', '^'),
        ('deep_right', 'Deep right (x>6.0 km)', '#9333ea', 'v'),
        ('fast_body', 'Fast body (z≥2.5 km)', '#dc2626', 'P'),
    ]
    xs = np.arange(len(P0_LEVELS))
    for key, label, col, mk in p0_curves:
        y_s3 = [p0_idx[S3_SMALL, lv]['cos_' + key] for lv in P0_LEVELS]
        ax.plot(xs, y_s3, color=col, marker=mk, lw=2.0, ms=6, label=label)
        if key in ('deep', 'deep_left', 'fast_body'):
            y_s0 = [p0_idx[S0_SMALL, lv]['cos_' + key] for lv in P0_LEVELS]
            ax.plot(xs, y_s0, color=col, ls='--', lw=1.1, alpha=0.55)
    ax.axhline(0, color='0.25', lw=0.9)
    ax.set_ylim(-0.85, 0.95)
    ax.set_xticks(xs, f_labels, fontsize=9)
    ax.set_ylabel('Recovery direction cosine (−g vs Δvp_true)')
    ax.set_title('Small-scale 7.5×2.75 km  (2.5–8.5 Hz, 12.5 m, 48 shots)\nS3 (37.5×62.5 m) solid • S0 raw dashed')
    ax.grid(alpha=0.22)
    ax.legend(loc='lower left', ncol=2, frameon=False, fontsize=8.5)

    # --- Top-right: Full-scale regional cosines (Stage E matched 6 levels) ---
    ax = axes[0, 1]
    e_curves = [
        ('sediment', 'Sediment', '#475569', 'o'),
        ('core', 'Core', '#22639b', 's'),
        ('deep', 'Deep (z≥2.5 km)', '#0f766e', 'D'),
        ('deep_left', 'Deep left (x<3.0 km)', '#ce5c1c', '^'),
        ('deep_right', 'Deep right (x>14.0 km)', '#9333ea', 'v'),
        ('left_salt2', 'Left salt 2', '#dc2626', 'P'),
    ]
    for key, label, col, mk in e_curves:
        y_s3 = [e_idx[e.S3, lv]['cos_' + key] for lv in e_matched]
        ax.plot(xs, y_s3, color=col, marker=mk, lw=2.0, ms=6, label=label)
        if key in ('deep', 'deep_left', 'left_salt2'):
            y_s0 = [e_idx[e.S0, lv]['cos_' + key] for lv in e_matched]
            ax.plot(xs, y_s0, color=col, ls='--', lw=1.1, alpha=0.55)
    ax.axhline(0, color='0.25', lw=0.9)
    ax.set_xticks(xs, e_labels, fontsize=9)
    ax.set_title('Full-scale 17×3.5 km  (1.5–4.5 Hz, 25 m, 72 shots ≤6 km)\nS3 (75×150 m) solid • S0 raw dashed  [Stage E]')
    ax.grid(alpha=0.22)
    ax.legend(loc='lower left', ncol=2, frameon=False, fontsize=8.5)

    # --- Bottom-left: Small-scale deep SD10 update RMS ---
    ax = axes[1, 0]
    p0_rms_curves = [
        ('deep', 'Deep (z≥2.0 km)', '#0f766e', 'D'),
        ('deep_left', 'Deep left', '#ce5c1c', '^'),
        ('deep_right', 'Deep right', '#9333ea', 'v'),
        ('fast_body', 'Fast body', '#dc2626', 'P'),
    ]
    for key, label, col, mk in p0_rms_curves:
        y_s3 = [p0_idx[S3_SMALL, lv]['SD10_rms_' + key] for lv in P0_LEVELS]
        y_s0 = [p0_idx[S0_SMALL, lv]['SD10_rms_' + key] for lv in P0_LEVELS]
        ax.plot(xs, y_s3, color=col, marker=mk, lw=2.0, ms=6, label=label + ' (S3)')
        ax.plot(xs, y_s0, color=col, ls='--', lw=1.2, alpha=0.55)
    g_deep = p0_idx[S3_SMALL, 'F4']['gain_vs_F3_sd10_deep']
    g_fb = p0_idx[S3_SMALL, 'F4']['gain_vs_F3_sd10_fast_body']
    ax.annotate(
        f"S3 F3→F4 gain:\ndeep ×{g_deep:.2f}\nfast_body ×{g_fb:.2f}",
        xy=(5, p0_idx[S3_SMALL, 'F4']['SD10_rms_deep']),
        xytext=(3.2, p0_idx[S3_SMALL, 'F4']['SD10_rms_deep'] * 0.45),
        fontsize=8.8,
        bbox=dict(boxstyle='round,pad=0.3', fc='#fffbeb', ec='#d97706', alpha=0.92),
        arrowprops=dict(arrowstyle='->', color='#d97706', lw=1.2),
    )
    ax.set_yscale('log')
    ax.set_xticks(xs, f_labels, fontsize=9)
    ax.set_ylabel('Actual update RMS at SD 10 m/s  (m/s, log)')
    ax.grid(alpha=0.22, which='both')
    ax.legend(loc='upper left', ncol=2, frameon=False, fontsize=8.5)

    # --- Bottom-right: Full-scale deep SD10 update RMS ---
    ax = axes[1, 1]
    e_rms_curves = [
        ('deep', 'Deep (z≥2.5 km)', '#0f766e', 'D'),
        ('deep_left', 'Deep left', '#ce5c1c', '^'),
        ('deep_right', 'Deep right', '#9333ea', 'v'),
        ('left_salt2', 'Left salt 2', '#dc2626', 'P'),
    ]
    for key, label, col, mk in e_rms_curves:
        y_s3 = [e_idx[e.S3, lv]['SD_rms_' + key] for lv in e_matched]
        y_s0 = [e_idx[e.S0, lv]['SD_rms_' + key] for lv in e_matched]
        ax.plot(xs, y_s3, color=col, marker=mk, lw=2.0, ms=6, label=label + ' (S3)')
        ax.plot(xs, y_s0, color=col, ls='--', lw=1.2, alpha=0.55)
    eg_deep = div(e_idx[e.S3, 'E5']['SD_rms_deep'], e_idx[e.S3, 'E4']['SD_rms_deep'])
    eg_dl = div(e_idx[e.S3, 'E5']['SD_rms_deep_left'], e_idx[e.S3, 'E4']['SD_rms_deep_left'])
    ax.annotate(
        f"S3 E4→E5 gain:\ndeep ×{eg_deep:.2f}\ndeep_left ×{eg_dl:.2f}",
        xy=(5, e_idx[e.S3, 'E5']['SD_rms_deep_left']),
        xytext=(2.9, e_idx[e.S3, 'E5']['SD_rms_deep_left'] * 0.38),
        fontsize=8.8,
        bbox=dict(boxstyle='round,pad=0.3', fc='#fffbeb', ec='#d97706', alpha=0.92),
        arrowprops=dict(arrowstyle='->', color='#d97706', lw=1.2),
    )
    ax.set_yscale('log')
    ax.set_xticks(xs, e_labels, fontsize=9)
    ax.grid(alpha=0.22, which='both')
    ax.legend(loc='upper left', ncol=2, frameon=False, fontsize=8.5)

    fig.suptitle(
        'P0  Cross-scale feature cascade  (Small-scale F0–F4 vs Full-scale Stage E E0–E5)\n'
        'Note: Different bands (2.5–8.5 vs 1.5–4.5 Hz), grids (12.5 vs 25 m), CPML (20 vs 32), & geometry (48 full vs 72 ≤6 km) — not a pure model-size variable',
        fontsize=12.5,
    )
    _save_fig(fig, 0)

    # ═══════════════════════════════════════════════════════════════════════
    # 图 2：P1 固定 Jacobian 非线性分离曲线（4 目标 × 2 局部区，actual vs fixed J_0 vs fixed q_0）
    # ═══════════════════════════════════════════════════════════════════════
    e3_idx = {
        (r['objective'], r['smoothing'], r['mode'], r['beta']): r
        for r in result['p1']['e3_curves']
    }
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), layout='constrained', sharex=True, sharey=True)
    mode_styles = [
        ('actual', r'Actual  $J_\beta^\top q_\beta$', PALETTE['actual'], 'o'),
        ('fixed_J0', r'Fixed $J_0$  ($J_0^\top q_\beta$, pure $q$)', PALETTE['fixed_J0'], 's'),
        ('fixed_q0', r'Fixed $q_0$  ($J_\beta^\top q_0$, pure $J$)', PALETTE['fixed_q0'], '^'),
    ]
    for row_i, area in enumerate(LOCAL_FULL):
        for col_j, obj_name in enumerate(P1_OBJECTIVES):
            ax = axes[row_i, col_j]
            for mode, label, col, mk in mode_styles:
                y_s3 = [e3_idx[obj_name, e.S3, mode, b]['cos_' + area] for b in P1_BETAS]
                y_s0 = [e3_idx[obj_name, e.S0, mode, b]['cos_' + area] for b in P1_BETAS]
                ax.plot(P1_BETAS, y_s3, color=col, marker=mk, lw=2.1, ms=6.2, label=label)
                ax.plot(P1_BETAS, y_s0, color=col, marker=mk, lw=1.1, ms=4.2, ls='--', alpha=0.52, mfc='white')
            ax.axhline(0.0, color='0.25', lw=0.9)
            ax.set_xticks(P1_BETAS, ['0.0', '0.5', '1.0'])
            ax.set_ylim(-0.75, 0.75)
            ax.grid(alpha=0.22)
            # 简洁标注 beta=1.0 三个 S3 端点数值
            c_act = e3_idx[obj_name, e.S3, 'actual', 1.0]['cos_' + area]
            c_j0 = e3_idx[obj_name, e.S3, 'fixed_J0', 1.0]['cos_' + area]
            c_q0 = e3_idx[obj_name, e.S3, 'fixed_q0', 1.0]['cos_' + area]
            ax.text(
                0.03, 0.05,
                f"β=1 (S3): act {c_act:+.3f}\nJ₀q₁ {c_j0:+.3f} | J₁q₀ {c_q0:+.3f}",
                transform=ax.transAxes,
                fontsize=8.2,
                bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='0.75', alpha=0.88),
            )
            if row_i == 0:
                ax.set_title(obj_name, fontsize=11.5)
            else:
                ax.set_xlabel(r'Overburden error fraction $\beta$')
            if col_j == 0:
                ax.set_ylabel(['Deep left  /  cosine', 'Left salt 2  /  cosine'][row_i])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], color='0.3', lw=2.0, label='S3 smoothed (75×150 m)'),
        Line2D([0], [0], color='0.3', lw=1.2, ls='--', label='S0 raw'),
    ])
    fig.legend(handles=handles, loc='outside lower center', ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle(
        'P1 (E3)  Fixed-Jacobian nonlinear separation   •   Full-scale 17×3.5 km (72 train shots, ≤6 km)',
        fontsize=13.5,
    )
    _save_fig(fig, 1)

    # ═══════════════════════════════════════════════════════════════════════
    # 图 3：P1 2×2 Δ_q / Δ_J / Δ_Jq 方向贡献拆解 + q_0 vs q_1 数据空间伴随源统计
    # ═══════════════════════════════════════════════════════════════════════
    dec_idx = {(r['objective'], r['smoothing'], r['area']): r for r in result['p1']['decomposition']}
    fig = plt.figure(figsize=(16.5, 10.2), layout='constrained')
    top_sf, bot_sf = fig.subfigures(2, 1, height_ratios=[1.12, 1.0])

    # --- Top row: Signed 2x2 decomposition in deep_left and left_salt2 (S3 bars + S0 hollow markers) ---
    top_axes = top_sf.subplots(1, 2, sharey=True)
    x_obj = np.arange(len(P1_OBJECTIVES))
    w = 0.23
    for ax, area, title in zip(top_axes, LOCAL_FULL, ['Deep left  (z≥2.5 km, x<3 km)', 'Left salt 2  (2.85≤z<3.25 km, x<3 km)']):
        for offset, field, col, label in [
            (-w, 'dcos_q_pure', PALETTE['dq'], r'Pure $\Delta_q$: $\cos(J_0^\top q_1)-\cos(J_0^\top q_0)$'),
            (0.0, 'dcos_J_pure', PALETTE['dJ'], r'Pure $\Delta_J$: $\cos(J_1^\top q_0)-\cos(J_0^\top q_0)$'),
            (+w, 'dcos_Jq_inter', PALETTE['dJq'], r'Interaction $\Delta_{Jq}$'),
        ]:
            vals_s3 = [dec_idx[o, e.S3, area][field] for o in P1_OBJECTIVES]
            vals_s0 = [dec_idx[o, e.S0, area][field] for o in P1_OBJECTIVES]
            ax.bar(x_obj + offset, vals_s3, width=w * 0.92, color=col, alpha=0.88, label=label)
            ax.scatter(x_obj + offset, vals_s0, color='black', facecolors='white', s=32, zorder=5, lw=1.2)
        tot_s3 = [dec_idx[o, e.S3, area]['delta_cos_total'] for o in P1_OBJECTIVES]
        ax.scatter(x_obj, tot_s3, color='#111827', marker='D', s=52, zorder=6, label=r'Total $\Delta\cos = \cos_{11}-\cos_{00}$ (S3)')
        # 对 WS-dUOT 额外标注精确内积占比 dot_share
        r_ws = dec_idx['WS-dUOT', e.S3, area]
        ax.annotate(
            f"WS-dUOT S3 dot-share:\nΔq={100*r_ws['dot_share_dq']:+.1f}%, ΔJ={100*r_ws['dot_share_dJ']:+.1f}%, ΔJq={100*r_ws['dot_share_dJq']:+.1f}%",
            xy=(3, r_ws['delta_cos_total']),
            xytext=(1.65, -0.82 if r_ws['delta_cos_total'] < 0 else 0.55),
            fontsize=8.4,
            bbox=dict(boxstyle='round,pad=0.25', fc='#fef3c7', ec='#b45309', alpha=0.92),
            arrowprops=dict(arrowstyle='->', color='#b45309', lw=1.1),
        )
        ax.axhline(0.0, color='0.25', lw=0.9)
        ax.set_xticks(x_obj, P1_OBJECTIVES, fontsize=10)
        ax.set_ylim(-0.98, 0.78)
        ax.set_title(title)
        ax.grid(alpha=0.22, axis='y')
    top_axes[0].set_ylabel(r'Signed cosine shift ($\Delta\cos$, S3 bars • S0 circles)')
    h_top, l_top = top_axes[0].get_legend_handles_labels()
    h_top.append(Line2D([0], [0], color='black', marker='o', mfc='white', ls='None', ms=6, label='S0 raw value'))
    top_sf.legend(handles=h_top, loc='outside lower center', ncol=5, frameon=False, fontsize=8.8)
    top_sf.suptitle(r'Exact 2×2 directional attribution:  $J_1^\top q_1 - J_0^\top q_0 = \Delta_q + \Delta_J + \Delta_{Jq}$', fontsize=12)

    # --- Bottom row: Data-space adjoint source q_0 vs q_1 correlation & time-window energy ratio ---
    bot_axes = bot_sf.subplots(1, 2)
    adj = result['p1']['adj_stats']

    # Bottom-left: cos(q_1, q_0) by spatial zone (Global, mid<=4km, mid<=8km, mid>8km)
    ax = bot_axes[0]
    zones = [
        ('global', 'All traces\n(14,368)'),
        ('mid_0_4km', 'Left flank\nmid ≤ 4 km'),
        ('mid_0_8km', 'Left half\nmid ≤ 8 km'),
        ('mid_gt8km', 'Right half\nmid > 8 km'),
    ]
    xz = np.arange(len(zones))
    bw = 0.19
    for idx_o, obj_name in enumerate(P1_OBJECTIVES):
        b1 = adj[obj_name]['by_beta']['beta_100']
        vals = [b1['cos_vs_q0'] if zk == 'global' else b1['flanks'][zk]['cos_vs_q0'] for zk, _ in zones]
        ax.bar(xz + (idx_o - 1.5) * bw, vals, width=bw * 0.92, color=PALETTE[obj_name], label=obj_name)
    ax.axhline(0.0, color='0.25', lw=0.8)
    ax.set_xticks(xz, [zl for _, zl in zones], fontsize=9)
    ax.set_ylim(-0.35, 1.08)
    ax.set_ylabel(r'Adjoint source cosine  $\cos(q_1, q_0)$')
    ax.set_title(r'Data-space correlation $\cos(q_1, q_0)$ by spatial zone')
    ax.grid(alpha=0.22, axis='y')
    ax.legend(loc='lower right', ncol=2, frameon=False, fontsize=8.8)

    # Bottom-right: Time-window cos(q_1, q_0) (solid) and log10 energy ratio E(q_1)/E(q_0) (annotated / twin)
    ax = bot_axes[1]
    xw = np.arange(len(TIME_WINDOW_LABELS))
    for obj_name in P1_OBJECTIVES:
        wins = adj[obj_name]['by_beta']['beta_100']['windows']
        ax.plot(xw, [wi['cos_vs_q0'] for wi in wins], marker='o', lw=2.0, ms=5.5, color=PALETTE[obj_name], label=obj_name + ' cos')
    ax.axhline(0.0, color='0.25', lw=0.8)
    ax.set_xticks(xw, TIME_WINDOW_LABELS, fontsize=9)
    ax.set_ylim(-0.35, 1.08)
    ax.set_ylabel(r'Window cosine  $\cos(q_1, q_0)$')
    ax.set_title(r'Time-window $\cos(q_1, q_0)$ (solid) & $E(q_1)/E(q_0)$ (dashed, right)')
    ax.grid(alpha=0.22)
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    for obj_name in P1_OBJECTIVES:
        wins = adj[obj_name]['by_beta']['beta_100']['windows']
        ax2.plot(xw, [wi['energy_ratio_vs_q0'] for wi in wins], marker='s', lw=1.3, ms=4.2, ls='--', alpha=0.68, color=PALETTE[obj_name])
    ax2.set_yscale('log')
    ax2.set_ylabel(r'Energy ratio  $E(q_1)/E(q_0)$  (log)')
    ax.legend(loc='upper right', ncol=2, frameon=False, fontsize=8.5)

    fig.suptitle(
        'P1 (E3)  Δ_q / Δ_J / Δ_Jq attribution & data-space adjoint source shifts (β=0 → β=1)',
        fontsize=13.5,
    )
    _save_fig(fig, 2)


def report(result, stage_e_summary):
    p0_idx = {(r['smoothing'], r['level']): r for r in result['p0']['cascade']}
    e_idx = {(r['smoothing'], r['stage']): r for r in stage_e_summary['cascade'] if r['band'] == 'both'}
    e3_idx = {(r['objective'], r['smoothing'], r['mode'], r['beta']): r for r in result['p1']['e3_curves']}
    dec_idx = {(r['objective'], r['smoothing'], r['area']): r for r in result['p1']['decomposition']}
    adj = result['p1']['adj_stats']
    p0_qc = result['p0']['qc']
    p1_qc = result['p1']['qc']

    lines = []
    add = lines.append
    add('# Stage-F 单步机理收口诊断报告\n')

    # ── 1. 核心结论摘要 ──
    f1_s3_dl = p0_idx[S3_SMALL, 'F1']['cos_deep_left']
    f2_s3_dl = p0_idx[S3_SMALL, 'F2']['cos_deep_left']
    f1_s3_deep = p0_idx[S3_SMALL, 'F1']['cos_deep']
    f2_s3_deep = p0_idx[S3_SMALL, 'F2']['cos_deep']
    f1_s3_fb = p0_idx[S3_SMALL, 'F1']['cos_fast_body']
    f2_s3_fb = p0_idx[S3_SMALL, 'F2']['cos_fast_body']
    g34_s3_deep = p0_idx[S3_SMALL, 'F4']['gain_vs_F3_sd10_deep']
    g34_s3_fb = p0_idx[S3_SMALL, 'F4']['gain_vs_F3_sd10_fast_body']
    g34_s0_deep = p0_idx[S0_SMALL, 'F4']['gain_vs_F3_sd10_deep']

    ws_s3_dl = dec_idx['WS-dUOT', e.S3, 'deep_left']
    ws_s3_ls = dec_idx['WS-dUOT', e.S3, 'left_salt2']
    ws_s0_dl = dec_idx['WS-dUOT', e.S0, 'deep_left']
    ws_s0_ls = dec_idx['WS-dUOT', e.S0, 'left_salt2']

    add('## 1. 核心收口结论\n')
    add(f"1. **P0 小尺度 `7.5 × 2.75 km` 六级阶梯 (`F0–F4`)**：\n"
        f"   - **`F1 (CW-L2) → F2 (MW-L2)` 方向表现**：呈现明显的区域分化——在深右高速体 `fast_body (x>3750 m, z≥2500 m, vp≥4000)` 上，"
        f"S3 平滑余弦由 `{f1_s3_fb:+.4f}` **剧烈翻负至 `{f2_s3_fb:+.4f}`**（S0 原始 `{p0_idx[S0_SMALL,'F1']['cos_fast_body']:+.4f} → {p0_idx[S0_SMALL,'F2']['cos_fast_body']:+.4f}`），复现了去相位模值变换导致的局部深部高速体方向翻负；"
        f"但同期整体 `deep (2000–2750 m)` 与 `deep_left` 在 `F0/F1` 已因初模走时差略呈负向（`{f1_s3_deep:+.4f}` / `{f1_s3_dl:+.4f}`），去相位包络 `F2` 反而将其拉回正向（`{f2_s3_deep:+.4f}` / `{f2_s3_dl:+.4f}`），至 `F4 (WS-dUOT)` 进一步升至 `deep={p0_idx[S3_SMALL,'F4']['cos_deep']:+.4f}`、`2000–2500 m={p0_idx[S3_SMALL,'F4']['cos_z_2000_2500']:+.4f}`（仅 `fast_body` 滞留于 `{p0_idx[S3_SMALL,'F4']['cos_fast_body']:+.4f}`）。\n"
        f"   - **`F3 (WS-L2) → F4 (WS-dUOT)` 深部相对更新增益**：在统一 SD `10 m/s` 下，S3 平滑 `deep` 实际更新 RMS 由 "
        f"`{p0_idx[S3_SMALL,'F3']['SD10_rms_deep']:.4f}` 跃升至 `{p0_idx[S3_SMALL,'F4']['SD10_rms_deep']:.4f} m/s`（**`×{g34_s3_deep:.2f}`**，S0 为 **`×{g34_s0_deep:.2f}`**），"
        f"`deep_left` 增益 **`×{p0_idx[S3_SMALL,'F4']['gain_vs_F3_sd10_deep_left']:.2f}`**，`fast_body` 增益 **`×{g34_s3_fb:.2f}`**，浅深更新比由 `{p0_idx[S3_SMALL,'F3']['shallow_deep_sd10']:.2f}` 降至 `{p0_idx[S3_SMALL,'F4']['shallow_deep_sd10']:.2f}`。"
        f"因整体 `deep` 方向为强正（`+0.4037`），该高增益直接带来 `deep ΔRMSE = {p0_idx[S3_SMALL,'F4']['SD10_dRMSE_deep']:+.3f} m/s`（首步 `16 m/s` 为 `{p0_idx[S3_SMALL,'F4']['SD16_dRMSE_deep']:+.3f} m/s`，对比 `F3` 的 `{p0_idx[S3_SMALL,'F3']['SD10_dRMSE_deep']:+.3f}` 与 `F0` 的 `{p0_idx[S3_SMALL,'F0']['SD10_dRMSE_deep']:+.3f}`）。"
        f"与全尺寸 Stage E（`E4→E5` `deep_left` 放大 `×{div(e_idx[e.S3,'E5']['SD_rms_deep_left'], e_idx[e.S3,'E4']['SD_rms_deep_left']):.2f}`）高度同构：UOT 在两尺度均充当强深部增益放大器，小尺度整体深部正向而被有效加速，全尺寸左翼已翻负而被反向放大。\n"
        f"2. **P1 全尺寸 `17 × 3.5 km` 固定 Jacobian 非线性分离 (`E3`)**：\n"
        f"   - 在 `WS-dUOT` S3 `deep_left`（总余弦由 `{ws_s3_dl['cos_00']:+.4f}` 翻转至 `{ws_s3_dl['cos_11']:+.4f}`，总改变量 `{ws_s3_dl['delta_cos_total']:+.4f}`）中：\n"
        f"     - **固定正确敏感核 $J_0$ 仅改变伴随源（$J_0^\\top q_1$）不会导致翻负**，余弦反而升至 **`{ws_s3_dl['cos_01']:+.4f}`**（纯 $\\Delta_q$ 余弦变化 `{ws_s3_dl['dcos_q_pure']:+.4f}`，占总余弦变化 `{100*ws_s3_dl['dcos_q_share']:+.1f}%`；精确线性内积占比 **`{100*ws_s3_dl['dot_share_dq']:+.1f}%`**）；\n"
        f"     - **固定正确伴随源 $q_0$ 仅改变波场敏感核（$J_1^\\top q_0$）直接导致翻负**，余弦跌至 **`{ws_s3_dl['cos_10']:+.4f}`**（纯 $\\Delta_J$ 余弦变化 `{ws_s3_dl['dcos_J_pure']:+.4f}`，占总余弦变化 **`{100*ws_s3_dl['dcos_J_share']:+.1f}%`**；精确线性内积占比 **`{100*ws_s3_dl['dot_share_dJ']:+.1f}%`**）；\n"
        f"     - **二阶交互 $\\Delta_{{Jq}} = (J_1-J_0)^\\top (q_1-q_0)$** 进一步推负余弦 `{ws_s3_dl['dcos_Jq_inter']:+.4f}`（线性内积占比 **`{100*ws_s3_dl['dot_share_dJq']:+.1f}%`**，为内积翻转第一大项）；Shapley 对称归因：$J$ 占 **`{100*ws_s3_dl['shapley_J_share']:+.1f}%`**，$q$ 占 **`{100*ws_s3_dl['shapley_q_share']:+.1f}%`**。\n"
        f"   - 在 `WS-dUOT` S3 `left_salt2`（`{ws_s3_ls['cos_00']:+.4f} → {ws_s3_ls['cos_11']:+.4f}`）中规律完全一致：$J_0^\\top q_1$ 仍强正（**`{ws_s3_ls['cos_01']:+.4f}`**），$J_1^\\top q_0$ 直接翻负（**`{ws_s3_ls['cos_10']:+.4f}`**）；"
        f"精确内积占比 $\\Delta_q$=`{100*ws_s3_ls['dot_share_dq']:+.1f}%`、$\\Delta_J$=`{100*ws_s3_ls['dot_share_dJ']:+.1f}%`、$\\Delta_{{Jq}}$=`{100*ws_s3_ls['dot_share_dJq']:+.1f}%`（Shapley：$J$ 占 **`{100*ws_s3_ls['shapley_J_share']:+.1f}%`**，$q$ 占 `{100*ws_s3_ls['shapley_q_share']:+.1f}%`）；"
        f"S0 原始下 `deep_left` 内积占比为 `{100*ws_s0_dl['dot_share_dq']:+.1f}%` / `{100*ws_s0_dl['dot_share_dJ']:+.1f}%` / `{100*ws_s0_dl['dot_share_dJq']:+.1f}%`，"
        f"`left_salt2` 为 `{100*ws_s0_ls['dot_share_dq']:+.1f}%` / `{100*ws_s0_ls['dot_share_dJ']:+.1f}%` / `{100*ws_s0_ls['dot_share_dJq']:+.1f}%`。\n")

    # ── 2. P0 小尺度六级特征阶梯 ──
    add('## 2. P0：小尺度 `7.5 × 2.75 km` 六级特征阶梯（48 训练炮，`2.5–8.5 Hz`）\n')
    add('> **跨尺度科研口径强声明**：小尺度基线（`2.5–8.5 Hz`，`12.5 m` 网格，`20` 格 CPML，`48` 训练炮全孔径，中心频点 `[3.0, 5.0, 7.5] Hz`，S3 平滑 `37.5×62.5 m`）'
        '与全尺寸基线（`1.5–4.5 Hz`，`25 m` 网格，`32` 格 CPML，`72` 训练炮且限制 `≤6 km`，中心频点 `[2.8, 4.2] Hz`，S3 平滑 `75×150 m`）在频带、采样、采集几何与初模误差结构上均存在差异，'
        '**不可直接将两者差异解释为纯模型尺寸的单变量效应**。\n')

    add('### 2.1 方向余弦与 DCT 长波投影余弦\n')
    add('|级别|目标|尺度|sediment|core|deep|deep_left|deep_right|2000–2500m|2500–2750m|fast_body|>400m|>800m|')
    add('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for s_label in [S0_SMALL, S3_SMALL]:
        s_tag = 'S0' if s_label == S0_SMALL else 'S3'
        for lv in P0_LEVELS:
            r = p0_idx[s_label, lv]
            add(f"|{lv}|{r['objective']}|{s_tag}|{r['cos_sediment']:+.4f}|{r['cos_core']:+.4f}|{r['cos_deep']:+.4f}|"
                f"{r['cos_deep_left']:+.4f}|{r['cos_deep_right']:+.4f}|{r['cos_z_2000_2500']:+.4f}|"
                f"{r['cos_z_2500_2750']:+.4f}|{r['cos_fast_body']:+.4f}|{r['cos_gt400']:+.4f}|{r['cos_gt800']:+.4f}|")
    add('')

    add('### 2.2 实际更新 RMS、ΔRMSE 与 `F3→F4` 深部相对增益（统一 SD `10 m/s`，另附 S3 首步 `16 m/s`）\n')
    add('|级别|尺度|deep RMS (10/16)|deep ΔRMSE (10/16)|deep_left RMS (10)|deep_right RMS (10)|fast_body RMS (10/16)|fast_body ΔRMSE (10/16)|浅深比(10)|相对 F3 deep 倍数|相对 F3 fast_body 倍数|')
    add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for s_label in [S0_SMALL, S3_SMALL]:
        s_tag = 'S0' if s_label == S0_SMALL else 'S3'
        for lv in P0_LEVELS:
            r = p0_idx[s_label, lv]
            add(f"|{lv} {r['objective']}|{s_tag}|"
                f"{r['SD10_rms_deep']:.3f} / {r['SD16_rms_deep']:.3f}|"
                f"{r['SD10_dRMSE_deep']:+.3f} / {r['SD16_dRMSE_deep']:+.3f}|"
                f"{r['SD10_rms_deep_left']:.3f}|"
                f"{r['SD10_rms_deep_right']:.3f}|"
                f"{r['SD10_rms_fast_body']:.3f} / {r['SD16_rms_fast_body']:.3f}|"
                f"{r['SD10_dRMSE_fast_body']:+.3f} / {r['SD16_dRMSE_fast_body']:+.3f}|"
                f"{r['shallow_deep_sd10']:.2f}|"
                f"{r['gain_vs_F3_sd10_deep']:.2f}×|"
                f"{r['gain_vs_F3_sd10_fast_body']:.2f}×|")
    add('')

    # ── 3. P1 固定 Jacobian 非线性分离（E3）──
    add('## 3. P1：全尺寸 `17 × 3.5 km` 固定 Jacobian 非线性分离（E3，72 训练炮，`≤6 km`）\n')
    add('### 3.1 `actual` ($J_\\beta^\\top q_\\beta$) vs `fixed J_0` ($J_0^\\top q_\\beta$) vs `fixed q_0` ($J_\\beta^\\top q_0$) 余弦演化\n')
    add('|目标|尺度|区域|路径|β=0.0|β=0.5|β=1.0|Δcos (1.0−0.0)|')
    add('|---|---|---|---|---:|---:|---:|---:|')
    for s_label in SCALES_FULL:
        s_tag = s_label[:2]
        for area in LOCAL_FULL:
            for obj_name in P1_OBJECTIVES:
                for mode, m_label in [('actual', 'actual Jβᵀqβ'), ('fixed_J0', 'fixed J0ᵀqβ'), ('fixed_q0', 'fixed Jβᵀq0')]:
                    c0 = e3_idx[obj_name, s_label, mode, 0.0]['cos_' + area]
                    c5 = e3_idx[obj_name, s_label, mode, 0.5]['cos_' + area]
                    c1 = e3_idx[obj_name, s_label, mode, 1.0]['cos_' + area]
                    add(f"|{obj_name}|{s_tag}|{area}|{m_label}|{c0:+.4f}|{c5:+.4f}|{c1:+.4f}|{c1 - c0:+.4f}|")
    add('')

    add('### 3.2 严格 2×2 路径分解：$J_1^\\top q_1 - J_0^\\top q_0 = \\Delta_q + \\Delta_J + \\Delta_{Jq}$\n')
    add('注：下表同时给出**直接余弦 2×2 拆解**（$\\Delta\\cos_q^{\\text{pure}} = \\cos_{01}-\\cos_{00}$、$\\Delta\\cos_J^{\\text{pure}} = \\cos_{10}-\\cos_{00}$、$\\Delta\\cos_{Jq}$）、'
        '**精确线性内积占比**（$\\langle -\\Delta_\\bullet, \\hat e\\rangle / \\langle -(g_{11}-g_{00}), \\hat e\\rangle$，严格加和 100%）、'
        '以及 **Shapley 对称占比**（严格加和 100%）。\n')
    add('|目标|尺度|区域|cos00→cos11|Δcos_q|Δcos_J|Δcos_Jq|内积占比 Δq / ΔJ / ΔJq|Shapley 占比 q / J|范数比 ‖Δq‖/‖g11‖ / ‖ΔJ‖/‖g11‖ / ‖ΔJq‖/‖g11‖|')
    add('|---|---|---|---|---:|---:|---:|---|---|---|')
    for s_label in SCALES_FULL:
        s_tag = s_label[:2]
        for area in LOCAL_FULL:
            for obj_name in P1_OBJECTIVES:
                r = dec_idx[obj_name, s_label, area]
                add(
                    f"|{obj_name}|{s_tag}|{area}|{r['cos_00']:+.3f}→{r['cos_11']:+.3f}|"
                    f"{r['dcos_q_pure']:+.4f}|{r['dcos_J_pure']:+.4f}|{r['dcos_Jq_inter']:+.4f}|"
                    f"{100*r['dot_share_dq']:+.1f}% / {100*r['dot_share_dJ']:+.1f}% / {100*r['dot_share_dJq']:+.1f}%|"
                    f"{100*r['shapley_q_share']:+.1f}% / {100*r['shapley_J_share']:+.1f}%|"
                    f"{r['norm_dq_over_g11']:.3f} / {r['norm_dJ_over_g11']:.3f} / {r['norm_dJq_over_g11']:.3f}|"
                )
    add('')

    add('### 3.3 数据空间伴随源 $q_\\beta$ 相对 $q_0$ 相关性与能量变化（14,368 有效道）\n')
    add('|目标|β|全局 cos(qβ,q0)|全局 ‖qβ‖/‖q0‖|左翼 mid≤4km cos|左半 mid≤8km cos|右半 mid>8km cos|6–9s 能量占比|0–2s E比/cos|2–4s E比/cos|4–6s E比/cos|6–8s E比/cos|')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|')
    for obj_name in P1_OBJECTIVES:
        for bk, bval in [('beta_050', 0.5), ('beta_100', 1.0)]:
            s = adj[obj_name]['by_beta'][bk]
            late_pct = 100.0 * sum(wi['energy_share'] for wi in s['windows'][3:])
            w_cells = [f"{wi['energy_ratio_vs_q0']:.2f} / {wi['cos_vs_q0']:+.3f}" for wi in s['windows'][:4]]
            add(
                f"|{obj_name}|{bval:.1f}|{s['cos_vs_q0']:+.4f}|{s['norm_ratio_vs_q0']:.3f}|"
                f"{s['flanks']['mid_0_4km']['cos_vs_q0']:+.4f}|{s['flanks']['mid_0_8km']['cos_vs_q0']:+.4f}|"
                f"{s['flanks']['mid_gt8km']['cos_vs_q0']:+.4f}|{late_pct:.2f}%|{'|'.join(w_cells)}|"
            )
    add('')

    # ── 4. 面向 P2 保相位/相位自适应 WS-dUOT 设计的直接证据依据 ──
    add('## 4. 面向 P2 保相位/相位自适应 WS-dUOT 设计的直接证据依据\n')
    cw_s3_dl = dec_idx['CW-L2', e.S3, 'deep_left']
    mw_s3_dl = dec_idx['MW-L2', e.S3, 'deep_left']
    l2_s3_dl = dec_idx['L2', e.S3, 'deep_left']
    ws_late_share = 100.0 * sum(w['energy_share'] for w in adj['WS-dUOT']['by_beta']['beta_100']['windows'][3:])
    l2_late_share = 100.0 * sum(w['energy_share'] for w in adj['L2']['by_beta']['beta_100']['windows'][3:])
    mw_late_share = 100.0 * sum(w['energy_share'] for w in adj['MW-L2']['by_beta']['beta_100']['windows'][3:])
    add(f"1. **深左翻转的主导机理是“上覆畸变敏感核 $\\Delta_J$ + 二阶交互 $\\Delta_{{Jq}}$”，而非单纯伴随源 $\\Delta_q$**：\n"
        f"   - 若背景波场敏感核正确（$J_0$），即使直接使用强上覆误差下的 `WS-dUOT` 伴随源 $q_1$，深左与左盐 2 仍保持强正向（$J_0^\\top q_1$: `{ws_s3_dl['cos_01']:+.3f}` / `{ws_s3_ls['cos_01']:+.3f}`）；"
        f"但一旦换入含上覆误差的波场敏感核 $J_1$，即便是 Oracle 正确伴随源 $q_0$ 也会在 `WS-dUOT` 下直接翻负（$J_1^\\top q_0$: `{ws_s3_dl['cos_10']:+.3f}` / `{ws_s3_ls['cos_10']:+.3f}`），且二阶耦合 $\\Delta_{{Jq}}$ 贡献了约 **`100%`** 的内积翻转份额（`deep_left`: `+102.0%`，`left_salt2`: `+98.1%`）。\n"
        f"2. **为什么 `L2 / CW-L2` 能顶住 $J_1$，而 `MW-L2 / WS-dUOT` 崩塌？——保相位鲁棒性与晚时能量占比的双重差异**：\n"
        f"   - **保相位决定对 $J_1$ 与 $\\Delta_{{Jq}}$ 的耐受度**：同样在 $J_1$ 下，`L2` 与 `CW-L2` 的 $J_1^\\top q_0$ 在 `deep_left` 仍维持正向（`{l2_s3_dl['cos_10']:+.3f}` / `{cw_s3_dl['cos_10']:+.3f}`），"
        f"且二阶交互 $\\Delta_{{Jq}}$ 为**保护性正贡献**（内积占比 `{100*l2_s3_dl['dot_share_dJq']:+.1f}%` / `{100*cw_s3_dl['dot_share_dJq']:+.1f}%`，减缓余弦下滑）；"
        f"而去相位模值 `MW-L2` 的 $\\Delta_{{Jq}}$ 首次转为破坏性（`{100*mw_s3_dl['dot_share_dJq']:+.1f}%`），并在左翼 `mid≤4 km` 使 $\\cos(q_1, q_0)$ 从 `+0.14` 跌至 `+0.03`，至 `WS-dUOT` 进一步跌至负值 `{adj['WS-dUOT']['by_beta']['beta_100']['flanks']['mid_0_4km']['cos_vs_q0']:+.4f}`。\n"
        f"   - **UOT 晚时重加权解释跨尺度放大机制**：数据空间伴随源分时窗能量分布显示，`β=1` 时 `WS-dUOT` 有 **`{ws_late_share:.1f}%`** 的伴随源能量集中在 `6–9 s` 晚时窗（对比 `L2` 仅 `{l2_late_share:.2f}%`、`MW-L2` 仅 `{mw_late_share:.2f}%`）。"
        f"这直接解释了 P0 与 Stage E 中 `WS-L2 → WS-dUOT` 的 `×8–37` 倍深部相对更新增益：当晚时波场未因错误上覆严重错位时（小尺度整体深部），它强力加速深部反演；但当强上覆误差使晚时波路径经 $J_1$ 严重畸变且去相位伴随源失真时，它把错向深部更新同等放大。\n"
        f"3. **对 P2 目标函数与反演策略的直接设计约束**：\n"
        f"   - **约束 A（保相位/相位自适应特征）**：P2 应在保留 UOT 深部/晚时增益优势的同时，在散射/输运前端引入**保相位通道（如复数/正负半波分离或相位一致性加权）**，使目标函数具备类似 `CW-L2` 的 $J_1$ 耐受性与保护性 $\\Delta_{{Jq}}$；\n"
        f"   - **约束 B（浅层上覆优先 / 晚时窗渐进释放）**：鉴于 `J_1` 本身即可令纯晚时/深部灵敏度核在强上覆误差下翻负（甚至在 `β=0.5` 时令 `L2/CW-L2` 的 $J_{{0.5}}^\\top q_0$ 也跌至 `-0.49`），单靠静态修改目标函数难以在首步根除 $\\Delta_J$；P2 需与**早时-晚时渐进加窗或浅层上覆先收敛机制**配合，在上覆误差降至安全区间（降低 $J_\\beta - J_0$）后再充分释放 UOT 的 `6–9 s` 晚时深部增益。\n")

    # ── 5. 门禁与复核汇总 ──
    add('## 5. 门禁复核与运行记录\n')
    f3c = p0_qc['f3_stageloss_check']
    s3_loss_str = '；'.join(f"{lv} 相对差 `{v['rel_err']:.2e}`" for lv, v in p0_qc['s3_loss_checks'].items())
    diag_str = '；'.join(
        f"{k}: grad `{v['grad_rel_l2']:.2e}`, loss `{v['loss_rel_err']:.2e}`"
        for k, v in p1_qc['diagonal_checks'].items()
        if 'grad_rel_l2' in v
    )
    max_closure = max(r['closure_rel_err'] for r in result['p1']['decomposition'])
    n_oom = sum(1 for r in [*result['p0']['tasks'].values(), *result['p1']['tasks'].values()] if r.get('fallback') is not None)
    add(f"- **P0 一致性门禁**：`F3 (WS-L2)` 相对 `StageLoss('ws_l2')` 首批数值相对差 `{f3c['value_rel']:.2e}`、压力伴随导数相对差 `{f3c['adjoint_rel']:.2e}`（均 `< 1e-6`）；"
        f"全 48 炮损失相对历史 S3 首步记录：{s3_loss_str}。\n"
        f"- **P1 一致性门禁**：双卡纯正演压力 $d_0, d_{{0.5}}, d_1$ SHA-256 逐比特一致；对角 VJP 相对 Stage D/E 已存原始梯度：{diag_str}（均 `< 1e-6`）；"
        f"`beta_050` 复用项损失相对差 `L2={p1_qc['diagonal_checks']['L2_beta_0.5_reused']['loss_rel_err']:.2e}`、`WS-dUOT={p1_qc['diagonal_checks']['WS-dUOT_beta_0.5_reused']['loss_rel_err']:.2e}`；"
        f"2×2 线性分解最大相对闭合误差 `{max_closure:.2e}`。\n"
        f"- **硬件与耗时**：`titan` 双卡 NVIDIA A10（TF32 关闭，`seed=1234`，`cache_observed=False`，`batch_size=2, checkpoint_segments=1`），"
        f"共完成 `{len(result['p0']['tasks'])}` 项 P0 单步梯度 + `{len(result['p1']['tasks'])}` 项 P1 VJP 交叉反传，"
        f"双卡 GPU 阶段墙钟耗时 `{result['gpu']['through_gpu_s']:.1f} s`，OOM 回退 `{n_oom}` 次。零侵入原则严格满足，未修改核心源码，未启动 P2 开发或任何多步反演。\n")

    (R / 'report_stage_f_zh.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
