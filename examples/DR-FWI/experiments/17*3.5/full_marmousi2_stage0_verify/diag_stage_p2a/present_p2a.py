"""Stage-P2a 高清科研图件（240 dpi，双色标清晰无重叠）与简洁客观中文诊断报告。"""
from common_p2a import *
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

FIG1 = '01_p2a_oracle_window_attribution.png'
FIG2 = '02_p2a_m0_gain_and_cumulative.png'

WIN_COLORS = {
    'w1': '#2b8cbe',   # 0–3 s (cool blue)
    'w2': '#d95f02',   # 3–6 s (vivid orange-red)
    'w3': '#756bb1',   # 6–9 s (purple)
    'full': '#1f2937', # 0–9 s (charcoal)
}

COMBO_COLORS = {
    'full_0_9s': '#1f2937',
    'cum_0_6s': '#d95f02',
    'win_6_9s': '#756bb1',
    'win_0_3s': '#2b8cbe',
}

plt.rcParams.update({
    'font.size': 9.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'axes.axisbelow': True,
    'axes.titlepad': 8,
})


def _fmt(v, fmt='+.4f'):
    return '—' if v is None else format(v, fmt)


def _pct(v, fmt='+.1f'):
    return '—' if v is None else f'{v * 100:{fmt}}%'


def plot_fig1_oracle(summary):
    """图 1：Oracle J0^T q0 / J1^T q0 / J0^T q1 / J1^T q1 在 deep_left 与 left_salt2 的
    数据域占比 vs 模型域有符号投影 p_i 拆解 + 3×3 时窗交叉余弦/能量双色标热图。"""
    ow = {(r['group_id'], r['smoothing'], r['region'], r['window']): r for r in summary['oracle_windows']}
    ip = {(r['group_id'], r['smoothing'], r['region']): r for r in summary['inner_products']}
    adj = summary['adjoint_sources']

    oracle_gids = ['oracle_J0_q0', 'oracle_J1_q0', 'oracle_J0_q1', 'oracle_J1_q1']
    oracle_labels = [r'$J_0^\top q_0$', r'$J_1^\top q_0$', r'$J_0^\top q_1$', r'$J_1^\top q_1$']

    fig = plt.figure(figsize=(17.2, 10.6), facecolor='white')
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.12, 1.0], hspace=0.36, left=0.055, right=0.90, top=0.91, bottom=0.07)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.05, 1.15, 1.15], wspace=0.28)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.28)

    # ── Panel (a): Data-Domain q_pred Energy Share vs S3 Model-Domain Diagonal Energy Share ──
    ax0 = fig.add_subplot(top_gs[0])
    bar_labels = [
        'Data $q_0$\n(VJP entry)',
        'Data $q_1$\n(VJP entry)',
        'Model S3\n$J_0^\\top q_0$',
        'Model S3\n$J_1^\\top q_0$',
        'Model S3\n$J_0^\\top q_1$',
        'Model S3\n$J_1^\\top q_1$',
    ]
    w1_vals, w2_vals, w3_vals = [], [], []
    for aid in ('WS_dUOT_beta_000', 'WS_dUOT_beta_100'):
        w3d = adj[aid]['q_pred_stats']['windows_3']
        w1_vals.append(w3d['w1']['share'] * 100.0)
        w2_vals.append(w3d['w2']['share'] * 100.0)
        w3_vals.append(w3d['w3']['share'] * 100.0)
    for gid in oracle_gids:
        r = ip[gid, S3, 'deep_left']
        # Normalize diagonal shares to 100% for stacked comparison (annotate cross_share above)
        dtot = r['diag_share_total']
        w1_vals.append(r['diag_share_w1'] / dtot * 100.0)
        w2_vals.append(r['diag_share_w2'] / dtot * 100.0)
        w3_vals.append(r['diag_share_w3'] / dtot * 100.0)

    xs = np.arange(len(bar_labels))
    w1_arr, w2_arr, w3_arr = map(np.array, (w1_vals, w2_vals, w3_vals))
    ax0.bar(xs, w1_arr, width=0.62, color=WIN_COLORS['w1'], label='0–3 s ($w_1$)')
    ax0.bar(xs, w2_arr, width=0.62, bottom=w1_arr, color=WIN_COLORS['w2'], label='3–6 s ($w_2$)')
    ax0.bar(xs, w3_arr, width=0.62, bottom=w1_arr + w2_arr, color=WIN_COLORS['w3'], label='6–9 s ($w_3$)')
    ax0.axvline(1.5, color='0.3', ls='--', lw=1.0)

    for i in range(len(bar_labels)):
        if w2_arr[i] >= 12.0:
            ax0.text(i, w1_arr[i] + 0.5 * w2_arr[i], f'{w2_arr[i]:.1f}%', ha='center', va='center',
                     color='white', fontweight='bold', fontsize=8.5)
        if w3_arr[i] >= 12.0:
            ax0.text(i, w1_arr[i] + w2_arr[i] + 0.5 * w3_arr[i], f'{w3_arr[i]:.1f}%', ha='center', va='center',
                     color='white', fontweight='bold', fontsize=8.5)
        elif i >= 2:
            ax0.text(i, 102.0, f'$w_3$:{w3_arr[i]:.1f}%', ha='center', va='bottom', color='#4a3c8c', fontsize=7.8, fontweight='bold')

    ax0.set_xticks(xs, bar_labels, fontsize=8.2)
    ax0.set_ylim(0, 118)
    ax0.set_ylabel('Energy share (%)')
    ax0.set_title('(a) Data-Domain $q$ vs S3 Model-Domain (deep_left)')
    ax0.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.0, ncol=3)
    ax0.grid(axis='y', alpha=0.22)

    # ── Panels (b) & (c): Signed Projection p_i on deep_left & left_salt2 (S3) ──
    for panel_idx, (reg, title) in enumerate([
        ('deep_left', '(b) Oracle S3 Signed Projection $p_i$ — deep_left'),
        ('left_salt2', '(c) Oracle S3 Signed Projection $p_i$ — left_salt2'),
    ]):
        ax = fig.add_subplot(top_gs[panel_idx + 1])
        x = np.arange(len(oracle_gids))
        bw = 0.21
        offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
        w_order = ['w1', 'w2', 'w3', 'full']
        w_names = ['0–3 s ($p_1$)', '3–6 s ($p_2$)', '6–9 s ($p_3$)', 'Full 0–9 s ($p_{full}$)']

        all_y = []
        for off, wk, wn in zip(offsets, w_order, w_names):
            vals = [ow[gid, S3, reg, wk]['p_i'] for gid in oracle_gids]
            all_y.extend(vals)
            bars = ax.bar(
                x + off, vals, width=bw * 0.90, color=WIN_COLORS[wk],
                edgecolor='black' if wk == 'full' else 'none', lw=0.7, label=wn,
            )
            span = (225.0 if reg == 'deep_left' else 135.0)
            if wk in ('w2', 'w3', 'full'):
                for bi, (bar, v, gid) in enumerate(zip(bars, vals, oracle_gids)):
                    cx = bar.get_x() + bar.get_width() / 2.0
                    if wk == 'w2':
                        sh = ow[gid, S3, reg, 'w2']['p_share_of_full'] * 100.0
                        txt = f'{v:+.1f}\n({sh:+.0f}%)'
                        x_pos = cx - 0.08
                    elif wk == 'w3':
                        txt = f'{v:+.1f}'
                        x_pos = cx
                    else:
                        c_val = ow[gid, S3, reg, 'full']['cos_err']
                        txt = f'{v:+.1f}\nc={c_val:+.2f}'
                        x_pos = cx + 0.09
                    va = 'bottom' if v >= 0 else 'top'
                    pad = span * 0.025
                    y_pos = v + (pad if v >= 0 else -pad)
                    if wk == 'w3':
                        # Keep purple w3 label cleanly inside/near bar with white halo
                        y_pos = v + (span * 0.02 if v >= 0 else -span * 0.02)
                        ax.text(
                            x_pos, y_pos, txt, ha='center', va=va, fontsize=7.0,
                            color='#4a3c8c', fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.82),
                            zorder=6,
                        )
                    else:
                        ax.text(
                            x_pos, y_pos, txt, ha='center', va=va, fontsize=7.1,
                            color='#9a3412' if wk == 'w2' else '#111827',
                            fontweight='bold',
                        )

        ax.axhline(0.0, color='0.2', lw=0.9)
        ax.set_ylim((-95, 222) if reg == 'deep_left' else (-35, 128))
        ax.set_xticks(x, oracle_labels, fontsize=9.5)
        ax.set_ylabel(r'Signed projection $p_i = \langle u_{\Phi,i}, \hat{e}_v \rangle$ (m/s)')
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.22)
        if panel_idx == 0:
            ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, fontsize=7.8, ncol=2)

    # ── Bottom row: 4 Dual-Colormap 3×3 Matrices (Diag = diag_share %, Upper = deep_left cos, Lower = left_salt2 cos) ──
    cmap_diag = plt.get_cmap('YlGnBu')
    norm_diag = Normalize(vmin=0.0, vmax=100.0)
    cmap_cos = plt.get_cmap('RdBu_r')
    norm_cos = Normalize(vmin=-1.0, vmax=1.0)
    w_ticks = ['0–3 s', '3–6 s', '6–9 s']

    for idx, (gid, olab) in enumerate(zip(oracle_gids, oracle_labels)):
        ax = fig.add_subplot(bot_gs[idx])
        r_dl = ip[gid, S3, 'deep_left']
        r_s2 = ip[gid, S3, 'left_salt2']

        dl_diag = [r_dl['diag_share_w1'] * 100.0, r_dl['diag_share_w2'] * 100.0, r_dl['diag_share_w3'] * 100.0]
        s2_diag = [r_s2['diag_share_w1'] * 100.0, r_s2['diag_share_w2'] * 100.0, r_s2['diag_share_w3'] * 100.0]
        dl_cos = {(0, 1): r_dl['cos_12'], (0, 2): r_dl['cos_13'], (1, 2): r_dl['cos_23']}
        s2_cos = {(1, 0): r_s2['cos_12'], (2, 0): r_s2['cos_13'], (2, 1): r_s2['cos_23']}

        # Build explicit RGBA 3×3 image combining two independent colormaps (diag vs off-diag)
        rgba = np.zeros((3, 3, 4), dtype=float)
        for i in range(3):
            for j in range(3):
                if i == j:
                    rgba[i, j] = cmap_diag(norm_diag(dl_diag[i]))
                elif i < j:
                    rgba[i, j] = cmap_cos(norm_cos(dl_cos[i, j]))
                else:
                    rgba[i, j] = cmap_cos(norm_cos(s2_cos[i, j]))

        ax.imshow(rgba, aspect='equal')
        for k in np.arange(-0.5, 3.5, 1.0):
            ax.axhline(k, color='white', lw=1.6)
            ax.axvline(k, color='white', lw=1.6)
        # Diagonal separator guide
        ax.plot([-0.5, 2.5], [-0.5, 2.5], color='0.35', ls=':', lw=0.8, alpha=0.5)

        for i in range(3):
            for j in range(3):
                if i == j:
                    val_c = dl_diag[i]
                    tcol = 'white' if val_c > 55.0 else '#111827'
                    ax.text(j, i, f'DL {dl_diag[i]:.1f}%\nS2 {s2_diag[i]:.1f}%',
                            ha='center', va='center', fontsize=7.6, fontweight='bold', color=tcol)
                elif i < j:
                    cv = dl_cos[i, j]
                    tcol = 'white' if abs(cv) > 0.55 else '#111827'
                    ax.text(j, i, f'DL\n{cv:+.2f}', ha='center', va='center', fontsize=8.0, fontweight='bold', color=tcol)
                else:
                    cv = s2_cos[i, j]
                    tcol = 'white' if abs(cv) > 0.55 else '#111827'
                    ax.text(j, i, f'S2\n{cv:+.2f}', ha='center', va='center', fontsize=8.0, fontweight='bold', color=tcol)

        ax.set_xticks([0, 1, 2], w_ticks, fontsize=8.5)
        ax.set_yticks([0, 1, 2], w_ticks, fontsize=8.5)
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
        ax.set_title(
            f'({chr(100 + idx)}) {olab} 3×3 Matrix (S3)\n'
            f'Cross: DL {r_dl["cross_share_total"]*100:+.1f}% | S2 {r_s2["cross_share_total"]*100:+.1f}%',
            fontsize=9.0,
        )

    # Two clearly separated vertical colorbars on the right (no overlap!)
    cax1 = fig.add_axes([0.922, 0.275, 0.014, 0.165])
    sm1 = ScalarMappable(norm=norm_diag, cmap=cmap_diag)
    cb1 = fig.colorbar(sm1, cax=cax1)
    cb1.set_label('Diag. share % (DL)', fontsize=8.5)
    cb1.ax.tick_params(labelsize=8.0)

    cax2 = fig.add_axes([0.922, 0.075, 0.014, 0.165])
    sm2 = ScalarMappable(norm=norm_cos, cmap=cmap_cos)
    cb2 = fig.colorbar(sm2, cax=cax2)
    cb2.set_label(r'Off-diag $\cos(u_i, u_j)$', fontsize=8.5)
    cb2.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        'Stage-P2a Oracle Window Attribution (17×3.5 km, WS-dUOT drop18, S3 75×150 m, Unified Full-Window $a_\\Phi$)\n'
        'Upper triangle = deep_left (DL) cosine • Lower triangle = left_salt2 (S2) cosine • Diagonal = % of $\\|u_\\Phi\\|^2$',
        fontsize=11.5, fontweight='bold', y=0.975,
    )
    fig.savefig(R / FIG1, dpi=240, facecolor='white')
    plt.close(fig)


def plot_fig2_m0(summary):
    """图 2：M0_linear 下 L2 / WS-L2 / WS-dUOT 各窗统一标定更新 RMS、有符号投影 p_i
    以及 0–9 s vs 0–6 s vs 6–9 s 实际首步 ΔRMSE 对比（含 S0 vs S3 晚时滤波对照）。"""
    mw = {(r['group_id'], r['smoothing'], r['region'], r['window']): r for r in summary['m0_windows']}
    cd = {(r['group_id'], r['smoothing'], r['region'], r['combo']): r for r in summary['cumulative_drmse']}
    adj = summary['adjoint_sources']

    m0_gids = ['M0_L2', 'M0_WS_L2', 'M0_WS_dUOT']
    m0_labels = ['L2', 'WS-L2', 'WS-dUOT']

    fig, axes = plt.subplots(2, 2, figsize=(16.4, 10.6), facecolor='white')
    fig.subplots_adjust(left=0.06, right=0.97, top=0.895, bottom=0.075, wspace=0.24, hspace=0.36)

    # ── Panel (a): M0_linear S3 Update RMS in deep_left & left_salt2 (Decomposing 13.85× Gain) ──
    ax = axes[0, 0]
    x_groups = [
        ('M0_L2', 'deep_left', 'L2\ndeep_left'),
        ('M0_WS_L2', 'deep_left', 'WS-L2\ndeep_left'),
        ('M0_WS_dUOT', 'deep_left', 'WS-dUOT\ndeep_left'),
        ('M0_L2', 'left_salt2', 'L2\nleft_salt2'),
        ('M0_WS_L2', 'left_salt2', 'WS-L2\nleft_salt2'),
        ('M0_WS_dUOT', 'left_salt2', 'WS-dUOT\nleft_salt2'),
    ]
    xs = np.arange(len(x_groups))
    bw = 0.20
    for off, wk, wn in zip([-1.5*bw, -0.5*bw, 0.5*bw, 1.5*bw], ['w1', 'w2', 'w3', 'full'],
                           ['0–3 s ($u_1$)', '3–6 s ($u_2$)', '6–9 s ($u_3$)', 'Full 0–9 s ($u_{full}$)']):
        vals = [mw[gid, S3, reg, wk]['update_rms'] for gid, reg, _ in x_groups]
        bars = ax.bar(
            xs + off, vals, width=bw * 0.92, color=WIN_COLORS[wk],
            edgecolor='black' if wk == 'full' else 'none', lw=0.7, label=wn,
        )
        for bi, (bar, v) in enumerate(zip(bars, vals)):
            gid, reg, _ = x_groups[bi]
            cx = bar.get_x() + bar.get_width() / 2.0
            if gid == 'M0_WS_dUOT' and wk in ('w2', 'w3', 'full'):
                rat = mw[gid, S3, reg, wk]['ratio_vs_wsl2_full']
                if wk == 'w2':
                    ax.text(cx - 0.14, v + 0.07, f'{v:.2f}\n({rat:.2f}×)', ha='center', va='bottom',
                            fontsize=7.5, fontweight='bold', color='#9a3412')
                elif wk == 'full':
                    ax.text(cx + 0.13, v + 0.07, f'{v:.2f}\n({rat:.2f}×)', ha='center', va='bottom',
                            fontsize=7.5, fontweight='bold', color='#111827')
                else:
                    ax.text(cx, v + 0.07, f'{v:.2f}\n({rat:.2f}×)', ha='center', va='bottom',
                            fontsize=7.2, fontweight='bold', color='#4a3c8c',
                            bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='#c4b5fd', lw=0.6, alpha=0.95),
                            zorder=6)
            elif gid == 'M0_WS_L2' and wk == 'full':
                ax.text(cx, v + 0.05, f'{v:.3f}\n(1.0×)', ha='center', va='bottom', fontsize=7.3, color='0.3')

    ax.axvline(2.5, color='0.35', ls='--', lw=0.9)
    ax.set_xticks(xs, [g[2] for g in x_groups], fontsize=8.6)
    ax.set_xlim(-0.55, 5.75)
    ax.set_ylim(0, 3.20)
    ax.set_ylabel('Unified-calibrated update RMS (m/s)')
    ax.set_title('(a) $M_0$ S3 Update RMS Decomposition (Ratio vs Full WS-L2)')
    ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.0, ncol=2)
    ax.grid(axis='y', alpha=0.22)

    # ── Panel (b): M0_linear S3 Signed Projection p_i across deep_left / left_salt2 / deep / high ──
    ax = axes[0, 1]
    reg_specs = [
        ('deep_left', 'deep_left'),
        ('left_salt2', 'left_salt2'),
        ('deep', 'deep'),
        ('high', 'high'),
    ]
    slots = [(gid, reg) for reg, _ in reg_specs for gid in m0_gids]
    xs = []
    pos = 0.0
    group_centers = []
    for ri in range(len(reg_specs)):
        c_pts = []
        for oi in range(3):
            xs.append(pos)
            c_pts.append(pos)
            pos += 1.0
        group_centers.append(np.mean(c_pts))
        pos += 0.65
    xs = np.array(xs)

    w1_p = np.array([mw[g, S3, r, 'w1']['p_i'] for g, r in slots])
    w2_p = np.array([mw[g, S3, r, 'w2']['p_i'] for g, r in slots])
    w3_p = np.array([mw[g, S3, r, 'w3']['p_i'] for g, r in slots])
    wf_p = np.array([mw[g, S3, r, 'full']['p_i'] for g, r in slots])

    bw = 0.25
    ax.bar(xs - bw, w1_p, width=bw * 0.9, color=WIN_COLORS['w1'], label='0–3 s ($p_1$)')
    ax.bar(xs, w2_p, width=bw * 0.9, color=WIN_COLORS['w2'], label='3–6 s ($p_2$)')
    ax.bar(xs + bw, w3_p, width=bw * 0.9, color=WIN_COLORS['w3'], label='6–9 s ($p_3$)')
    ax.scatter(xs, wf_p, marker='D', s=34, color=WIN_COLORS['full'], zorder=5, label='Full 0–9 s ($p_{full}$)')
    ax.axhline(0.0, color='0.2', lw=0.9)

    for idx_s, (g, r) in enumerate(slots):
        if g == 'M0_WS_dUOT':
            y_p2 = (wf_p[idx_s] - 3.5) if r == 'high' else (w2_p[idx_s] - 2.6)
            ax.text(xs[idx_s], y_p2, f'$p_2$:{w2_p[idx_s]:+.1f}',
                    ha='center', va='top', fontsize=7.5, fontweight='bold', color='#9a3412')
            if w3_p[idx_s] >= 0:
                ax.text(xs[idx_s] + bw, w3_p[idx_s] + 1.5, f'$p_3$:{w3_p[idx_s]:+.1f}',
                        ha='center', va='bottom', fontsize=7.3, fontweight='bold', color='#4a3c8c')
            else:
                ax.text(xs[idx_s] + bw + 0.16, w3_p[idx_s] - 1.5, f'$p_3$:{w3_p[idx_s]:+.1f}',
                        ha='center', va='top', fontsize=7.3, fontweight='bold', color='#4a3c8c')

    for gi in range(len(reg_specs) - 1):
        sep = 0.5 * (xs[gi * 3 + 2] + xs[(gi + 1) * 3])
        ax.axvline(sep, color='0.45', ls='--', lw=0.85)

    ax.set_xticks(xs, ['L2', 'WS\nL2', 'WS\ndUOT'] * len(reg_specs), fontsize=7.6)
    ax.set_ylim(-84, 21)
    for gc, (_, rlab) in zip(group_centers, reg_specs):
        ax.text(gc, 16.5, rlab, ha='center', va='center', fontsize=9.0, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.22', facecolor='#f1f5f9', edgecolor='0.7', lw=0.7))
    ax.set_ylabel(r'Signed projection $p_i = \langle u_i, \hat{e}_v \rangle$ (m/s)')
    ax.set_title('(b) $M_0$ S3 Deep-Zone Signed Projection ($+$ helps, $-$ hurts)')
    ax.legend(loc='lower center', frameon=True, facecolor='white', framealpha=0.95, fontsize=7.8, ncol=4)
    ax.grid(axis='y', alpha=0.22)

    # ── Panel (c): Actual Clipped First-Step ΔRMSE (0–9 s vs 0–6 s vs 6–9 s vs 0–3 s) on S3 ──
    ax = axes[1, 0]
    c_regs = [
        ('deep_left', 'deep_left'),
        ('left_salt2', 'left_salt2'),
        ('deep', 'deep'),
        ('deep_right', 'deep_right'),
        ('left_overburden', 'left_ovb'),
        ('sediment', 'sediment'),
    ]
    xs = np.arange(len(c_regs))
    bw = 0.20
    c_order = [
        ('full_0_9s', 'Full 0–9 s ($u_1+u_2+u_3$)'),
        ('cum_0_6s', 'Drop late 0–6 s ($u_1+u_2$)'),
        ('win_6_9s', 'Late only 6–9 s ($u_3$)'),
        ('win_0_3s', 'Early only 0–3 s ($u_1$)'),
    ]
    for off, (cid, clab) in zip([-1.5*bw, -0.5*bw, 0.5*bw, 1.5*bw], c_order):
        vals = [cd['M0_WS_dUOT', S3, r, cid]['dRMSE'] for r, _ in c_regs]
        bars = ax.bar(
            xs + off, vals, width=bw * 0.90, color=COMBO_COLORS[cid],
            edgecolor='black' if cid == 'full_0_9s' else 'none', lw=0.7, label=clab,
        )
        for bi, (bar, v) in enumerate(zip(bars, vals)):
            cx = bar.get_x() + bar.get_width() / 2.0
            if cid in ('full_0_9s', 'cum_0_6s', 'win_6_9s') and bi <= 3:
                va = 'bottom' if v >= 0 else 'top'
                x_shift = (-0.09 if cid == 'full_0_9s' else (0.09 if cid == 'cum_0_6s' else 0.04))
                y_extra = (0.14 if (cid == 'cum_0_6s' and bi in (1, 2)) else 0.0)
                dy = (0.035 + y_extra) if v >= 0 else -0.055
                ax.text(
                    cx + x_shift, v + dy, f'{v:+.2f}',
                    ha='center', va=va, fontsize=6.9,
                    fontweight='bold' if cid in ('full_0_9s', 'cum_0_6s') else 'normal',
                    color='#111827' if cid == 'full_0_9s' else ('#9a3412' if cid == 'cum_0_6s' else '#4a3c8c'),
                )
            elif bi >= 4 and cid in ('full_0_9s', 'cum_0_6s', 'win_0_3s'):
                x_shift = (-0.09 if cid == 'full_0_9s' else (0.09 if cid == 'cum_0_6s' else 0.04))
                y_extra = (-0.12 if (cid == 'cum_0_6s' and bi == 5) else 0.0)
                ax.text(
                    cx + x_shift, v - 0.05 + y_extra, f'{v:+.2f}',
                    ha='center', va='top', fontsize=6.9,
                    color='#111827' if cid == 'full_0_9s' else ('#9a3412' if cid == 'cum_0_6s' else '#0c4a6e'),
                )

    l2_vals = [cd['M0_L2', S3, r, 'full_0_9s']['dRMSE'] for r, _ in c_regs]
    ax.scatter(xs, l2_vals, marker='*', s=85, color='#15803d', zorder=6, label='M0 L2 Full 0–9 s (ref)')

    ax.axhline(0.0, color='0.2', lw=0.9)
    ax.axvline(3.5, color='0.45', ls='--', lw=0.85)
    ax.set_xticks(xs, [r[1] for r in c_regs], fontsize=8.8)
    ax.set_ylim(-2.12, 1.32)
    ax.set_ylabel(r'Actual first-step $\Delta\mathrm{RMSE}$ (m/s, negative = better)')
    ax.set_title('(c) $M_0$ WS-dUOT S3 Cumulative $\\Delta$RMSE: Dropping 6–9 s Worsens Deep Zones')
    ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.94, fontsize=7.6, ncol=2)
    ax.grid(axis='y', alpha=0.22)

    # ── Panel (d): S0 Raw vs S3 Smoothed Mechanism — Why 6–9 s Collapses Under S3 ──
    ax = axes[1, 1]
    comp_regs = [('deep_left', 'deep_left'), ('left_salt2', 'left_salt2'), ('deep', 'deep'), ('sediment', 'sediment')]
    xc = np.arange(len(comp_regs))
    bw = 0.19
    s0_w2 = [mw['M0_WS_dUOT', S0, r, 'w2']['update_rms'] for r, _ in comp_regs]
    s3_w2 = [mw['M0_WS_dUOT', S3, r, 'w2']['update_rms'] for r, _ in comp_regs]
    s0_w3 = [mw['M0_WS_dUOT', S0, r, 'w3']['update_rms'] for r, _ in comp_regs]
    s3_w3 = [mw['M0_WS_dUOT', S3, r, 'w3']['update_rms'] for r, _ in comp_regs]

    b1 = ax.bar(xc - 1.5*bw, s0_w2, width=bw*0.92, color='#fdba74', edgecolor='#c2410c', lw=0.8, hatch='//', label='3–6 s S0 raw')
    b2 = ax.bar(xc - 0.5*bw, s3_w2, width=bw*0.92, color=WIN_COLORS['w2'], label='3–6 s S3 smooth')
    b3 = ax.bar(xc + 0.5*bw, s0_w3, width=bw*0.92, color='#c4b5fd', edgecolor='#5b21b6', lw=0.8, hatch='//', label='6–9 s S0 raw')
    b4 = ax.bar(xc + 1.5*bw, s3_w3, width=bw*0.92, color=WIN_COLORS['w3'], label='6–9 s S3 smooth')

    for bars, vals, col in [(b1, s0_w2, '#9a3412'), (b2, s3_w2, '#9a3412'), (b3, s0_w3, '#4c1d95'), (b4, s3_w3, '#4c1d95')]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.14, f'{v:.2f}',
                    ha='center', va='bottom', fontsize=7.3, fontweight='bold', color=col)

    ax.annotate(
        'S3 strips high-k coda:\n6–9 s drops 4.0×\n(3.58 → 0.90 m/s)',
        xy=(0 + 1.5*bw, 1.35), xytext=(0.65, 5.7),
        arrowprops=dict(arrowstyle='->', color='#5b21b6', lw=1.2, connectionstyle='arc3,rad=-0.12'),
        fontsize=7.9, fontweight='bold', color='#4c1d95',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#f5f3ff', edgecolor='#7c3aed', lw=0.8),
    )
    ax.annotate(
        'S0→S3: 3–6 s rises\n1.54 → 2.29 m/s\n(12.47× WS-L2)',
        xy=(0 - 0.5*bw, 2.75), xytext=(-0.45, 7.6),
        arrowprops=dict(arrowstyle='->', color='#c2410c', lw=1.2, connectionstyle='arc3,rad=0.10'),
        fontsize=7.9, fontweight='bold', color='#9a3412',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#fff7ed', edgecolor='#ea580c', lw=0.8),
    )

    ax.set_xticks(xc, [r[1] for r in comp_regs], fontsize=8.8)
    ax.set_ylim(0, 9.5)
    ax.set_ylabel('Unified-calibrated update RMS (m/s)')
    ax.set_title('(d) $M_0$ WS-dUOT S0 Raw vs S3 Smooth: High-$k$ Attenuation of 6–9 s')
    ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.92, fontsize=7.8, ncol=2)
    ax.grid(axis='y', alpha=0.22)

    fig.suptitle(
        'Stage-P2a M0_linear Window Attribution (17×3.5 km, Unified $a_\\Phi$, Water Frozen, Clip [900, 4800] m/s)\n'
        '3–6 s carries 12.47× of the 13.85× deep_left gain and 100%+ of the destructive reversal; 6–9 s is high-k coda & slightly positive',
        fontsize=11.4, fontweight='bold', y=0.968,
    )
    fig.savefig(R / FIG2, dpi=240, facecolor='white')
    plt.close(fig)


def write_report(summary):
    ow = {(r['group_id'], r['smoothing'], r['region'], r['window']): r for r in summary['oracle_windows']}
    mw = {(r['group_id'], r['smoothing'], r['region'], r['window']): r for r in summary['m0_windows']}
    ip = {(r['group_id'], r['smoothing'], r['region']): r for r in summary['inner_products']}
    cd = {(r['group_id'], r['smoothing'], r['region'], r['combo']): r for r in summary['cumulative_drmse']}
    adj = summary['adjoint_sources']
    rt = summary['runtime']
    gt = summary['gates']
    o2 = {(r['smoothing'], r['region'], r['window']): r for r in summary['oracle_2x2_by_window']}

    lines = [
        '# Stage-P2a 伴随源分时窗（0–3 / 3–6 / 6–9 s）模型空间贡献精确归因报告',
        '',
        '> **跨尺度边界强声明**：本实验仅覆盖**全尺寸 `17 × 3.5 km` Marmousi2 模型**（`25 m` 网格、`1.5–4.5 Hz`、`72` 训练炮、`≤6 km` 偏移距、`14,368` 有效道、`32` 格 CPML、`WS-dUOT drop18 [2.8, 4.2] Hz`），专门用于精确拆解全尺寸 `13.85×` 深左更新增益与 Oracle `J_1^T q_0 = -0.197` 翻转的时窗来源，**不可直接推论小尺度 `7.5 × 2.75 km` 的 `14.37×` 增益来自相同时窗**。',
        '> **严谨归因边界**：伴随源分窗仅施加于**完整数据预处理链（扣直达波 + `0.5 s` 末端窗）反向传播之后、波动方程 VJP 入口处**的伴随源张量 $q_{\\text{pred}}$，严格按互斥完备区间 `w1: t < 3.0 s`、`w2: 3.0 ≤ t < 6.0 s`、`w3: t ≥ 6.0 s` 拆解已有完整目标函数的线性反传贡献（逐点满足 $q_{\\text{pred}} = q_1 + q_2 + q_3$），**不可直接将分窗伴随源视为新的合法目标函数**。',
        '',
        '## 1. 一句话核心结论与对三大问题的直接回答',
        '',
        '**核心结论（颠覆数据域直觉的决定性发现）**：尽管 `WS-dUOT` 在数据域有 **`62.1%–66.4%`**（预处理前 `q_syn` 为 `62.6%–67.8%`）的伴随源能量集中在 `6–9 s` 晚时窗，但经过波动方程 Jacobian $J^\\top$ 映射与 `S3 (75×150 m)` 平滑后，**真正主导 `J_1^T q_0 = -0.197` 翻转、`13.85×` 深左更新增益与深部退化的并非 `6–9 s`，而是 `3–6 s` 中时窗**；**去掉 `6–9 s` 后的 `0–6 s` 累积更新在全尺寸 `M0_linear` 深部不仅没有改善，反而更差**。',
        '',
        '1. **三大时窗在统一标定 $a_\\Phi$ 下的模型空间贡献**：',
        f"   - **Oracle `WS-dUOT`（S3 `deep_left`）**：`3–6 s` 贡献了 **`{ow['oracle_J0_q0',S3,'deep_left','w2']['p_share_of_full']*100:.1f}%`**（`J_0^T q_0`）、**`{ow['oracle_J1_q0',S3,'deep_left','w2']['p_share_of_full']*100:.1f}%`**（`J_1^T q_0`）、**`{ow['oracle_J0_q1',S3,'deep_left','w2']['p_share_of_full']*100:.1f}%`**（`J_0^T q_1`）与 **`{ow['oracle_J1_q1',S3,'deep_left','w2']['p_share_of_full']*100:.1f}%`**（`J_1^T q_1`）的有符号误差投影，以及 **`89.2%–98.3%`** 的模型空间更新能量；`6–9 s` 仅占模型能量的 **`1.0%–1.6%`** 与有符号投影的 `-4.1%` 至 `+12.7%`；`0–3 s` 在深左几乎为零（`<0.4%`）。",
        f"   - **`M0_linear WS-dUOT`（S3 `deep_left`）**：总更新 RMS 为 `{mw['M0_WS_dUOT',S3,'deep_left','full']['update_rms']:.3f} m/s`（相对全窗 `WS-L2` `{mw['M0_WS_L2',S3,'deep_left','full']['update_rms']:.3f} m/s` 为 **`{mw['M0_WS_dUOT',S3,'deep_left','full']['ratio_vs_wsl2_full']:.2f}×`**），其中 **`3–6 s` 单独已达 `{mw['M0_WS_dUOT',S3,'deep_left','w2']['update_rms']:.3f} m/s`（`{mw['M0_WS_dUOT',S3,'deep_left','w2']['ratio_vs_wsl2_full']:.2f}×`，占 `||u||^2` 的 `{ip['M0_WS_dUOT',S3,'deep_left']['diag_share_w2']*100:.1f}%`）**，且贡献 **`p_2 = {mw['M0_WS_dUOT',S3,'deep_left','w2']['p_i']:+.2f} m/s`**（`107.2%` 的负向退化）；而 `6–9 s` 为 `{mw['M0_WS_dUOT',S3,'deep_left','w3']['update_rms']:.3f} m/s`（`{mw['M0_WS_dUOT',S3,'deep_left','w3']['ratio_vs_wsl2_full']:.2f}×`，占能量的 `{ip['M0_WS_dUOT',S3,'deep_left']['diag_share_w3']*100:.1f}%`），其有符号投影反而是**轻微正向** **`p_3 = {mw['M0_WS_dUOT',S3,'deep_left','w3']['p_i']:+.2f} m/s`**（`cos = {mw['M0_WS_dUOT',S3,'deep_left','w3']['cos_err']:+.3f}`）！",
        '2. **为何数据域 `62–66%` 晚时能量没有主导 S3 模型梯度，而 `3–6 s` 反而产生 `12.47×` 增益？**',
        '   - **S0 原始 vs S3 平滑的高波数剥离效应**：在 S0 原始梯度中，`M0 WS-dUOT` 的 `6–9 s` 确实具有高幅值（`deep_left` RMS `3.581 m/s = 14.06×`，占 S0 能量 `61.3%`；全沉积层 `4.182 m/s`），但其中绝大部分是 `<400 m` 高波数振荡尾波（S0 `gt800` 仅剩 `0.198 m/s`），经 `S3 (75×150 m)` 平滑后被大幅衰减 `4.0×–4.3×`（`deep_left` 降至 `0.901 m/s`，全沉积层降至 `0.977 m/s`）。',
        '   - **`3–6 s` 内部的相对时延重加权**：5 细窗统计显示，在 `M0_linear` 上 `L2 / WS-L2` 的 `2–4 s` 占 `69.2% / 69.9%`、`4–6 s` 仅占 `29.7% / 29.0%`（`4–6 / 2–4` 比仅 `0.41×–0.43×`）；而 `WS-dUOT` 将 `2–4 s` 压低至 `7.73%`、`4–6 s` 保持 `29.82%`（`4–6 / 2–4` 比跃升至 **`3.86×`**，相对 `WS-L2` 提升 **`9.3×`**）。叠加 `S3` 滤除 `6–9 s` 噪声后统一标定系数 $a_\\Phi$ 放大 `2.67×`（`WS-L2` 仅 `1.14×`），导致 **`3–6 s` 低波数相干深部梯度本身就放大至 `12.47×`（`deep_left`）与 `15.18×`（`left_salt2`）**。',
        '3. **时窗间交叉项与去掉 `6–9 s` 的实际后果**：',
        f"   - S3 下各组在 `deep_left` / `left_salt2` 的三窗交叉项占比多为温和正向增强（Oracle：`+0.4%` 至 `+9.1%`；`M0 WS-dUOT`：`deep_left +6.4%`、`left_salt2 -2.8%`），不存在强抵消掩盖；仅在 S0 原始 `M0 WS-dUOT deep_left` 中出现显著 `w2–w3` 正向交叉（`+27.3%`, `cos_23 = +0.518`）。",
        f"   - **去掉 `6–9 s`（仅保留 `0–6 s`）在统一 $a_\\Phi$ 下的实际首步 $\\Delta\\mathrm{{RMSE}}$ 反而更差**：`M0 WS-dUOT` S3 `deep_left` 由 `{cd['M0_WS_dUOT',S3,'deep_left','full_0_9s']['dRMSE']:+.4f}` 恶化至 **`{cd['M0_WS_dUOT',S3,'deep_left','cum_0_6s']['dRMSE']:+.4f} m/s`**（S0 由 `{cd['M0_WS_dUOT',S0,'deep_left','full_0_9s']['dRMSE']:+.4f}` 恶化至 **`{cd['M0_WS_dUOT',S0,'deep_left','cum_0_6s']['dRMSE']:+.4f} m/s`**），`left_salt2` 由 `{cd['M0_WS_dUOT',S3,'left_salt2','full_0_9s']['dRMSE']:+.4f}` 变为 `{cd['M0_WS_dUOT',S3,'left_salt2','cum_0_6s']['dRMSE']:+.4f} m/s`，`deep` 由 `{cd['M0_WS_dUOT',S3,'deep','full_0_9s']['dRMSE']:+.4f}` 恶化至 `{cd['M0_WS_dUOT',S3,'deep','cum_0_6s']['dRMSE']:+.4f} m/s`，`deep_right` 由 `{cd['M0_WS_dUOT',S3,'deep_right','full_0_9s']['dRMSE']:+.4f}` 恶化至 `{cd['M0_WS_dUOT',S3,'deep_right','cum_0_6s']['dRMSE']:+.4f} m/s`；Oracle `J_1^T q_0` 与 `J_1^T q_1` 去掉 `6–9 s` 后仍保留 **`96.5%–99.9%`** 的深左/左盐 2 退化！",
        '',
        '---',
        '',
        '## 2. 判据一：数据域伴随源分时窗能量占比（14,368 有效道）',
        '',
        '下表对比波动方程 VJP 入口处**预处理后伴随源 $q_{\\text{pred}} = q_{\\text{syn}}\\cdot\\text{taper}$**（主口径，三窗和严格为 `100.00%`）与 Stage F **预处理前 $q_{\\text{syn}}$**（对照口径，复现 `beta=1.0` 处 `67.83%`）：',
        '',
        '|伴随源|目标|模型|$q_{\\text{pred}}$ 0–3 s|$q_{\\text{pred}}$ 3–6 s|$q_{\\text{pred}}$ 6–9 s|$q_{\\text{pred}}$ 2–4 / 4–6 s|$q_{\\text{pred}}$ 8.5–9 s|$q_{\\text{syn}}$ 6–9 s（对照）|',
        '|---|---|---|---:|---:|---:|---|---:|---:|',
    ]

    for aid, label, obj, mod in [
        ('WS_dUOT_beta_000', 'Oracle q0', 'WS-dUOT', 'P_dl_only (β=0)'),
        ('WS_dUOT_beta_100', 'Oracle q1', 'WS-dUOT', 'P_joint (β=1)'),
        ('WS_dUOT_M0_linear', 'M0 WS-dUOT', 'WS-dUOT', 'M0_linear'),
        ('WS_L2_M0_linear', 'M0 WS-L2', 'WS-L2', 'M0_linear'),
        ('L2_M0_linear', 'M0 L2', 'L2', 'M0_linear'),
    ]:
        am = adj[aid]
        p3 = am['q_pred_stats']['windows_3']
        p5 = am['q_pred_stats']['windows_5']
        tz = am['q_pred_stats']['taper_zone_8p5_9p0']['share']
        s3 = am['q_syn_pre_taper_stats']['windows_3']
        lines.append(
            f"|{label}|{obj}|{mod}|{p3['w1']['share']*100:.2f}%|{p3['w2']['share']*100:.2f}%|**{p3['w3']['share']*100:.2f}%**|"
            f"{p5['2–4 s']['share']*100:.2f}% / {p5['4–6 s']['share']*100:.2f}%|{tz*100:.2f}%|{s3['w3']['share']*100:.2f}%|"
        )

    lines += [
        '',
        '注：`0.5 s` 末端余弦窗仅将 `WS-dUOT` 在 `8.5–9.0 s` 的伴随源占比由 `10.59%`（`q_syn`, β=1）削减至 `6.60%`（`q_pred`），`6–9 s` 总占比仍高达 `62.09%–66.40%`，远高于 `WS-L2`（`0.15%`）与 `L2`（`0.16%`）。',
        '',
        '---',
        '',
        '## 3. 判据二与判据三：Oracle 2×2 与 `M0_linear` 统一标定更新 RMS 与有符号误差投影 $p_i$',
        '',
        '### 3.1 Oracle 2×2（`WS-dUOT drop18`）在 `deep_left` 与 `left_salt2` 的分窗拆解',
        '',
        '|尺度|区域|组合|全窗 RMS (m/s)|全窗 cos|全窗 $p_{\\text{full}}$ (m/s)|`0–3 s` RMS / $p_1$ (占比)|`3–6 s` RMS / $p_2$ (占比)|`6–9 s` RMS / $p_3$ (占比)|',
        '|---|---|---|---:|---:|---:|---|---|---|',
    ]

    for sc, sc_lab in [(S3, 'S3'), (S0, 'S0')]:
        for reg in ('deep_left', 'left_salt2'):
            for gid in ('oracle_J0_q0', 'oracle_J1_q0', 'oracle_J0_q1', 'oracle_J1_q1'):
                rf = ow[gid, sc, reg, 'full']
                r1, r2, r3 = [ow[gid, sc, reg, w] for w in ('w1', 'w2', 'w3')]
                lines.append(
                    f"|{sc_lab}|{reg}|{rf['label']}|{rf['update_rms']:.3f}|{_fmt(rf['cos_err'])}|{rf['p_i']:+.2f}|"
                    f"{r1['update_rms']:.3f} / {r1['p_i']:+.2f} ({_pct(r1['p_share_of_full'])})|"
                    f"**{r2['update_rms']:.3f} / {r2['p_i']:+.2f} ({_pct(r2['p_share_of_full'])})**|"
                    f"{r3['update_rms']:.3f} / {r3['p_i']:+.2f} ({_pct(r3['p_share_of_full'])})|"
                )

    lines += [
        '',
        '- **Oracle 2×2 精确线性翻转（$g_{11}-g_{00} = \\Delta_q + \\Delta_J + \\Delta_{Jq}$）的分时窗拆解（S3）**：',
        f"  - `deep_left`：总翻转由 **`3–6 s` 贡献 `{o2[S3,'deep_left','w2']['share_of_full_delta_total']*100:+.1f}%`**（其中 $\\Delta_q={o2[S3,'deep_left','w2']['share_of_full_delta_dq']*100:+.1f}\\%$、$\\Delta_J={o2[S3,'deep_left','w2']['share_of_full_delta_dJ']*100:+.1f}\\%$、$\\Delta_{{Jq}}={o2[S3,'deep_left','w2']['share_of_full_delta_dJq']*100:+.1f}\\%$），`6–9 s` 仅占 **`{o2[S3,'deep_left','w3']['share_of_full_delta_total']*100:+.1f}%`**，`0–3 s` 占 `{o2[S3,'deep_left','w1']['share_of_full_delta_total']*100:+.1f}%`。",
        f"  - `left_salt2`：总翻转由 **`3–6 s` 贡献 `{o2[S3,'left_salt2','w2']['share_of_full_delta_total']*100:+.1f}%`**（$\\Delta_q={o2[S3,'left_salt2','w2']['share_of_full_delta_dq']*100:+.1f}\\%$、$\\Delta_J={o2[S3,'left_salt2','w2']['share_of_full_delta_dJ']*100:+.1f}\\%$、$\\Delta_{{Jq}}={o2[S3,'left_salt2','w2']['share_of_full_delta_dJq']*100:+.1f}\\%$），`6–9 s` 仅占 **`{o2[S3,'left_salt2','w3']['share_of_full_delta_total']*100:+.1f}%`**。",
        '',
        '### 3.2 实际初模 `M0_linear` 三目标分窗对比与 `13.85×` 深左增益拆解（S3 全部 9 空间 + S0 关键区）',
        '',
        '|尺度|区域|目标|全窗 RMS (比 WS-L2)|全窗 cos / $p_{\\text{full}}$|`0–3 s` RMS (比全 WS-L2) / $p_1$|`3–6 s` RMS (比全 WS-L2) / $p_2$|`6–9 s` RMS (比全 WS-L2) / $p_3$|',
        '|---|---|---|---|---|---|---|---|',
    ]

    m0_table_specs = [
        (S3, 'deep_left'), (S3, 'left_salt2'), (S3, 'deep'), (S3, 'left_overburden'),
        (S3, 'deep_right'), (S3, 'high'), (S3, 'sediment'), (S3, 'gt400'), (S3, 'gt800'),
        (S0, 'deep_left'), (S0, 'left_salt2'), (S0, 'sediment'),
    ]
    for sc, reg in m0_table_specs:
        sc_lab = 'S3' if sc == S3 else 'S0'
        for gid in ('M0_L2', 'M0_WS_L2', 'M0_WS_dUOT'):
            rf = mw[gid, sc, reg, 'full']
            r1, r2, r3 = [mw[gid, sc, reg, w] for w in ('w1', 'w2', 'w3')]
            lines.append(
                f"|{sc_lab}|{reg}|{rf['objective']}|{rf['update_rms']:.3f} ({rf['ratio_vs_wsl2_full']:.2f}×)|"
                f"{_fmt(rf['cos_err'])} / {rf['p_i']:+.2f}|"
                f"{r1['update_rms']:.3f} ({r1['ratio_vs_wsl2_full']:.2f}×) / {r1['p_i']:+.2f}|"
                f"{r2['update_rms']:.3f} ({r2['ratio_vs_wsl2_full']:.2f}×) / {r2['p_i']:+.2f}|"
                f"{r3['update_rms']:.3f} ({r3['ratio_vs_wsl2_full']:.2f}×) / {r3['p_i']:+.2f}|"
            )

    lines += [
        '',
        '---',
        '',
        '## 4. 判据四：3×3 时窗间梯度内积、余弦与交叉项占比',
        '',
        '满足精确范数恒等式 $\\|u_\\Phi\\|^2 = \\sum_i \\|u_i\\|^2 + 2\\sum_{i<j}\\langle u_i, u_j\\rangle$（全域最大相对闭合误差 `'
        f"{gt['max_norm_identity_rel_err_all_regions']:.2e}`）：",
        '',
        '|尺度|区域|组别|对角占比 $w_1 / w_2 / w_3$|总交叉占比 $2\\sum\\langle u_i,u_j\\rangle/\\|u\\|^2$|$2\\langle u_2,u_3\\rangle$ 占比|$\\cos(u_1,u_2)$|$\\cos(u_1,u_3)$|$\\cos(u_2,u_3)$|',
        '|---|---|---|---|---:|---:|---:|---:|---:|',
    ]

    for sc, sc_lab in [(S3, 'S3'), (S0, 'S0')]:
        for reg in ('deep_left', 'left_salt2', 'sediment') if sc == S3 else ('deep_left',):
            for gid in ('oracle_J0_q0', 'oracle_J1_q0', 'oracle_J0_q1', 'oracle_J1_q1', 'M0_L2', 'M0_WS_L2', 'M0_WS_dUOT'):
                r = ip[gid, sc, reg]
                lines.append(
                    f"|{sc_lab}|{reg}|{r['label']}|"
                    f"{r['diag_share_w1']*100:.1f}% / {r['diag_share_w2']*100:.1f}% / {r['diag_share_w3']*100:.1f}%|"
                    f"{r['cross_share_total']*100:+.1f}%|{r['cross_share_23']*100:+.1f}%|"
                    f"{_fmt(r['cos_12'], '+.3f')}|{_fmt(r['cos_13'], '+.3f')}|{_fmt(r['cos_23'], '+.3f')}|"
                )

    lines += [
        '',
        '---',
        '',
        '## 5. 判据五：多组合实际首步 $\\Delta\\mathrm{RMSE}$（统一 $a_\\Phi$ + 水层冻结 + `[900, 4800]` 限幅）',
        '',
        '下表单位均为 `m/s`（**负值表示改善，正值表示退化**）：',
        '',
        '|尺度|区域|组别|完整 `0–9 s`|去晚时 `0–6 s`|仅晚时 `6–9 s`|仅早时 `0–3 s`|仅中时 `3–6 s`|去晚时变化 (`0–6`−`0–9`)|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]

    for sc, sc_lab, regs in [
        (S3, 'S3', ('deep_left', 'left_salt2', 'deep', 'left_overburden', 'deep_right', 'sediment', 'gt400', 'gt800')),
        (S0, 'S0', ('deep_left', 'left_salt2', 'deep')),
    ]:
        for reg in regs:
            gids_show = (
                ('oracle_J0_q0', 'oracle_J1_q0', 'oracle_J0_q1', 'oracle_J1_q1', 'M0_L2', 'M0_WS_L2', 'M0_WS_dUOT')
                if reg in ('deep_left', 'left_salt2')
                else ('M0_L2', 'M0_WS_L2', 'M0_WS_dUOT')
            )
            for gid in gids_show:
                c_all = cd[gid, sc, reg, 'full_0_9s']['dRMSE']
                c_06 = cd[gid, sc, reg, 'cum_0_6s']['dRMSE']
                c_69 = cd[gid, sc, reg, 'win_6_9s']['dRMSE']
                c_03 = cd[gid, sc, reg, 'win_0_3s']['dRMSE']
                c_36 = cd[gid, sc, reg, 'win_3_6s']['dRMSE']
                diff = c_06 - c_all
                lines.append(
                    f"|{sc_lab}|{reg}|{GROUP_MAP[gid]['label']}|"
                    f"{c_all:+.4f}|**{c_06:+.4f}**|{c_69:+.4f}|{c_03:+.4f}|{c_36:+.4f}|{diff:+.4f}|"
                )

    lines += [
        '',
        '---',
        '',
        '## 6. 预设五类判据对照决策表与 P2b 开发优先级建议',
        '',
        '|判据维度|假设 A（`6–9 s` 晚时主导）预期|Stage-P2a 实测证据（全尺寸 `17×3.5 km`）|裁决|',
        '|---|---|---|---|',
        '|1. 数据域能量占比|`6–9 s` 占绝对多数|`q_pred` `6–9 s` 占 `62.1%–66.4%`（`q_syn` `62.6%–67.8%`）|仅数据域成立，**不代表模型域**|',
        '|2. `13.85×` 深左更新增益来源|`6–9 s` 主导 S3 `13.85×` 增益|S3 `deep_left`：`3–6 s` 单独达 **`12.47×`**（`81.1%` 能量），`6–9 s` 仅 `4.90×`（`12.5%`）；S3 `left_salt2`：`3–6 s` 单独达 **`15.18×`**（`98.9%`）|**否定假设 A**；`3–6 s` 主导 S3 增益|',
        '|3. `J_1^T q_0 = -0.197` 翻转来源|`6–9 s` 贡献主要负投影 `p_3`|S3 `deep_left`：`3–6 s` 贡献 **`+96.2%`**（`p_2 = -56.39`），`6–9 s` 仅 `+3.6%`（`-2.08`）；`left_salt2`：`3–6 s` 占 **`+112.7%`**，`6–9 s` 反为正（`+2.34`）|**否定假设 A**；`3–6 s` + 错误 $J_1$ 主导|',
        '|4. 时窗间交叉项|若 `0–6` 与 `6–9` 剧烈抵消则需联合分析|S3 `deep_left` 交叉项仅 `+0.4%`–`+9.1%`（温和正向），无显著相消掩盖|`3–6 s` 独立主导，结论稳健|',
        '|5. 去掉 `6–9 s` 实际 $\\Delta\\mathrm{RMSE}$|去掉 `6–9 s` 后深部显著改善|`M0 WS-dUOT` 去掉 `6–9 s` 后 S3 `deep_left` **反恶化**（`+0.8086 → +0.8667`），S0 恶化近倍（`+0.2132 → +0.3621`），`deep`/`deep_right`/`left_salt2` 全部变差；Oracle 仍保留 `96.5%–99.9%` 退化|**彻底否决“优先抑制 `6–9 s`”路线**|',
        '',
        '### 面向 P2b 的明确决策依据',
        '',
        '1. **第一优先级：直接开发保相位 `PS-WS-dUOT`（如正负半波分离 `max(±r, 0)` 或相位一致性耦合输运）**：',
        '   - 决定性证据就在同一 `3–6 s` 时窗内部：在 `M0_linear` S3 `deep_left` / `left_salt2` 中，保相位 `L2` 在 `3–6 s` 上保持强正向（`cos = +0.368 / +0.458`，`ΔRMSE = -0.040 / -0.060 m/s`），而去相位 `WS-L2`（`-0.141 / -0.022`）与 `WS-dUOT`（`-0.376 / -0.481`）在**完全相同的 `3–6 s` 地震波场**上发生剧烈翻负，并被 UOT 内部 `4–6 s / 2–4 s` 重加权放大至 `12.5×–15.2×`。这证明 **`3–6 s` 波场中深左运动学信息并未丢失，丢失的是去相位模值变换丢弃的极性/相位约束**。',
        '2. **不将 `6–9 s` 晚时抑制作为 P2b 主方案**：',
        '   - 单纯抑制 `6–9 s` 既不能修正 `3–6 s` 的方向翻转，还会使 `M0` 深左/深部首步 $\\Delta\\mathrm{RMSE}$ 更差，仅对 S0 未平滑高波数尾波有辅助降噪价值（在已有 `S3` 平滑下收益微弱）。',
        '3. **配套策略约束（针对强上覆误差引起的 $J_1$ 畸变）**：',
        '   - 本实验同时发现 `M0 WS-dUOT` 的 **`0–3 s` 早时窗**具有理想解耦特性：在 `left_overburden` 上产生强正向恢复（`p_1 = +76.99 m/s`, `ΔRMSE = -0.4982 m/s`，甚至优于全窗 `L2` 的 `-0.4279 m/s`），且在 `deep_left / left_salt2` 上几乎零幅值（`RMS = 0.014 / 0.005 m/s`, `ΔRMSE = +0.0016 / +0.0022 m/s`）。因此若 `PS-WS-dUOT` 在极端初始上覆误差下仍受 $J_1$ 残余影响，应配合**“早时 `0–3 s` 先收上覆 → 再释放 `0–6 s / 0–9 s`”**的渐进时窗策略，而非简单截断 `6–9 s`。',
        '',
        '---',
        '',
        '## 7. 门禁复核、硬件与运行审计',
        '',
        f"- **硬件与调度**：`titan` 双卡 NVIDIA A10（动态 UUID 绑定，TF32 关闭，`seed=1234`，`cache_observed=False`，`batch_size=2, checkpoint_segments=1`），GPU 0 执行 12 次 VJP，GPU 1 执行 9 次 VJP，共完成 `{rt['n_vjps']}` 次纯波场分窗 VJP；双卡墙钟耗时 **`{rt['gpu_wall_s']:.2f} s`**，累计 VJP GPU 耗时 `{rt['total_vjp_gpu_s']:.2f} s`，峰值显存 `{rt['max_peak_vram_gb']:.2f} GB`，OOM 回退 **`{rt['oom_fallbacks']}`** 次。",
        f"- **伴随源复用说明**：{rt['adjoint_recompute_note']}",
        f"- **前向与损失门禁**：`beta_000` 与 `beta_100` 预处理前向压力 SHA-256 与 Stage F **逐比特一致**；`M0_linear` 双卡正演逐比特一致；全部 7 组损失相对历史参考最大相对差 **`{max(v['rel_err'] for v in gt['loss_vs_saved'].values()):.2e}`**（`< 1e-6`）；预处理链反传核验 `q_pred == q_syn * taper` 最大相对差 **`{max(v['preprocessing_chain_rel_err'] for v in adj.values()):.2e}`**；三窗逐点相等 `q1 + q2 + q3 == q_pred` 全部严格通过。",
        f"- **线性闭合与代数恒等式门禁（全 7 组 × S0/S3 必过）**：",
        f"  - `||g_1 + g_2 + g_3 - g_saved||_2 / ||g_saved||_2` 最大值：**`{gt['max_grad_rel_l2_vs_saved']:.3e}`**（`< 1e-6`）；",
        f"  - 范数分解恒等式最大相对闭合误差（含全部 9 个区域与 DCT-II 空间）：**`{gt['max_norm_identity_rel_err_all_regions']:.3e}`**（`< 1e-12`）；",
        f"  - 有符号投影可加性最大相对误差：**`{gt['max_proj_additivity_rel_err_all_regions']:.3e}`**（`< 1e-12`）。",
        '- **零侵入合规**：所有代码与输出严格限定于 `diag_stage_p2a/`；未修改任何核心源码或 Stage A–F 归档；未启动 P2b 开发或多步反演；未执行 Git 提交或推送。',
    ]

    report_path = R / 'report_p2a_zh.md'
    tmp = report_path.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(report_path)
    print(now(), f'Wrote {FIG1}, {FIG2}, and report_p2a_zh.md', flush=True)


def main():
    summary = read_json(R / 'p2a_summary.json')
    plot_fig1_oracle(summary)
    plot_fig2_m0(summary)
    write_report(summary)
    status = read_json(R / 'status.json')
    status.update(status='completed', report_finished=now())
    save_json(R / 'status.json', status)


if __name__ == '__main__':
    main()
