"""Stage-P2a 确定性离线分析：校验全部线性闭合门禁并输出五类量化指标表与 p2a_summary.json。"""
import csv
from common_p2a import *


def write_csv(name, rows):
    path = R / name
    tmp = path.with_suffix('.csv.tmp')
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def extract_vec(arr, region, is_dct):
    """按空间掩码或正交 DCT-II 掩码提取一维 FP64 向量与规范化分母 sqrt(N)。"""
    if not is_dct:
        m = REG_FULL[region]
        v = arr[m].astype(np.float64)
        return v, math.sqrt(v.size), int(v.size)
    dm = LONG_FULL[region]
    spec = e.dct(arr)
    v = spec[dm].astype(np.float64)
    # 沿用 Stage C/E/F 口径：DCT 长波 RMS 与 ΔRMSE 均以全沉积层节点数开方归一，满足 Parseval 能量守恒
    return v, math.sqrt(spec.size), int(v.size)


def apply_clipped_step(v0, u_comb):
    """施加水层冻结与 [900, 4800] m/s 限幅，返回实际首步速度更新 dv。"""
    v_new = np.clip(v0 + u_comb, VP_BOUNDS[0], VP_BOUNDS[1])
    v_new[:WATER_FULL] = 1500.0
    dv = v_new - v0
    require(not dv[:WATER_FULL].any(), '水层出现非零更新')
    clip_frac = float(np.mean(((v0 + u_comb < VP_BOUNDS[0]) | (v0 + u_comb > VP_BOUNDS[1]))[SED_FULL]))
    return dv, clip_frac


def analyze():
    cfg = read_json(R / 'inputs.json')
    preflight, ref_grads = verify_preflight()

    # ── 1. 核验双卡前向正演指纹与 Stage F / 跨卡一致性 ──
    fwd0 = read_json(G / 'P2a_forward_gpu0.json')
    fwd1 = read_json(G / 'P2a_forward_gpu1.json')
    sf_sha = cfg['stage_f_forward_sha256']
    require(fwd0['syn_sha256']['beta_000'] == sf_sha['beta_000'], 'beta_000 前向指纹与 Stage F 不一致')
    require(fwd1['syn_sha256']['beta_100'] == sf_sha['beta_100'], 'beta_100 前向指纹与 Stage F 不一致')
    require(fwd0['pred_sha256']['M0_linear'] == fwd1['pred_sha256']['M0_linear'], 'GPU 0/1 M0_linear 原始前向指纹不一致')
    require(fwd0['syn_sha256']['M0_linear'] == fwd1['syn_sha256']['M0_linear'], 'GPU 0/1 M0_linear 预处理前向指纹不一致')

    # ── 2. 读取全部 5 份伴随源统计并校验损失与 Stage C/D/F 一致 < 1e-6 ──
    adj_ids = list(dict.fromkeys(g['adj_id'] for g in GROUPS))
    adj_stats = {}
    loss_gates = {}
    for adj_id in adj_ids:
        am = read_json(G / f'P2a_adjstats_{adj_id}.json')
        require(am['pointwise_split_exact'] and am['preprocessing_chain_rel_err'] < 1e-6, f'伴随源校验失败: {adj_id}')
        adj_stats[adj_id] = am

    for gspec in GROUPS:
        gid = gspec['group_id']
        ref_loss = cfg['ref_meta'][gid]['loss']
        got_loss = adj_stats[gspec['adj_id']]['loss']
        rel = abs(got_loss - ref_loss) / abs(ref_loss)
        require(rel < 1e-6, f'{gid} 损失相对历史参考偏差过大: {got_loss} vs {ref_loss} (rel={rel})')
        loss_gates[gid] = dict(got=got_loss, ref=ref_loss, rel_err=rel)

    # ── 3. 读取全部 21 份分窗原始梯度并验证全部线性闭合门禁 ──
    raw_win = {}      # (gid, wk) -> FP64 (141, 681)
    task_metas = {}   # key -> meta dict
    sm_win = {}       # (gid, scale, wk) -> FP64
    sm_full = {}      # (gid, scale) -> FP64 (精确三窗和 g1+g2+g3)
    sm_ref = {}       # (gid, scale) -> FP64 (历史已存全窗参考梯度)

    closure_gates = {}
    for gspec in GROUPS:
        gid = gspec['group_id']
        g_ref_raw = ref_grads[gid]
        g_sum_raw = np.zeros(TRUE_FULL.shape, dtype=np.float64)
        for wk in WINDOW_KEYS:
            key = task_key(gid, wk)
            meta = read_json(G / (key + '.json'))
            path = G / (key + '.npz')
            require(sha256(path) == meta['sha256'] and meta['valid_traces'] == 14368, f'缓存 SHA 或道数异常: {key}')
            with np.load(path) as ar:
                np.testing.assert_array_equal(ar['train_indices'], TRAIN_FULL)
                arr = ar['g_raw']
                require(
                    arr.shape == TRUE_FULL.shape
                    and arr.dtype == np.float32
                    and np.isfinite(arr).all()
                    and not arr[:WATER_FULL].any(),
                    f'分窗梯度格式异常: {key}',
                )
                g64 = arr.astype(np.float64)
            raw_win[gid, wk] = g64
            g_sum_raw += g64
            task_metas[key] = meta

        # S0 与 S3 平滑与线性闭合门禁
        gate_rec = {}
        for sc in SCALES_FULL:
            g_ref_s = e.smooth(g_ref_raw, sc)
            g_w_s = {wk: e.smooth(raw_win[gid, wk], sc) for wk in WINDOW_KEYS}
            g_sum_s = g_w_s['w1'] + g_w_s['w2'] + g_w_s['w3']
            g_smooth_of_sum = e.smooth(g_sum_raw, sc)

            rel_vs_saved = norm(g_sum_s - g_ref_s) / norm(g_ref_s)
            rel_smooth_lin = norm(g_sum_s - g_smooth_of_sum) / norm(g_ref_s)

            # 全沉积层范数分解恒等式 ||g||^2 == sum_i ||g_i||^2 + 2 sum_{i<j} <g_i, g_j>
            e_tot = float(np.vdot(g_sum_s[SED_FULL], g_sum_s[SED_FULL]))
            e_diag = sum(float(np.vdot(g_w_s[wk][SED_FULL], g_w_s[wk][SED_FULL])) for wk in WINDOW_KEYS)
            e_cross = 2.0 * (
                float(np.vdot(g_w_s['w1'][SED_FULL], g_w_s['w2'][SED_FULL]))
                + float(np.vdot(g_w_s['w1'][SED_FULL], g_w_s['w3'][SED_FULL]))
                + float(np.vdot(g_w_s['w2'][SED_FULL], g_w_s['w3'][SED_FULL]))
            )
            norm_id_err = abs((e_diag + e_cross) - e_tot) / max(e_tot, 1e-30)

            require(rel_vs_saved < 1e-6, f'线性闭合门禁失败 {gid} {sc}: rel_vs_saved={rel_vs_saved}')
            require(rel_smooth_lin < 1e-12, f'平滑算子线性门禁失败 {gid} {sc}: {rel_smooth_lin}')
            require(norm_id_err < 1e-12, f'范数分解恒等式失败 {gid} {sc}: {norm_id_err}')

            for wk in WINDOW_KEYS:
                sm_win[gid, sc, wk] = g_w_s[wk]
            sm_full[gid, sc] = g_sum_s
            sm_ref[gid, sc] = g_ref_s
            gate_rec[sc] = dict(
                rel_l2_sum_vs_saved=rel_vs_saved,
                smooth_linearity_rel_err=rel_smooth_lin,
                norm_identity_sed_rel_err=norm_id_err,
            )
        closure_gates[gid] = gate_rec

    # ── 4. 统一标定系数 a_Phi = 10.0 / RMS_sed(S g_Phi) ──
    a_phi_map = {}     # (gid, sc) -> float
    u_win = {}         # (gid, sc, wk) -> FP64
    u_full = {}        # (gid, sc) -> FP64
    cal_summary = {}

    for gspec in GROUPS:
        gid = gspec['group_id']
        v_eval = V_FULL[gspec['eval_model']].astype(np.float64)
        cal_summary[gid] = {}
        for sc in SCALES_FULL:
            g_f = sm_full[gid, sc]
            rms_sed = rms(g_f[SED_FULL])
            a_phi = TARGET_RMS / rms_sed
            a_phi_ref = TARGET_RMS / rms(sm_ref[gid, sc][SED_FULL])
            require(abs(a_phi - a_phi_ref) / a_phi_ref < 1e-6, f'标定系数相对参考偏差过大: {gid} {sc}')
            a_phi_map[gid, sc] = a_phi
            for wk in WINDOW_KEYS:
                u_win[gid, sc, wk] = -a_phi * sm_win[gid, sc, wk]
            u_f = u_win[gid, sc, 'w1'] + u_win[gid, sc, 'w2'] + u_win[gid, sc, 'w3']
            require(norm(u_f - (-a_phi * g_f)) / max(norm(u_f), 1e-30) < 1e-14, f'u 线性加和异常: {gid} {sc}')
            require(abs(rms(u_f[SED_FULL]) - TARGET_RMS) < 1e-12, f'统一标定沉积层 RMS 异常: {gid} {sc}')
            u_full[gid, sc] = u_f
            dv_full, clip_frac = apply_clipped_step(v_eval, u_f)
            cal_summary[gid][sc] = dict(
                a_phi=a_phi,
                a_phi_saved_ref=a_phi_ref,
                a_phi_rel_diff=abs(a_phi - a_phi_ref) / a_phi_ref,
                grad_sed_rms=rms_sed,
                linear_u_sed_rms=rms(u_f[SED_FULL]),
                clipped_dv_sed_rms=rms(dv_full[SED_FULL]),
                clip_fraction_sed=clip_frac,
            )

    # ── 5. 逐组、逐尺度、逐区域计算五类指标 ──
    oracle_rows = []
    m0_rows = []
    inner_rows = []
    cum_rows = []
    max_norm_id_err_all = 0.0
    max_proj_add_err_all = 0.0

    # 先缓存 M0 WS-L2 的统一标定更新 RMS，便于计算 WS-dUOT / WS-L2 分窗与全窗增益比
    m0_wsl2_u_rms = {}  # (sc, region, wk_or_full) -> float
    for sc in SCALES_FULL:
        for reg in ALL_REGIONS:
            is_dct = reg in DCT_REGIONS
            for wk in WINDOW_KEYS + ['full']:
                arr = u_full['M0_WS_L2', sc] if wk == 'full' else u_win['M0_WS_L2', sc, wk]
                vec, denom, _ = extract_vec(arr, reg, is_dct)
                m0_wsl2_u_rms[sc, reg, wk] = norm(vec) / denom

    combos = [
        ('full_0_9s', '0–9 s (u1+u2+u3)', ('w1', 'w2', 'w3')),
        ('cum_0_6s', '0–6 s (u1+u2)', ('w1', 'w2')),
        ('win_6_9s', '6–9 s (u3)', ('w3',)),
        ('win_0_3s', '0–3 s (u1)', ('w1',)),
        ('win_3_6s', '3–6 s (u2)', ('w2',)),
    ]

    for gspec in GROUPS:
        gid = gspec['group_id']
        v_eval = V_FULL[gspec['eval_model']].astype(np.float64)
        err_full = TRUE_FULL - v_eval
        am = adj_stats[gspec['adj_id']]
        q_pred_sh = {wk: am['q_pred_stats']['windows_3'][wk]['share'] for wk in WINDOW_KEYS}
        q_pred_sh['full'] = 1.0
        q_syn_sh = {wk: am['q_syn_pre_taper_stats']['windows_3'][wk]['share'] for wk in WINDOW_KEYS}
        q_syn_sh['full'] = 1.0

        for sc in SCALES_FULL:
            a_phi = a_phi_map[gid, sc]
            for reg in ALL_REGIONS:
                is_dct = reg in DCT_REGIONS
                err_v, denom, n_nodes = extract_vec(err_full, reg, is_dct)
                err_norm = norm(err_v)
                e_hat = (err_v / err_norm) if err_norm > 0.0 else None
                init_rmse = err_norm / denom

                u_vecs = {}
                g_vecs = {}
                for wk in WINDOW_KEYS:
                    u_vecs[wk], _, _ = extract_vec(u_win[gid, sc, wk], reg, is_dct)
                    g_vecs[wk], _, _ = extract_vec(sm_win[gid, sc, wk], reg, is_dct)
                u_vecs['full'], _, _ = extract_vec(u_full[gid, sc], reg, is_dct)
                g_vecs['full'], _, _ = extract_vec(sm_full[gid, sc], reg, is_dct)

                u_full_norm = norm(u_vecs['full'])
                u_full_rms = u_full_norm / denom

                # 有符号误差投影 p_i = <u_i, e_hat> 与精确可加性门禁
                p_vals = {}
                for wk in WINDOW_KEYS + ['full']:
                    p_vals[wk] = float(np.vdot(u_vecs[wk], e_hat)) if e_hat is not None else None
                if e_hat is not None:
                    p_sum = p_vals['w1'] + p_vals['w2'] + p_vals['w3']
                    p_add_err = abs(p_sum - p_vals['full']) / max(abs(p_vals['full']), u_full_norm, 1e-30)
                    require(p_add_err < 1e-12, f'投影可加性异常 {gid} {sc} {reg}: {p_add_err}')
                    max_proj_add_err_all = max(max_proj_add_err_all, p_add_err)

                # ── 表 1 / 表 2：Oracle & M0 分时窗表 ──
                for wk in WINDOW_KEYS + ['full']:
                    uv = u_vecs[wk]
                    gv = g_vecs[wk]
                    u_rms_val = norm(uv) / denom
                    g_rms_val = norm(gv) / denom
                    p_i = p_vals[wk]
                    p_f = p_vals['full']
                    row = dict(
                        group_id=gid,
                        label=gspec['label'],
                        objective=gspec['objective'],
                        jac_model=gspec['jac_model'],
                        adj_model=gspec['adj_model'],
                        eval_model=gspec['eval_model'],
                        smoothing=sc,
                        region=reg,
                        region_type='dct' if is_dct else 'spatial',
                        n_nodes=n_nodes,
                        window=wk,
                        window_label='0–9 s' if wk == 'full' else WINDOW_LABELS[wk],
                        a_phi=a_phi,
                        q_pred_energy_share=q_pred_sh[wk],
                        q_syn_pre_taper_energy_share=q_syn_sh[wk],
                        grad_rms=g_rms_val,
                        update_rms=u_rms_val,
                        update_rms_ratio_vs_full=div(u_rms_val, u_full_rms),
                        cos_err=cos(uv, err_v) if e_hat is not None else None,
                        p_i=p_i,
                        p_full=p_f,
                        p_share_of_full=div(p_i, p_f) if (p_i is not None and p_f is not None and abs(p_f) > 1e-30) else None,
                        p_per_sqrt_n=(p_i / denom) if p_i is not None else None,
                        cos_contrib_to_full=div(p_i, u_full_norm) if (p_i is not None and u_full_norm > 0.0) else None,
                    )
                    if gspec['family'] == 'oracle':
                        oracle_rows.append(row)
                    else:
                        row['ratio_vs_wsl2_same_win'] = div(u_rms_val, m0_wsl2_u_rms[sc, reg, wk])
                        row['ratio_vs_wsl2_full'] = div(u_rms_val, m0_wsl2_u_rms[sc, reg, 'full'])
                        row['energy_ratio_vs_wsl2_full_sq'] = (
                            (row['ratio_vs_wsl2_full'] ** 2) if row['ratio_vs_wsl2_full'] is not None else None
                        )
                        m0_rows.append(row)

                # ── 表 3：3×3 时窗间内积、余弦与交叉项比例 ──
                u1, u2, u3 = u_vecs['w1'], u_vecs['w2'], u_vecs['w3']
                E_f = float(np.vdot(u_vecs['full'], u_vecs['full']))
                E1 = float(np.vdot(u1, u1))
                E2 = float(np.vdot(u2, u2))
                E3 = float(np.vdot(u3, u3))
                G12 = float(np.vdot(u1, u2))
                G13 = float(np.vdot(u1, u3))
                G23 = float(np.vdot(u2, u3))
                E_diag = E1 + E2 + E3
                E_cross = 2.0 * (G12 + G13 + G23)
                nid_err = abs((E_diag + E_cross) - E_f) / max(E_f, 1e-30)
                require(nid_err < 1e-12, f'区域范数恒等式失败 {gid} {sc} {reg}: {nid_err}')
                max_norm_id_err_all = max(max_norm_id_err_all, nid_err)

                inner_rows.append(dict(
                    group_id=gid,
                    family=gspec['family'],
                    label=gspec['label'],
                    objective=gspec['objective'],
                    smoothing=sc,
                    region=reg,
                    region_type='dct' if is_dct else 'spatial',
                    a_phi=a_phi,
                    E_full=E_f,
                    E_w1=E1,
                    E_w2=E2,
                    E_w3=E3,
                    G_12=G12,
                    G_13=G13,
                    G_23=G23,
                    cos_12=cos(u1, u2),
                    cos_13=cos(u1, u3),
                    cos_23=cos(u2, u3),
                    E_diag=E_diag,
                    E_cross=E_cross,
                    diag_share_w1=div(E1, E_f),
                    diag_share_w2=div(E2, E_f),
                    diag_share_w3=div(E3, E_f),
                    diag_share_total=div(E_diag, E_f),
                    cross_share_12=div(2.0 * G12, E_f),
                    cross_share_13=div(2.0 * G13, E_f),
                    cross_share_23=div(2.0 * G23, E_f),
                    cross_share_total=div(E_cross, E_f),
                    norm_identity_rel_err=nid_err,
                ))

                # ── 表 4：多组合实际首步 ΔRMSE（统一 a_Phi + 水层冻结 + [900, 4800] 限幅）──
                drmse_by_combo = {}
                combo_recs = []
                for cid, clab, wks in combos:
                    u_comb = sum(u_win[gid, sc, wk] for wk in wks)
                    dv_comb, clip_frac = apply_clipped_step(v_eval, u_comb)
                    u_cv, _, _ = extract_vec(u_comb, reg, is_dct)
                    dv_cv, _, _ = extract_vec(dv_comb, reg, is_dct)
                    new_rmse = norm(err_v - dv_cv) / denom
                    drmse = new_rmse - init_rmse
                    drmse_by_combo[cid] = drmse
                    combo_recs.append(dict(
                        group_id=gid,
                        family=gspec['family'],
                        label=gspec['label'],
                        objective=gspec['objective'],
                        eval_model=gspec['eval_model'],
                        smoothing=sc,
                        region=reg,
                        region_type='dct' if is_dct else 'spatial',
                        combo=cid,
                        combo_label=clab,
                        a_phi=a_phi,
                        init_rmse=init_rmse,
                        linear_u_rms=norm(u_cv) / denom,
                        actual_dv_rms=norm(dv_cv) / denom,
                        sediment_actual_dv_rms=rms(dv_comb[SED_FULL]),
                        clip_fraction_sed=clip_frac,
                        cos_actual_dv_err=cos(dv_cv, err_v) if e_hat is not None else None,
                        p_linear=float(np.vdot(u_cv, e_hat)) if e_hat is not None else None,
                        dRMSE=drmse,
                    ))
                full_drmse = drmse_by_combo['full_0_9s']
                for r in combo_recs:
                    r['dRMSE_diff_vs_full'] = r['dRMSE'] - full_drmse
                    cum_rows.append(r)

    # ── 6. 附加机理诊断：Oracle 2×2 线性内积分解按三时窗拆解（deep_left / left_salt2）──
    oracle_2x2_win = []
    for sc in SCALES_FULL:
        for area in LOCAL_REGIONS:
            mask = REG_FULL[area]
            err_a = (TRUE_FULL - V_FULL['beta_100'])[mask]
            e_hat = err_a / norm(err_a)
            # 在原始（未分别缩放）梯度尺度上做精确 2×2 线性分解：g11 - g00 = dq + dJ + dJq
            tot_diff = -(sm_full['oracle_J1_q1', sc][mask] - sm_full['oracle_J0_q0', sc][mask])
            p_tot_diff = float(np.vdot(tot_diff, e_hat))
            for wk in WINDOW_KEYS + ['full']:
                src = sm_full if wk == 'full' else None
                g00 = (sm_full['oracle_J0_q0', sc] if wk == 'full' else sm_win['oracle_J0_q0', sc, wk])[mask]
                g01 = (sm_full['oracle_J0_q1', sc] if wk == 'full' else sm_win['oracle_J0_q1', sc, wk])[mask]
                g10 = (sm_full['oracle_J1_q0', sc] if wk == 'full' else sm_win['oracle_J1_q0', sc, wk])[mask]
                g11 = (sm_full['oracle_J1_q1', sc] if wk == 'full' else sm_win['oracle_J1_q1', sc, wk])[mask]
                dq = g01 - g00
                dJ = g10 - g00
                dJq = g11 - g01 - g10 + g00
                dtot = g11 - g00
                p00 = float(np.vdot(-g00, e_hat))
                p01 = float(np.vdot(-g01, e_hat))
                p10 = float(np.vdot(-g10, e_hat))
                p11 = float(np.vdot(-g11, e_hat))
                pdq = float(np.vdot(-dq, e_hat))
                pdJ = float(np.vdot(-dJ, e_hat))
                pdJq = float(np.vdot(-dJq, e_hat))
                pdtot = float(np.vdot(-dtot, e_hat))
                oracle_2x2_win.append(dict(
                    smoothing=sc,
                    region=area,
                    window=wk,
                    window_label='0–9 s' if wk == 'full' else WINDOW_LABELS[wk],
                    raw_dot_00=p00,
                    raw_dot_01=p01,
                    raw_dot_10=p10,
                    raw_dot_11=p11,
                    raw_dot_dq=pdq,
                    raw_dot_dJ=pdJ,
                    raw_dot_dJq=pdJq,
                    raw_dot_delta_total=pdtot,
                    share_of_full_delta_dq=div(pdq, p_tot_diff),
                    share_of_full_delta_dJ=div(pdJ, p_tot_diff),
                    share_of_full_delta_dJq=div(pdJq, p_tot_diff),
                    share_of_full_delta_total=div(pdtot, p_tot_diff),
                ))

    # ── 7. 写出全部 CSV 与 JSON 汇总 ──
    write_csv('p2a_oracle_windows.csv', oracle_rows)
    write_csv('p2a_m0_windows.csv', m0_rows)
    write_csv('p2a_window_inner_products.csv', inner_rows)
    write_csv('p2a_cumulative_drmse.csv', cum_rows)

    status = read_json(R / 'status.json')
    total_vjp_gpu_s = sum(m['seconds'] for m in task_metas.values())
    oom_count = sum(1 for m in task_metas.values() if m['fallback'] is not None)
    max_peak_gb = max(m['peak_bytes'] for m in task_metas.values()) / 1e9

    summary = dict(
        generated=now(),
        scope_statement=(
            '本实验仅覆盖全尺寸 17 × 3.5 km Marmousi2 模型（25 m 网格、1.5–4.5 Hz、72 训练炮、≤6 km、'
            '14,368 有效道、WS-dUOT drop18 [2.8, 4.2] Hz），用于解释全尺寸 13.85× 深左更新增益与 '
            'J1^T q0 = -0.197 翻转的时窗来源，不可直接外推至小尺度 7.5 × 2.75 km 模型的 14.37× 增益。'
        ),
        runtime=dict(
            gpu_wall_s=status.get('through_gpu_s'),
            total_vjp_gpu_s=total_vjp_gpu_s,
            n_vjps=len(task_metas),
            oom_fallbacks=oom_count,
            max_peak_vram_gb=max_peak_gb,
            adjoint_source_recomputed=cfg['adjoint_recompute_required'],
            adjoint_recompute_note=(
                'Stage F 未将完整 (72, 4501, 341) 压力场与伴随源张量落盘（仅保存 SHA-256 摘要与统计），'
                '本阶段按与 Stage F 完全一致的物理与预处理口径重新生成并逐项校验前向 SHA-256 与全窗梯度误差 < 1e-6。'
            ),
            forward_gpu0_s=fwd0['seconds'],
            forward_gpu1_s=fwd1['seconds'],
            adjoint_seconds={k: v['seconds'] for k, v in adj_stats.items()},
        ),
        gates=dict(
            all_passed=True,
            forward_stage_f_match=dict(
                beta_000=fwd0['syn_sha256']['beta_000'],
                beta_100=fwd1['syn_sha256']['beta_100'],
                m0_cross_gpu_match=True,
                m0_syn_sha256=fwd0['syn_sha256']['M0_linear'],
            ),
            loss_vs_saved=loss_gates,
            linear_closure=closure_gates,
            max_grad_rel_l2_vs_saved=max(
                v[sc]['rel_l2_sum_vs_saved'] for v in closure_gates.values() for sc in SCALES_FULL
            ),
            max_norm_identity_rel_err_all_regions=max_norm_id_err_all,
            max_proj_additivity_rel_err_all_regions=max_proj_add_err_all,
        ),
        adjoint_sources=adj_stats,
        calibration=cal_summary,
        tasks=task_metas,
        oracle_2x2_by_window=oracle_2x2_win,
        oracle_windows=oracle_rows,
        m0_windows=m0_rows,
        inner_products=inner_rows,
        cumulative_drmse=cum_rows,
    )
    save_json(R / 'p2a_summary.json', summary)

    print(now(), 'STAGE-P2A ANALYSIS PASSED ALL GATES:', flush=True)
    print(f"  max_grad_rel_l2_vs_saved = {summary['gates']['max_grad_rel_l2_vs_saved']:.3e}", flush=True)
    print(f"  max_norm_identity_rel_err = {max_norm_id_err_all:.3e}", flush=True)
    print(f"  max_proj_additivity_rel_err = {max_proj_add_err_all:.3e}", flush=True)
    return summary


if __name__ == '__main__':
    analyze()
