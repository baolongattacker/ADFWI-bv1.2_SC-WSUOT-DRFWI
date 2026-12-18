"""Stage F 确定性离线分析：核验全部门禁并生成 P0/P1 表格、图件与中文报告。"""
import csv
from common_f import *
from run_stage_f import vjp_key, p1_pairs


def write_csv(name, rows):
    path = R / name
    tmp = path.with_suffix('.csv.tmp')
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def dct_small(g):
    return dctn(np.asarray(g, dtype=np.float64)[WATER_SMALL:], type=2, norm='ortho')


def analyze_p0(cfg):
    """核验 P0 六级缓存及 S3 一致性门禁，计算小尺度区域余弦、DCT、SD 10/16 m/s 更新指标。"""
    small_data = load_small_training()
    vp_true = small_data['data']['truth'].astype(np.float64)
    vp_start = small_data['data']['start'].astype(np.float64)
    error = vp_true - vp_start
    reg = small_regions(vp_true)
    dct_masks = small_dct_masks()
    E_dct = dct_small(error)
    require(abs(norm(E_dct) / norm(error[reg['sediment']]) - 1.0) < 1e-10, 'P0 DCT Parseval 异常')

    tasks = {}
    grads = {}
    for key, level in P0_TASKS:
        meta = read_json(G / (key + '.json'))
        path = G / (key + '.npz')
        require(sha256(path) == meta['sha256'] and meta['level'] == level and meta['valid_traces'] == 48 * 151, key)
        with np.load(path) as ar:
            g = ar['g_raw']
            require(g.shape == (221, 601) and g.dtype == np.float32 and not g[:WATER_SMALL].any(), key)
            require(abs(float(ar['loss']) - meta['loss']) < 1e-12, key)
            grads[level] = g.astype(np.float64)
        tasks[key] = meta

    # 门禁检查：F3 vs StageLoss("ws_l2") < 1e-6，以及 F0/F3/F4 全 48 炮损失核对 S3 首步记录
    f3_check = tasks['P0_F3_wsl2']['stageloss_check']
    require(f3_check is not None and max(f3_check['value_rel'], f3_check['adjoint_rel']) < 1e-6, 'P0 F3 StageLoss 门禁失败')
    s3_loss_checks = {}
    for lv, key in [('F0', 'P0_F0_l2'), ('F3', 'P0_F3_wsl2'), ('F4', 'P0_F4_wsduot')]:
        ref_val = cfg['p0']['s3_gate_losses'][lv]
        got_val = tasks[key]['loss']
        rel = abs(got_val - ref_val) / abs(ref_val)
        require(rel < 1e-5, f'P0 {lv} 损失与 S3 门禁偏差过大: {got_val} vs {ref_val} (rel={rel})')
        s3_loss_checks[lv] = dict(ours=got_val, s3_ref=ref_val, rel_err=rel)

    rows = []
    by_scale_level = {}
    for s_label in [S0_SMALL, S3_SMALL]:
        sigma_z, sigma_x = SCALES_SMALL[s_label]
        for level in P0_LEVELS:
            g_sm = smooth_small(grads[level], s_label)
            u = -g_sm
            dv10, sc10 = sd_calibrated(vp_start, u, reg['sediment'], BOUNDS_SMALL, WATER_SMALL, target_rms=10.0)
            dv16, sc16 = sd_calibrated(vp_start, u, reg['sediment'], BOUNDS_SMALL, WATER_SMALL, target_rms=16.0)
            row = dict(
                level=level,
                objective=P0_NAMES[level],
                smoothing=s_label,
                sigma_z_m=sigma_z * 12.5,
                sigma_x_m=sigma_x * 12.5,
                loss=tasks[dict((lv, k) for k, lv in P0_TASKS)[level]]['loss'],
                sd10_scale=sc10,
                sd10_step_rms=rms(dv10[reg['sediment']]),
                sd10_clip_fraction=float(np.mean(((vp_start + sc10 * u < BOUNDS_SMALL[0]) | (vp_start + sc10 * u > BOUNDS_SMALL[1]))[reg['sediment']])),
                sd16_scale=sc16,
                sd16_step_rms=rms(dv16[reg['sediment']]),
                sd16_clip_fraction=float(np.mean(((vp_start + sc16 * u < BOUNDS_SMALL[0]) | (vp_start + sc16 * u > BOUNDS_SMALL[1]))[reg['sediment']])),
            )
            for rname, rmask in reg.items():
                row['cos_' + rname] = cos(u[rmask], error[rmask])
                row['rms_grad_' + rname] = rms(g_sm[rmask])
                row['init_rmse_' + rname] = rms(error[rmask])
                row['SD10_rms_' + rname] = rms(dv10[rmask])
                row['SD10_dRMSE_' + rname] = rms((error - dv10)[rmask]) - rms(error[rmask])
                row['SD16_rms_' + rname] = rms(dv16[rmask])
                row['SD16_dRMSE_' + rname] = rms((error - dv16)[rmask]) - rms(error[rmask])
            row['shallow_deep_sd10'] = div(row['SD10_rms_shallow'], row['SD10_rms_deep'])
            row['shallow_deep_left_sd10'] = div(row['SD10_rms_shallow'], row['SD10_rms_deep_left'])
            row['shallow_deep_right_sd10'] = div(row['SD10_rms_shallow'], row['SD10_rms_deep_right'])
            row['shallow_fast_body_sd10'] = div(row['SD10_rms_shallow'], row['SD10_rms_fast_body'])
            row['shallow_deep_sd16'] = div(row['SD16_rms_shallow'], row['SD16_rms_deep'])
            U_dct = dct_small(u)
            H10_dct = dct_small(dv10)
            H16_dct = dct_small(dv16)
            require(abs(norm(U_dct) / norm(u[reg['sediment']]) - 1.0) < 1e-10, 'P0 U DCT Parseval 异常')
            for dk in ['gt400', 'gt800']:
                dm = dct_masks[dk]
                row['cos_' + dk] = cos(U_dct[dm], E_dct[dm])
                row['SD10_dRMSE_' + dk] = (norm((E_dct - H10_dct)[dm]) - norm(E_dct[dm])) / math.sqrt(E_dct.size)
                row['SD16_dRMSE_' + dk] = (norm((E_dct - H16_dct)[dm]) - norm(E_dct[dm])) / math.sqrt(E_dct.size)
            by_scale_level[s_label, level] = row
            rows.append(row)

        # 计算相对 F3 (WS-L2) 的深部相对更新增益倍数及相邻级倍数
        f3_row = by_scale_level[s_label, 'F3']
        for idx, level in enumerate(P0_LEVELS):
            r = by_scale_level[s_label, level]
            for area in ['deep', 'deep_left', 'deep_right', 'z_2000_2500', 'z_2500_2750', 'fast_body']:
                r['gain_vs_F3_sd10_' + area] = div(r['SD10_rms_' + area], f3_row['SD10_rms_' + area])
                r['gain_vs_F3_sd16_' + area] = div(r['SD16_rms_' + area], f3_row['SD16_rms_' + area])
                if idx > 0:
                    prev_r = by_scale_level[s_label, P0_LEVELS[idx - 1]]
                    r['step_factor_sd10_' + area] = div(r['SD10_rms_' + area], prev_r['SD10_rms_' + area])
                else:
                    r['step_factor_sd10_' + area] = None

    init_summary = {
        k: dict(nodes=int(m.sum()), rmse_m_s=rms(error[m]), bias_m_s=float(-error[m].mean()))
        for k, m in reg.items()
    }
    return dict(
        rows=rows,
        tasks=tasks,
        qc=dict(f3_stageloss_check=f3_check, s3_loss_checks=s3_loss_checks),
        initial=init_summary,
    ), grads


def measure_full(v, g):
    """沿用 Stage D/E 全尺寸评估口径（SD 10 m/s, 限幅 [900, 4800], 水层 19 行冻结）。"""
    v = np.asarray(v, dtype=np.float64)
    error = TRUE_FULL - v
    dv, scale = e.sd(v, -g)
    r = dict(
        sd_scale=scale,
        step_rms=rms(dv[SED_FULL]),
        clip_fraction=float(np.mean(((v - scale * g < 900.0) | (v - scale * g > 4800.0))[SED_FULL])),
    )
    for k, m in REGIONS_FULL.items():
        r['cos_' + k] = cos(-g[m], error[m])
        r['rms_grad_' + k] = rms(g[m])
        r['SD_rms_' + k] = rms(dv[m])
        r['dRMSE_' + k] = rms((error - dv)[m]) - rms(error[m])
    r['SD_rms_shallow'] = rms(dv[REG_FULL['shallow']])
    r['shallow_deep'] = div(r['SD_rms_shallow'], r['SD_rms_deep'])
    r['shallow_deep_left'] = div(r['SD_rms_shallow'], r['SD_rms_deep_left'])
    U, E_d, H = e.dct(-g), e.dct(error), e.dct(dv)
    require(abs(norm(U) / norm(g) - 1.0) < 1e-10, 'P1 DCT Parseval 异常')
    for k in ['gt400', 'gt800']:
        m = e.LONG[k]
        r['cos_' + k] = cos(U[m], E_d[m])
        r['dRMSE_' + k] = (norm((E_d - H)[m]) - norm(E_d[m])) / math.sqrt(E_d.size)
    return r


def analyze_p1(cfg, refs_p1):
    """核验 P1 门禁（对角 VJP vs Stage D/E < 1e-6，双卡前向逐比特一致），生成 E3 曲线与 2×2 分解表。"""
    fwd0 = read_json(G / 'P1_forward_gpu0.json')
    fwd1 = read_json(G / 'P1_forward_gpu1.json')
    require(fwd0['sha256'] == fwd1['sha256'], f'GPU 0/1 纯正演压力指纹不一致: {fwd0["sha256"]} vs {fwd1["sha256"]}')

    # 核查三个模型在 deep_left / left_salt2 逐比特相同
    for area in LOCAL_FULL:
        m = REG_FULL[area]
        np.testing.assert_array_equal(V_FULL['beta_000'][m], V_FULL['beta_050'][m])
        np.testing.assert_array_equal(V_FULL['beta_000'][m], V_FULL['beta_100'][m])

    adj_stats = {}
    vjp_tasks = {}
    grads = {}  # (obj, a_beta, b_beta) -> FP64 array

    for obj_name in P1_OBJECTIVES:
        safe = obj_name.replace('-', '_')
        adj_stats[obj_name] = read_json(G / f'P1_adjstats_{safe}.json')
        for a_beta, b_beta in p1_pairs(obj_name):
            key = vjp_key(obj_name, a_beta, b_beta)
            meta = read_json(G / (key + '.json'))
            path = G / (key + '.npz')
            require(sha256(path) == meta['sha256'] and meta['valid_traces'] == 14368, key)
            with np.load(path) as ar:
                np.testing.assert_array_equal(ar['train_indices'], TRAIN_FULL)
                g_arr = ar['g_raw']
                require(g_arr.shape == TRUE_FULL.shape and g_arr.dtype == np.float32 and not g_arr[:WATER_FULL].any(), key)
                grads[obj_name, a_beta, b_beta] = g_arr.astype(np.float64)
            vjp_tasks[key] = meta

    # 门禁 1：校验对角项 g_{0,0} 与 g_{1,1} 对 L2 与 WS-dUOT 相对 Stage D/E 保存梯度的相对 L2 误差 < 1e-6
    diag_checks = {}
    for obj_name in ['L2', 'WS-dUOT']:
        for beta in [0.0, 1.0]:
            g_vjp = grads[obj_name, beta, beta]
            g_ref = refs_p1[obj_name, beta]
            rel_l2 = norm(g_vjp - g_ref) / norm(g_ref)
            loss_got = adj_stats[obj_name]['by_beta'][e.beta_key(beta)]['loss']
            loss_ref = cfg['p1']['ref_meta'][f'{obj_name}_beta_{beta:.1f}']['loss']
            loss_rel = abs(loss_got - loss_ref) / abs(loss_ref)
            require(rel_l2 < 1e-6 and loss_rel < 1e-6, f'P1 对角门禁失败 {obj_name} beta={beta}: rel_l2={rel_l2}, loss_rel={loss_rel}')
            diag_checks[f'{obj_name}_beta_{beta:.1f}'] = dict(grad_rel_l2=rel_l2, loss_rel_err=loss_rel)
        # beta=0.5 复用 Stage E 梯度，同时核对我们的伴随源损失与 Stage E 损失一致 < 1e-6
        grads[obj_name, 0.5, 0.5] = refs_p1[obj_name, 0.5]
        loss_05_got = adj_stats[obj_name]['by_beta']['beta_050']['loss']
        loss_05_ref = cfg['p1']['ref_meta'][f'{obj_name}_beta_0.5']['loss']
        loss_05_rel = abs(loss_05_got - loss_05_ref) / abs(loss_05_ref)
        require(loss_05_rel < 1e-6, f'P1 beta=0.5 损失门禁失败 {obj_name}: {loss_05_rel}')
        diag_checks[f'{obj_name}_beta_0.5_reused'] = dict(loss_rel_err=loss_05_rel, reused_from_stage_e=True)

    # 构造 E3 曲线表（actual, fixed_J0, fixed_q0）
    curve_specs = [
        ('actual', 0.0, 0.0, 0.0),
        ('actual', 0.5, 0.5, 0.5),
        ('actual', 1.0, 1.0, 1.0),
        ('fixed_J0', 0.0, 0.0, 0.0),
        ('fixed_J0', 0.5, 0.0, 0.5),
        ('fixed_J0', 1.0, 0.0, 1.0),
        ('fixed_q0', 0.0, 0.0, 0.0),
        ('fixed_q0', 0.5, 0.5, 0.0),
        ('fixed_q0', 1.0, 1.0, 0.0),
    ]
    e3_rows = []
    sm_cache = {}
    for s_label in SCALES_FULL:
        for obj_name in P1_OBJECTIVES:
            for (a_b, b_b) in [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.0, 0.5), (0.0, 1.0), (0.5, 0.0), (1.0, 0.0)]:
                sm_cache[obj_name, s_label, a_b, b_b] = e.smooth(grads[obj_name, a_b, b_b], s_label)
            for mode, beta_x, a_b, b_b in curve_specs:
                g_sm = sm_cache[obj_name, s_label, a_b, b_b]
                v_ref = V_FULL[e.beta_key(a_b)]
                m = measure_full(v_ref, g_sm)
                e3_rows.append(dict(
                    objective=obj_name,
                    smoothing=s_label,
                    mode=mode,
                    beta=beta_x,
                    a_beta=a_b,
                    b_beta=b_b,
                    **m,
                ))

    # 严格 2×2 路径分解：g11 - g00 = (g01 - g00) + (g10 - g00) + (g11 - g01 - g10 + g00)
    decomp_rows = []
    for s_label in SCALES_FULL:
        for obj_name in P1_OBJECTIVES:
            g00 = sm_cache[obj_name, s_label, 0.0, 0.0]
            g01 = sm_cache[obj_name, s_label, 0.0, 1.0]
            g10 = sm_cache[obj_name, s_label, 1.0, 0.0]
            g11 = sm_cache[obj_name, s_label, 1.0, 1.0]
            dq = g01 - g00
            dJ = g10 - g00
            dJq = g11 - g01 - g10 + g00
            dtot = g11 - g00
            closure = norm((dq + dJ + dJq) - dtot) / max(norm(dtot), 1e-30)
            require(closure < 1e-12, f'2x2 分解未闭合: {obj_name} {s_label} {closure}')

            for area in LOCAL_FULL:
                mask = REG_FULL[area]
                err = (TRUE_FULL - V_FULL['beta_100'])[mask]
                e_hat = err / norm(err)
                x00, x01, x10, x11 = [arr[mask] for arr in (g00, g01, g10, g11)]
                xdq, xdJ, xdJq, xtot = [arr[mask] for arr in (dq, dJ, dJq, dtot)]

                c00 = cos(-x00, err)
                c01 = cos(-x01, err)
                c10 = cos(-x10, err)
                c11 = cos(-x11, err)
                dc_tot = c11 - c00
                dc_q = c01 - c00
                dc_J = c10 - c00
                dc_Jq = c11 - c01 - c10 + c00
                require(abs((dc_q + dc_J + dc_Jq) - dc_tot) < 1e-12, '余弦 2x2 未闭合')
                shap_q = 0.5 * ((c01 - c00) + (c11 - c10))
                shap_J = 0.5 * ((c10 - c00) + (c11 - c01))
                require(abs((shap_q + shap_J) - dc_tot) < 1e-12, 'Shapley 未闭合')

                # 精确线性内积分解 p(X) = <-X, e_hat>
                p00 = float(np.vdot(-x00, e_hat))
                p01 = float(np.vdot(-x01, e_hat))
                p10 = float(np.vdot(-x10, e_hat))
                p11 = float(np.vdot(-x11, e_hat))
                p_tot = p11 - p00
                p_dq = float(np.vdot(-xdq, e_hat))
                p_dJ = float(np.vdot(-xdJ, e_hat))
                p_dJq = float(np.vdot(-xdJq, e_hat))
                require(abs((p_dq + p_dJ + p_dJq) - p_tot) / max(abs(p_tot), 1e-30) < 1e-12, '内积 2x2 未闭合')

                # 归一到 ||g11|| 尺度（与 Stage E proj 一致：proj1_g00 + proj1_dq + proj1_dJ + proj1_dJq == c11）
                n11 = norm(x11)
                n00 = norm(x00)
                ntot = norm(xtot)
                proj1_g00 = p00 / n11
                proj1_dq = p_dq / n11
                proj1_dJ = p_dJ / n11
                proj1_dJq = p_dJq / n11
                require(abs((proj1_g00 + proj1_dq + proj1_dJ + proj1_dJq) - c11) < 1e-12, 'proj1 未闭合')

                decomp_rows.append(dict(
                    objective=obj_name,
                    smoothing=s_label,
                    area=area,
                    cos_00=c00,
                    cos_01=c01,
                    cos_10=c10,
                    cos_11=c11,
                    delta_cos_total=dc_tot,
                    dcos_q_pure=dc_q,
                    dcos_J_pure=dc_J,
                    dcos_Jq_inter=dc_Jq,
                    dcos_q_share=div(dc_q, dc_tot),
                    dcos_J_share=div(dc_J, dc_tot),
                    dcos_Jq_share=div(dc_Jq, dc_tot),
                    shapley_q=shap_q,
                    shapley_J=shap_J,
                    shapley_q_share=div(shap_q, dc_tot),
                    shapley_J_share=div(shap_J, dc_tot),
                    dot_00=p00,
                    dot_01=p01,
                    dot_10=p10,
                    dot_11=p11,
                    dot_delta_total=p_tot,
                    dot_dq=p_dq,
                    dot_dJ=p_dJ,
                    dot_dJq=p_dJq,
                    dot_share_dq=div(p_dq, p_tot),
                    dot_share_dJ=div(p_dJ, p_tot),
                    dot_share_dJq=div(p_dJq, p_tot),
                    proj1_g00=proj1_g00,
                    proj1_dq=proj1_dq,
                    proj1_dJ=proj1_dJ,
                    proj1_dJq=proj1_dJq,
                    norm_g00=n00,
                    norm_g01=norm(x01),
                    norm_g10=norm(x10),
                    norm_g11=n11,
                    norm_delta_total=ntot,
                    norm_dq_over_g11=norm(xdq) / n11,
                    norm_dJ_over_g11=norm(xdJ) / n11,
                    norm_dJq_over_g11=norm(xdJq) / n11,
                    norm_dq_over_total=norm(xdq) / ntot,
                    norm_dJ_over_total=norm(xdJ) / ntot,
                    norm_dJq_over_total=norm(xdJq) / ntot,
                    cos_neg_dq=cos(-xdq, err),
                    cos_neg_dJ=cos(-xdJ, err),
                    cos_neg_dJq=cos(-xdJq, err),
                    closure_rel_err=closure,
                ))

    return dict(
        e3_rows=e3_rows,
        decomp_rows=decomp_rows,
        adj_stats=adj_stats,
        tasks=vjp_tasks,
        qc=dict(
            forward_gpu0_vs_gpu1_exact=True,
            forward_sha256=fwd0['sha256'],
            forward_gpu0_s=fwd0['seconds'],
            forward_gpu1_s=fwd1['seconds'],
            diagonal_checks=diag_checks,
        ),
    )


def main():
    import present_f as pf

    cfg = read_json(R / 'inputs.json')
    status = read_json(R / 'status.json')
    require(status['exit_codes'] == [0, 0], 'Stage F GPU worker 未成功退出')
    _, refs_p1 = verify_preflight()

    p0_res, _ = analyze_p0(cfg)
    p1_res = analyze_p1(cfg, refs_p1)

    # 读取 Stage E 汇总用于图 1 跨尺度并排对比（只读）
    stage_e_summary = read_json(STAGE_E / 'results/stage_e_summary.json')

    csv_files = {
        'p0_small_scale_cascade.csv': p0_res['rows'],
        'p1_fixed_jacobian_e3.csv': p1_res['e3_rows'],
        'p1_decomposition_dq_dj.csv': p1_res['decomp_rows'],
    }
    for fname, rows in csv_files.items():
        write_csv(fname, rows)

    result = dict(
        inputs=cfg,
        gpu=status,
        p0=dict(
            qc=p0_res['qc'],
            initial=p0_res['initial'],
            tasks=p0_res['tasks'],
            cascade=p0_res['rows'],
        ),
        p1=dict(
            qc=p1_res['qc'],
            tasks=p1_res['tasks'],
            adj_stats=p1_res['adj_stats'],
            e3_curves=p1_res['e3_rows'],
            decomposition=p1_res['decomp_rows'],
        ),
    )
    pf.figures(result, stage_e_summary)
    pf.report(result, stage_e_summary)
    out_names = [*csv_files.keys(), *pf.FIGS, 'report_stage_f_zh.md']
    result['outputs'] = {k: sha256(R / k) for k in out_names}
    result['finished'] = now()
    save_json(R / 'stage_f_summary.json', result)
    print(now(), 'Stage F analysis OK:', result['outputs'], flush=True)


if __name__ == '__main__':
    main()
