"""Stage F 双卡 A10 调度与单步机理实验执行脚本（P0 小尺度阶梯 + P1 固定 Jacobian 非线性分离）。"""
from common_f import *


def vjp_key(obj_name, a_beta, b_beta):
    safe = obj_name.replace('-', '_')
    return f'P1_{safe}_J{round(100*a_beta):03d}_q{round(100*b_beta):03d}'


def p1_pairs(obj_name):
    """返回目标函数需要执行的 VJP (a_beta, b_beta) 列表。L2 与 WS-dUOT 含对角门禁复核，复用 beta_050。"""
    if obj_name in ('L2', 'WS-dUOT'):
        return [(0.0, 0.0), (1.0, 1.0), (0.0, 0.5), (0.0, 1.0), (0.5, 0.0), (1.0, 0.0)]
    return [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.0, 0.5), (0.0, 1.0), (0.5, 0.0), (1.0, 0.0)]


# ── P0：小尺度 7.5 × 2.75 km 48 训练炮单步梯度 ──
def check_p0_f3_stageloss(data, pred, obs, active, ix, ws):
    """首批核对 P0 F3 (WS-L2) 与 StageLoss('ws_l2') 数值及压力伴随导数一致性 < 1e-6。"""
    ws_opt = dict(
        S3_ST['ws_config'],
        frequencies=list(FREQ_SMALL),
        per_band_matched=True,
        rho_ref=0.035,
        amplitude_floor=0.001,
        cache_observed=False,
    )
    st_loss = StageLoss(
        'ws_l2',
        dt_s=DT_SMALL,
        nt=NT_SMALL,
        band=S3_ST['band_hz'],
        taper=data['taper'],
        mask=data['mask'],
        device='cuda',
        obs_all=data['obs'],
        direct_all=data['direct'],
        subtract_direct=True,
        obs_preprocessed=True,
        ws_config=ws_opt,
    )
    pred_det = pred.detach().requires_grad_(True)
    direct_ix = torch.as_tensor(data['direct'][ix], device='cuda')
    taper = torch.as_tensor(data['taper'], device='cuda')
    syn_eff = (pred_det - direct_ix) * taper
    val_ours, _, _ = eval_objective('F3', ws, syn_eff, obs, active, ix, DT_SMALL)
    val_ref = st_loss.forward(pred_det, obs, ix)
    g_ours = torch.autograd.grad(val_ours, pred_det, retain_graph=True)[0]
    g_ref = torch.autograd.grad(val_ref, pred_det)[0]
    val_rel = abs(float(val_ours.detach()) - float(val_ref.detach())) / max(abs(float(val_ref.detach())), 1e-30)
    adj_rel = float(
        torch.linalg.vector_norm((g_ours - g_ref).detach().double())
        / torch.linalg.vector_norm(g_ref.detach().double())
    )
    require(val_rel < 1e-6 and adj_rel < 1e-6, f'P0 F3 vs StageLoss 不一致: val={val_rel}, adj={adj_rel}')
    return dict(value_rel=val_rel, adjoint_rel=adj_rel, val_ours=float(val_ours.detach()), val_ref=float(val_ref.detach()))


def run_p0_single(data, key, level, pair):
    """小尺度 48 训练炮累积 FP32 原始梯度（水层 37 行冻结），返回数组与资源元数据。"""
    bs, segments = pair
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    outside = cuda_memory_snapshot()['nonallocator_bytes']
    t0 = time.perf_counter()

    vp = data['data']['start']
    net = make_network('grid', 'cuda:0', shape=vp.shape, water_rows=WATER_SMALL, center_sediment=False)
    prop, _ = operator(
        data['case'], vp, data['pulse'], 20, 'cuda:0',
        network=net, cfg=S3_CFG, stage=S3_ST, bounds=data['bounds'],
    )
    param = next(net.parameters())
    mask = torch.as_tensor(data['mask'], device='cuda')
    taper = torch.as_tensor(data['taper'], device='cuda')
    ws = small_misfit(mask) if level != 'F0' else None

    total = 0.0
    band_total = None
    max_rel = 0.0
    st_check = None
    n_shots = data['obs'].shape[0]
    require(n_shots == 48 and n_shots % bs == 0, f'小尺度批大小不整除: {n_shots}, {bs}')

    for n, ix in enumerate(np.arange(n_shots).reshape(-1, bs)):
        pred = prop.forward(shot_index=ix, checkpoint_segments=segments)['p']
        require(prop.last_run_info.step_ratio == 1, 'P0 CFL 违反')
        if n == 0:
            np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(), vp)
            np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(), data['case']['rho'])
        obs = torch.as_tensor(data['obs'][ix], device='cuda')
        syn = (pred - torch.as_tensor(data['direct'][ix], device='cuda')) * taper
        active = mask[ix]
        require(int((active & (obs.abs().amax(1) == 0)).sum()) == 0, 'P0 存在静音道')
        if n == 0 and level == 'F3':
            st_check = check_p0_f3_stageloss(data, pred, obs, active, ix, ws)
            print(now(), 'P0 F3 StageLoss check:', st_check, flush=True)
        loss, bl, rel = eval_objective(level, ws, syn, obs, active, ix, DT_SMALL)
        loss.backward()
        total += float(loss.detach())
        if bl is not None:
            band_total = bl if band_total is None else (band_total + bl)
        max_rel = max(max_rel, rel)
        snap = cuda_memory_snapshot()
        outside = max(outside, snap['nonallocator_bytes'])
        del pred, syn, obs, loss

    torch.cuda.synchronize()
    g_raw = param.grad.detach().cpu().numpy().copy()
    require(
        g_raw.shape == (221, 601) and g_raw.dtype == np.float32
        and np.isfinite(g_raw).all() and not g_raw[:WATER_SMALL].any() and norm(g_raw) > 0,
        f'P0 梯度异常 {key}',
    )
    require(np.isfinite(total) and total > 0 and max_rel <= 1e-5, f'P0 损失或 Sinkhorn 异常 {key}: {total}, {max_rel}')
    arrays = dict(
        g_raw=g_raw,
        loss=np.array(total, dtype=np.float64),
        train_indices=np.asarray(data['ids'] - 1, dtype=np.int64),
    )
    rec = dict(
        key=key,
        phase='P0',
        level=level,
        objective=P0_NAMES[level],
        pair=list(pair),
        loss=total,
        band_losses=band_total.tolist() if band_total is not None else None,
        valid_traces=int(data['mask'].sum()),
        seconds=time.perf_counter() - t0,
        peak_bytes=outside + snap['peak_reserved_bytes'],
        peak_allocated=snap['peak_allocated_bytes'],
        uuid=os.environ['CUDA_VISIBLE_DEVICES'],
        sinkhorn_max_relative=max_rel if level in ('F3b', 'F4') else None,
        stageloss_check=st_check,
    )
    return arrays, rec


# ── P1：全尺寸 17 × 3.5 km 固定 Jacobian 非线性分离（E3）──
def precompute_full_forward(data):
    """在 beta in {0.0, 0.5, 1.0} 上执行纯正演（no_grad, ckpt=0），返回预处理散射压力 d_beta 与 SHA-256。"""
    t0 = time.perf_counter()
    d_fields = {}
    digests = {}
    taper = torch.as_tensor(data['taper'], device='cuda')
    for beta in P1_BETAS:
        bk = e.beta_key(beta)
        vp = V_FULL[bk]
        prop, _ = operator(
            data['case'], vp, data['pulse'], 32, 'cuda:0',
            trainable=False, cfg=CFG_FULL, stage=ST_FULL, bounds=data['bounds'],
        )
        arr = np.empty_like(data['obs'], dtype=np.float32)
        with torch.no_grad():
            for n, ix in enumerate(np.arange(72).reshape(-1, 2)):
                pred = prop.forward(shot_index=ix, checkpoint_segments=0)['p']
                require(prop.last_run_info.step_ratio == 1, 'P1 forward CFL')
                if n == 0:
                    np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(), vp)
                    np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(), data['case']['rho'])
                syn = (pred - torch.as_tensor(data['direct'][ix], device='cuda')) * taper
                arr[ix] = syn.cpu().numpy()
                del pred, syn
        require(np.isfinite(arr).all(), f'P1 forward 非有限 {bk}')
        d_fields[bk] = arr
        digests[bk] = hashlib.sha256(arr.tobytes()).hexdigest()
        del prop
        clean()
    return d_fields, digests, time.perf_counter() - t0


def compute_p1_adjoint_sources(data, d_fields, obj_name):
    """对 beta in {0.0, 0.5, 1.0} 计算数据空间伴随源 q_beta 与详细相关性/能量统计。"""
    t0 = time.perf_counter()
    mask_gpu = torch.as_tensor(data['mask'], device='cuda')
    ws = d.misfit(mask_gpu, None) if obj_name != 'L2' else None
    qs = {}
    meta_by_beta = {}
    for beta in P1_BETAS:
        bk = e.beta_key(beta)
        q_all = np.zeros_like(d_fields[bk], dtype=np.float32)
        total = 0.0
        btot = None
        mrel = 0.0
        for ix in np.arange(72).reshape(-1, 2):
            syn_b = torch.as_tensor(d_fields[bk][ix], device='cuda').requires_grad_(True)
            obs_b = torch.as_tensor(data['obs'][ix], device='cuda')
            active = mask_gpu[ix]
            loss, bl, rel = eval_objective(obj_name, ws, syn_b, obs_b, active, ix, DT_FULL)
            q_b = torch.autograd.grad(loss, syn_b)[0].detach()
            require(torch.isfinite(q_b).all(), f'P1 q 非有限 {obj_name} {bk}')
            q_all[ix] = q_b.cpu().numpy()
            total += float(loss.detach())
            if bl is not None:
                btot = bl if btot is None else (btot + bl)
            mrel = max(mrel, rel)
            del syn_b, obs_b, loss, q_b
        inactive = ~data['mask']
        require(float(np.abs(q_all.transpose(0, 2, 1)[inactive]).max()) == 0.0, f'非活动道 q 非零 {obj_name} {bk}')
        require(np.isfinite(total) and total > 0 and mrel <= 1e-5, f'P1 伴随源损失/收敛异常 {obj_name} {bk}')
        qs[bk] = q_all
        meta_by_beta[bk] = dict(
            beta=beta,
            loss=total,
            band_losses=btot.tolist() if btot is not None else None,
            sinkhorn_max_relative=mrel if obj_name == 'WS-dUOT' else None,
        )
    clean()

    # 计算数据空间伴随源统计（FP64）
    mask = data['mask']  # (72, 341)
    offsets = data['offsets']  # (72, 341)
    sx_m = data['case']['source_x'][:, None] * 25.0
    rx_m = data['case']['receiver_x'][None, :] * 25.0
    mid_m = 0.5 * (sx_m + rx_m)
    t_s = np.arange(NT_FULL, dtype=np.float64) * DT_FULL

    # 提取有效道 [n_valid, NT] 加速统计并严格限定于 14,368 有效道
    q0_v = qs[e.beta_key(0.0)].transpose(0, 2, 1)[mask].astype(np.float64)
    off_v = offsets[mask]
    mid_v = mid_m[mask]
    sx_v = np.broadcast_to(sx_m, mask.shape)[mask]
    require(q0_v.shape == (14368, NT_FULL), 'P1 有效道数异常')

    win_masks = [(t_s >= lo) & (t_s < hi) for lo, hi in TIME_WINDOWS_FULL]
    require(sum(int(m.sum()) for m in win_masks) == NT_FULL, '时间窗覆盖不完整')

    off_groups = {
        '0-1km': (off_v >= 0.0) & (off_v <= 1000.0),
        '1-2.5km': (off_v > 1000.0) & (off_v <= 2500.0),
        '2.5-4.5km': (off_v > 2500.0) & (off_v <= 4500.0),
        '4.5-6km': (off_v > 4500.0) & (off_v <= 6000.0),
    }
    flank_groups = {
        'mid_0_4km': mid_v <= 4000.0,
        'mid_0_8km': mid_v <= 8000.0,
        'mid_gt8km': mid_v > 8000.0,
        'shot_0_4km': sx_v <= 4000.0,
        'shot_0_8km': sx_v <= 8000.0,
        'shot_gt8km': sx_v > 8000.0,
    }

    e0_tot = float(np.sum(q0_v * q0_v))
    e0_win = [float(np.sum(q0_v[:, wm] ** 2)) for wm in win_masks]
    e0_off = {k: float(np.sum(q0_v[gm] ** 2)) for k, gm in off_groups.items()}
    e0_flk = {k: float(np.sum(q0_v[gm] ** 2)) for k, gm in flank_groups.items()}

    stats = {}
    for beta in P1_BETAS:
        bk = e.beta_key(beta)
        qb_v = qs[bk].transpose(0, 2, 1)[mask].astype(np.float64)
        eb_tot = float(np.sum(qb_v * qb_v))
        diff_tot = float(np.sum((qb_v - q0_v) ** 2))
        dot_tot = float(np.sum(qb_v * q0_v))
        windows_out = []
        for label, wm, e0w in zip(TIME_WINDOW_LABELS, win_masks, e0_win):
            qa_w = qb_v[:, wm]
            q0_w = q0_v[:, wm]
            ebw = float(np.sum(qa_w * qa_w))
            dot_w = float(np.sum(qa_w * q0_w))
            windows_out.append(dict(
                window=label,
                energy=ebw,
                energy_share=div(ebw, eb_tot),
                energy_ratio_vs_q0=div(ebw, e0w),
                cos_vs_q0=div(dot_w, math.sqrt(ebw * e0w)) if (ebw > 0 and e0w > 0) else None,
            ))
        off_out = {}
        for k, gm in off_groups.items():
            ebg = float(np.sum(qb_v[gm] ** 2))
            dot_g = float(np.sum(qb_v[gm] * q0_v[gm]))
            off_out[k] = dict(
                n_traces=int(gm.sum()),
                energy_share=div(ebg, eb_tot),
                energy_ratio_vs_q0=div(ebg, e0_off[k]),
                cos_vs_q0=div(dot_g, math.sqrt(ebg * e0_off[k])) if (ebg > 0 and e0_off[k] > 0) else None,
            )
        flk_out = {}
        for k, gm in flank_groups.items():
            ebg = float(np.sum(qb_v[gm] ** 2))
            dot_g = float(np.sum(qb_v[gm] * q0_v[gm]))
            dif_g = float(np.sum((qb_v[gm] - q0_v[gm]) ** 2))
            flk_out[k] = dict(
                n_traces=int(gm.sum()),
                energy_share=div(ebg, eb_tot),
                energy_ratio_vs_q0=div(ebg, e0_flk[k]),
                cos_vs_q0=div(dot_g, math.sqrt(ebg * e0_flk[k])) if (ebg > 0 and e0_flk[k] > 0) else None,
                rel_l2_vs_q0=div(math.sqrt(dif_g), math.sqrt(e0_flk[k])) if e0_flk[k] > 0 else None,
            )
        stats[bk] = dict(
            **meta_by_beta[bk],
            total_energy=eb_tot,
            norm=math.sqrt(eb_tot),
            norm_ratio_vs_q0=div(math.sqrt(eb_tot), math.sqrt(e0_tot)),
            cos_vs_q0=div(dot_tot, math.sqrt(eb_tot * e0_tot)),
            rel_l2_vs_q0=div(math.sqrt(diff_tot), math.sqrt(e0_tot)),
            windows=windows_out,
            offsets=off_out,
            flanks=flk_out,
        )
    return qs, dict(objective=obj_name, seconds=time.perf_counter() - t0, uuid=os.environ['CUDA_VISIBLE_DEVICES'], by_beta=stats)


def run_p1_vjp(data, obj_name, a_beta, b_beta, q_b_np, pair):
    """在模型 v_a 上构造可微前向输出 syn_a = F(v_a) 并调用 syn_a.backward(q_b) 精确求 J_a^T q_b。"""
    key = vjp_key(obj_name, a_beta, b_beta)
    bs, segments = pair
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    outside = cuda_memory_snapshot()['nonallocator_bytes']
    t0 = time.perf_counter()

    ak = e.beta_key(a_beta)
    vp = V_FULL[ak]
    net = make_network('grid', 'cuda:0', shape=vp.shape, water_rows=WATER_FULL, center_sediment=False)
    prop, _ = operator(
        data['case'], vp, data['pulse'], 32, 'cuda:0',
        network=net, cfg=CFG_FULL, stage=ST_FULL, bounds=data['bounds'],
    )
    param = next(net.parameters())
    taper = torch.as_tensor(data['taper'], device='cuda')

    for n, ix in enumerate(np.arange(72).reshape(-1, bs)):
        pred = prop.forward(shot_index=ix, checkpoint_segments=segments)['p']
        require(prop.last_run_info.step_ratio == 1, 'P1 VJP CFL')
        if n == 0:
            np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(), vp)
            np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(), data['case']['rho'])
        syn = (pred - torch.as_tensor(data['direct'][ix], device='cuda')) * taper
        q_batch = torch.as_tensor(q_b_np[ix], device='cuda')
        syn.backward(q_batch)
        snap = cuda_memory_snapshot()
        outside = max(outside, snap['nonallocator_bytes'])
        del pred, syn, q_batch

    torch.cuda.synchronize()
    g_raw = param.grad.detach().cpu().numpy().copy()
    require(
        g_raw.shape == TRUE_FULL.shape and g_raw.dtype == np.float32
        and np.isfinite(g_raw).all() and not g_raw[:WATER_FULL].any() and norm(g_raw) > 0,
        f'P1 VJP 梯度异常 {key}',
    )
    arrays = dict(g_raw=g_raw, train_indices=np.array(TRAIN_FULL, dtype=np.int64))
    rec = dict(
        key=key,
        phase='P1',
        objective=obj_name,
        a_beta=a_beta,
        b_beta=b_beta,
        pair=list(pair),
        valid_traces=14368,
        seconds=time.perf_counter() - t0,
        peak_bytes=outside + snap['peak_reserved_bytes'],
        peak_allocated=snap['peak_allocated_bytes'],
        uuid=os.environ['CUDA_VISIBLE_DEVICES'],
    )
    return arrays, rec


def worker(gpu_idx):
    cfg = read_json(R / 'inputs.json')
    bind(cfg['cards'][str(gpu_idx)]['uuid'])
    print(now(), f'GPU {gpu_idx}', os.getpid(), os.environ['CUDA_VISIBLE_DEVICES'], flush=True)

    # ── GPU 0 先执行全部 P0（6 组小尺度 F0–F4）──
    if gpu_idx == 0:
        print(now(), 'GPU 0 loading small-scale frozen_56shot (48 train shots)', flush=True)
        small_data = load_small_training()
        for key, level in P0_TASKS:
            print(now(), 'BEGIN', key, flush=True)
            t_start = time.perf_counter()
            fallback = None
            try:
                arr, meta = run_p0_single(small_data, key, level, [2, 1])
            except torch.cuda.OutOfMemoryError as exc:
                fallback = dict(reason=str(exc), pair=[2, 1])
                print(now(), 'OOM', key, fallback, flush=True)
                clean()
                arr, meta = run_p0_single(small_data, key, level, [12, 16])
            clean()
            path = G / (key + '.npz')
            save_npz(path, **arr)
            meta.update(sha256=sha256(path), fallback=fallback, finished=now(), wall_s=time.perf_counter() - t_start)
            save_json(G / (key + '.json'), meta)
            print(now(), 'DONE', key, f"{meta['seconds']:.2f}s", f"loss={meta['loss']:.6g}", f"peak={meta['peak_bytes']/1e9:.2f}GB", flush=True)
            del arr
        del small_data
        clean()

    # ── 双卡分别执行 P1 对应目标的预演、伴随源与 VJP 交叉反传 ──
    objs = ['L2', 'CW-L2'] if gpu_idx == 0 else ['MW-L2', 'WS-dUOT']
    print(now(), f'GPU {gpu_idx} loading full-scale 6 km (72 train shots) for {objs}', flush=True)
    full_data = e.training()
    d_fields, d_digests, fwd_s = precompute_full_forward(full_data)
    save_json(
        G / f'P1_forward_gpu{gpu_idx}.json',
        dict(gpu=gpu_idx, uuid=os.environ['CUDA_VISIBLE_DEVICES'], seconds=fwd_s, sha256=d_digests, finished=now()),
    )
    print(now(), f'GPU {gpu_idx} forward precompute done in {fwd_s:.2f}s:', d_digests, flush=True)

    for obj_name in objs:
        print(now(), f'GPU {gpu_idx} computing adjoint sources for {obj_name}', flush=True)
        qs, adj_stats = compute_p1_adjoint_sources(full_data, d_fields, obj_name)
        safe = obj_name.replace('-', '_')
        save_json(G / f'P1_adjstats_{safe}.json', adj_stats)
        print(
            now(), f'GPU {gpu_idx} adjoint stats {obj_name} ({adj_stats["seconds"]:.2f}s):',
            {bk: (round(v['loss'], 6), round(v['cos_vs_q0'], 6)) for bk, v in adj_stats['by_beta'].items()},
            flush=True,
        )
        for a_beta, b_beta in p1_pairs(obj_name):
            key = vjp_key(obj_name, a_beta, b_beta)
            bk = e.beta_key(b_beta)
            print(now(), 'BEGIN', key, flush=True)
            t_start = time.perf_counter()
            fallback = None
            try:
                arr, meta = run_p1_vjp(full_data, obj_name, a_beta, b_beta, qs[bk], [2, 1])
            except torch.cuda.OutOfMemoryError as exc:
                fallback = dict(reason=str(exc), pair=[2, 1])
                print(now(), 'OOM', key, fallback, flush=True)
                clean()
                arr, meta = run_p1_vjp(full_data, obj_name, a_beta, b_beta, qs[bk], [12, 8])
            clean()
            path = G / (key + '.npz')
            save_npz(path, **arr)
            meta.update(
                sha256=sha256(path),
                fallback=fallback,
                loss_b=adj_stats['by_beta'][bk]['loss'],
                finished=now(),
                wall_s=time.perf_counter() - t_start,
            )
            save_json(G / (key + '.json'), meta)
            print(now(), 'DONE', key, f"{meta['seconds']:.2f}s", f"peak={meta['peak_bytes']/1e9:.2f}GB", flush=True)
            del arr
        del qs
        clean()
    del d_fields, full_data
    clean()
    print(now(), f'GPU {gpu_idx} ALL DONE', flush=True)


def prepare():
    preflight, _ = verify_preflight()
    cards = hardware()
    ws_small = small_ws_params()
    versions = {k: version(k) for k in ['torch', 'deepwave', 'numpy', 'scipy', 'matplotlib']}
    require(versions == e.DI['versions'], f'Python 包版本变化: {versions} vs {e.DI["versions"]}')
    src = sorted([*D.glob('*.py'), D / 'env.sh'])
    save_json(
        R / 'inputs.json',
        dict(
            started=now(),
            pid=os.getpid(),
            host='titan',
            cards=cards,
            seed=1234,
            tf32=False,
            allocator=os.environ['PYTORCH_CUDA_ALLOC_CONF'],
            p0=dict(
                frozen=str(FROZEN_SMALL),
                config=str(S3_CFG_PATH),
                stage='stage_1a_low',
                band_hz=S3_ST['band_hz'],
                dt_s=DT_SMALL,
                nt=NT_SMALL,
                water_rows=WATER_SMALL,
                vp_bounds=list(BOUNDS_SMALL),
                pml=S3_CFG['pml'],
                preprocessing=S3_CFG['preprocessing'],
                grad_sigma_zx=S3_ST['grad_sigma_zx'],
                frequencies=list(FREQ_SMALL),
                ws_bands=ws_small,
                tasks=P0_TASKS,
                s3_gate_losses=preflight['s3_gate_losses'],
            ),
            p1=dict(
                frozen=str(FROZEN_FULL),
                band=ST_FULL['file'],
                dt_s=DT_FULL,
                nt=NT_FULL,
                water_rows=WATER_FULL,
                vp_bounds=[900, 4800],
                pml=CFG_FULL['pml'],
                preprocessing=CFG_FULL['preprocessing'],
                betas=P1_BETAS,
                objectives=P1_OBJECTIVES,
                ws_bands=BANDS_FULL,
                pairs={k: p1_pairs(k) for k in P1_OBJECTIVES},
                ref_meta=preflight['p1_ref_meta'],
                beta_models_sha256=preflight['beta_models_sha256'],
                oracle_sha256=preflight['oracle_sha256'],
            ),
            small_hashes=preflight['small_hashes'],
            locked_full=preflight['locked_full'],
            source_sha256={str(p): sha256(p) for p in src},
            versions=versions,
            python=sys.executable,
            git=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        ),
    )
    return cards


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    R.mkdir(parents=True, exist_ok=True)
    G.mkdir(parents=True, exist_ok=True)
    with (LOGS / 'run.lock').open('x') as f:
        f.write(str(os.getpid()))
    require(not any(G.iterdir()) and not any(R.iterdir()), '拒绝覆盖已有 Stage F 结果')
    start = time.perf_counter()
    status = dict(pid=os.getpid(), started=now(), status='preflight')
    save_json(R / 'status.json', status)
    try:
        cards = prepare()
        jobs = []
        for i in (0, 1):
            with (LOGS / f'gpu{i}.log').open('x') as log:
                jobs.append(
                    subprocess.Popen(
                        [sys.executable, '-B', str(D / 'run_stage_f.py'), str(i)],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=cards[i]['uuid']),
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        status.update(pids=[x.pid for x in jobs], status='running')
        save_json(R / 'status.json', status)
        print(now(), status, flush=True)
        status.update(exit_codes=[x.wait() for x in jobs], gpu_finished=now(), through_gpu_s=time.perf_counter() - start)
        require(status['exit_codes'] == [0, 0], 'GPU worker 失败，见分卡日志')
        status.update(status='analysis')
        save_json(R / 'status.json', status)
        subprocess.run([sys.executable, '-B', str(D / 'analyze_stage_f.py')], check=True)
        status.update(status='completed')
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        status.update(finished=now(), wall_s=time.perf_counter() - start)
        save_json(R / 'status.json', status)
        print(now(), status, flush=True)


if __name__ == '__main__':
    main() if len(sys.argv) == 1 else worker(int(sys.argv[1]))
