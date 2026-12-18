"""Stage-P2a 双卡 A10 调度与 21 次纯波场分时窗 VJP 反传脚本。"""
from common_p2a import *


def precompute_raw_forward(data, model_keys):
    """在指定模型上执行纯正演（no_grad, ckpt=0），返回原始波场 pred_raw 与预处理散射场 SHA-256。"""
    t0 = time.perf_counter()
    preds = {}
    pred_digests = {}
    syn_digests = {}
    taper = torch.as_tensor(data['taper'], device='cuda')
    for mk in model_keys:
        vp = V_FULL[mk]
        prop, _ = operator(
            data['case'], vp, data['pulse'], 32, 'cuda:0',
            trainable=False, cfg=CFG_FULL, stage=ST_FULL, bounds=data['bounds'],
        )
        pred_arr = np.empty_like(data['obs'], dtype=np.float32)
        syn_arr = np.empty_like(data['obs'], dtype=np.float32)
        with torch.no_grad():
            for n, ix in enumerate(np.arange(72).reshape(-1, 2)):
                pred = prop.forward(shot_index=ix, checkpoint_segments=0)['p']
                require(prop.last_run_info.step_ratio == 1, f'P2a forward CFL violation: {mk}')
                if n == 0:
                    np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(), vp)
                    np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(), data['case']['rho'])
                syn = (pred - torch.as_tensor(data['direct'][ix], device='cuda')) * taper
                pred_arr[ix] = pred.cpu().numpy()
                syn_arr[ix] = syn.cpu().numpy()
                del pred, syn
        require(np.isfinite(pred_arr).all() and np.isfinite(syn_arr).all(), f'P2a forward 非有限: {mk}')
        preds[mk] = pred_arr
        pred_digests[mk] = hashlib.sha256(pred_arr.tobytes()).hexdigest()
        syn_digests[mk] = hashlib.sha256(syn_arr.tobytes()).hexdigest()
        del prop, syn_arr
        clean()
    return preds, pred_digests, syn_digests, time.perf_counter() - t0


def _window_energy_stats(q_arr, mask):
    """在 14,368 有效道上计算 3 主时窗与 5 细时窗（及 8.5–9.0 s 末端窗区）的能量占比（FP64）。"""
    q_v = q_arr.transpose(0, 2, 1)[mask].astype(np.float64)
    require(q_v.shape == (14368, NT_FULL), f'有效道数异常: {q_v.shape}')
    e_tot = float(np.sum(q_v * q_v))
    require(e_tot > 0.0 and np.isfinite(e_tot), '伴随源总能量异常')

    w3 = {}
    share_sum = 0.0
    for wk in WINDOW_KEYS:
        wm = WINDOW_MASKS[wk]
        ew = float(np.sum(q_v[:, wm] ** 2))
        sh = ew / e_tot
        share_sum += sh
        w3[wk] = dict(label=WINDOW_LABELS[wk], energy=ew, share=sh, norm=math.sqrt(ew))
    require(abs(share_sum - 1.0) < 1e-12, f'三窗能量占比未闭合: {share_sum}')

    fine_specs = [
        ('0–2 s', (T_AXIS >= 0.0) & (T_AXIS < 2.0)),
        ('2–4 s', (T_AXIS >= 2.0) & (T_AXIS < 4.0)),
        ('4–6 s', (T_AXIS >= 4.0) & (T_AXIS < 6.0)),
        ('6–8 s', (T_AXIS >= 6.0) & (T_AXIS < 8.0)),
        ('8–9 s', T_AXIS >= 8.0),
    ]
    w5 = {}
    for lab, wm in fine_specs:
        ew = float(np.sum(q_v[:, wm] ** 2))
        w5[lab] = dict(energy=ew, share=ew / e_tot)

    taper_zone = T_AXIS >= 8.5
    e_tz = float(np.sum(q_v[:, taper_zone] ** 2))
    return dict(
        total_energy=e_tot,
        total_norm=math.sqrt(e_tot),
        windows_3=w3,
        windows_5=w5,
        taper_zone_8p5_9p0=dict(energy=e_tz, share=e_tz / e_tot),
        share_sum_closure_err=abs(share_sum - 1.0),
    )


def compute_adjoint_source_vjp_entry(data, pred_raw, obj_name, adj_model, adj_id):
    """经完整数据预处理链（扣直达波 + 0.5 s 末端窗）反向传播至波动方程 VJP 入口，输出 q_pred 及对比统计。"""
    t0 = time.perf_counter()
    mask_gpu = torch.as_tensor(data['mask'], device='cuda')
    taper_gpu = torch.as_tensor(data['taper'], device='cuda')
    ws = d.misfit(mask_gpu, None) if obj_name != 'L2' else None

    q_pred_all = np.zeros_like(pred_raw, dtype=np.float32)
    q_syn_all = np.zeros_like(pred_raw, dtype=np.float32)
    total_loss = 0.0
    band_total = None
    max_rel = 0.0
    max_chain_err = 0.0

    for ix in np.arange(72).reshape(-1, 2):
        pred_b = torch.as_tensor(pred_raw[ix], device='cuda').requires_grad_(True)
        direct_b = torch.as_tensor(data['direct'][ix], device='cuda')
        syn_b = (pred_b - direct_b) * taper_gpu
        obs_b = torch.as_tensor(data['obs'][ix], device='cuda')
        active = mask_gpu[ix]
        loss, bl, rel = f.eval_objective(obj_name, ws, syn_b, obs_b, active, ix, DT_FULL)
        q_pred_b, q_syn_b = torch.autograd.grad(loss, (pred_b, syn_b))
        q_pred_b = q_pred_b.detach()
        q_syn_b = q_syn_b.detach()
        require(torch.isfinite(q_pred_b).all() and torch.isfinite(q_syn_b).all(), f'伴随源非有限: {adj_id}')
        # 严格核对链式法则：q_pred == q_syn * taper
        expected = q_syn_b * taper_gpu
        chain_err = float(
            torch.linalg.vector_norm((q_pred_b - expected).double())
            / max(float(torch.linalg.vector_norm(expected.double())), 1e-30)
        )
        max_chain_err = max(max_chain_err, chain_err)
        q_pred_all[ix] = q_pred_b.cpu().numpy()
        q_syn_all[ix] = q_syn_b.cpu().numpy()
        total_loss += float(loss.detach())
        if bl is not None:
            band_total = bl if band_total is None else (band_total + bl)
        max_rel = max(max_rel, rel)
        del pred_b, direct_b, syn_b, obs_b, loss, q_pred_b, q_syn_b, expected

    require(max_chain_err < 1e-6, f'预处理链反向传播校验失败 {adj_id}: {max_chain_err}')
    inactive = ~data['mask']
    require(float(np.abs(q_pred_all.transpose(0, 2, 1)[inactive]).max()) == 0.0, f'非活动道 q_pred 非零: {adj_id}')
    require(float(np.abs(q_syn_all.transpose(0, 2, 1)[inactive]).max()) == 0.0, f'非活动道 q_syn 非零: {adj_id}')
    require(np.isfinite(total_loss) and total_loss > 0.0 and max_rel <= 1e-5, f'损失或 Sinkhorn 异常: {adj_id}')

    # 校验三窗逐点精确相等 q_pred == q1 + q2 + q3
    q_splits = {}
    for wk in WINDOW_KEYS:
        arr = np.zeros_like(q_pred_all)
        arr[:, WINDOW_MASKS[wk], :] = q_pred_all[:, WINDOW_MASKS[wk], :]
        q_splits[wk] = arr
    q_sum = q_splits['w1'] + q_splits['w2'] + q_splits['w3']
    require(np.array_equal(q_sum, q_pred_all), f'伴随源三窗逐点加和不精确: {adj_id}')
    require(
        float(np.abs(q_splits['w1'] * q_splits['w2']).max()) == 0.0
        and float(np.abs(q_splits['w1'] * q_splits['w3']).max()) == 0.0
        and float(np.abs(q_splits['w2'] * q_splits['w3']).max()) == 0.0,
        f'伴随源三窗存在重叠: {adj_id}',
    )
    del q_sum

    stats_pred = _window_energy_stats(q_pred_all, data['mask'])
    stats_syn = _window_energy_stats(q_syn_all, data['mask'])
    del q_syn_all
    clean()

    meta = dict(
        adj_id=adj_id,
        objective=obj_name,
        adj_model=adj_model,
        loss=total_loss,
        band_losses=band_total.tolist() if band_total is not None else None,
        sinkhorn_max_relative=max_rel if obj_name == 'WS-dUOT' else None,
        preprocessing_chain_rel_err=max_chain_err,
        pointwise_split_exact=True,
        q_pred_sha256=hashlib.sha256(q_pred_all.tobytes()).hexdigest(),
        q_pred_stats=stats_pred,
        q_syn_pre_taper_stats=stats_syn,
        seconds=time.perf_counter() - t0,
        uuid=os.environ['CUDA_VISIBLE_DEVICES'],
        finished=now(),
    )
    del q_pred_all
    return q_splits, meta


def run_wavefield_vjp_window(data, gspec, wk, q_win_np, pair):
    """在 jac_model 上执行纯波场前向 pred = P(v_jac)，并于 VJP 入口调用 pred.backward(q_win)。"""
    key = task_key(gspec['group_id'], wk)
    bs, segments = pair
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    outside = cuda_memory_snapshot()['nonallocator_bytes']
    t0 = time.perf_counter()

    vp = V_FULL[gspec['jac_model']]
    net = make_network('grid', 'cuda:0', shape=vp.shape, water_rows=WATER_FULL, center_sediment=False)
    prop, _ = operator(
        data['case'], vp, data['pulse'], 32, 'cuda:0',
        network=net, cfg=CFG_FULL, stage=ST_FULL, bounds=data['bounds'],
    )
    param = next(net.parameters())

    for n, ix in enumerate(np.arange(72).reshape(-1, bs)):
        pred = prop.forward(shot_index=ix, checkpoint_segments=segments)['p']
        require(prop.last_run_info.step_ratio == 1, f'P2a VJP CFL violation: {key}')
        if n == 0:
            np.testing.assert_array_equal(prop.model.vp.detach().cpu().numpy(), vp)
            np.testing.assert_array_equal(prop.model.rho.detach().cpu().numpy(), data['case']['rho'])
        q_batch = torch.as_tensor(q_win_np[ix], device='cuda')
        pred.backward(q_batch)
        snap = cuda_memory_snapshot()
        outside = max(outside, snap['nonallocator_bytes'])
        del pred, q_batch

    torch.cuda.synchronize()
    g_raw = param.grad.detach().cpu().numpy().copy()
    require(
        g_raw.shape == TRUE_FULL.shape
        and g_raw.dtype == np.float32
        and np.isfinite(g_raw).all()
        and not g_raw[:WATER_FULL].any()
        and norm(g_raw) > 0.0,
        f'P2a 分窗梯度异常: {key}',
    )
    arrays = dict(g_raw=g_raw, train_indices=np.array(TRAIN_FULL, dtype=np.int64))
    rec = dict(
        key=key,
        group_id=gspec['group_id'],
        family=gspec['family'],
        label=gspec['label'],
        objective=gspec['objective'],
        jac_model=gspec['jac_model'],
        adj_model=gspec['adj_model'],
        adj_id=gspec['adj_id'],
        window=wk,
        window_label=WINDOW_LABELS[wk],
        pair=list(pair),
        valid_traces=14368,
        g_raw_l2=norm(g_raw),
        seconds=time.perf_counter() - t0,
        peak_bytes=outside + snap['peak_reserved_bytes'],
        peak_allocated=snap['peak_allocated_bytes'],
        uuid=os.environ['CUDA_VISIBLE_DEVICES'],
    )
    return arrays, rec


def worker(gpu_idx):
    cfg = read_json(R / 'inputs.json')
    bind(cfg['cards'][str(gpu_idx)]['uuid'])
    print(now(), f'GPU {gpu_idx} started pid={os.getpid()} uuid={os.environ["CUDA_VISIBLE_DEVICES"]}', flush=True)

    full_data = e.training()
    my_groups = [g for g in GROUPS if g['gpu'] == gpu_idx]
    fwd_models = list(dict.fromkeys(g['adj_model'] for g in my_groups))
    print(now(), f'GPU {gpu_idx} precomputing raw forward for {fwd_models}', flush=True)

    preds, pred_digests, syn_digests, fwd_s = precompute_raw_forward(full_data, fwd_models)
    # 校验 beta_000 / beta_100 与 Stage F 正演预处理压力逐比特一致
    sf_sha = cfg['stage_f_forward_sha256']
    for mk in fwd_models:
        if mk in sf_sha:
            require(
                syn_digests[mk] == sf_sha[mk],
                f'GPU {gpu_idx} {mk} 正演预处理压力与 Stage F 不一致: {syn_digests[mk]} vs {sf_sha[mk]}',
            )
    save_json(
        G / f'P2a_forward_gpu{gpu_idx}.json',
        dict(
            gpu=gpu_idx,
            uuid=os.environ['CUDA_VISIBLE_DEVICES'],
            models=fwd_models,
            seconds=fwd_s,
            pred_sha256=pred_digests,
            syn_sha256=syn_digests,
            finished=now(),
        ),
    )
    print(now(), f'GPU {gpu_idx} forward precompute done in {fwd_s:.2f}s', syn_digests, flush=True)

    # 按 adj_id 分组计算伴随源并立即执行对应的分窗 VJP，避免同时常驻多组大型 3D 伴随源张量
    adj_order = list(dict.fromkeys(g['adj_id'] for g in my_groups))
    for adj_id in adj_order:
        adj_groups = [g for g in my_groups if g['adj_id'] == adj_id]
        obj_name = adj_groups[0]['objective']
        adj_model = adj_groups[0]['adj_model']
        print(now(), f'GPU {gpu_idx} computing adjoint source {adj_id} ({obj_name} @ {adj_model})', flush=True)
        q_splits, adj_meta = compute_adjoint_source_vjp_entry(
            full_data, preds[adj_model], obj_name, adj_model, adj_id
        )
        save_json(G / f'P2a_adjstats_{adj_id}.json', adj_meta)
        p_sh = {k: round(v['share'], 4) for k, v in adj_meta['q_pred_stats']['windows_3'].items()}
        s_sh = {k: round(v['share'], 4) for k, v in adj_meta['q_syn_pre_taper_stats']['windows_3'].items()}
        print(
            now(),
            f'GPU {gpu_idx} adj {adj_id} done ({adj_meta["seconds"]:.2f}s) loss={adj_meta["loss"]:.6g}',
            f'q_pred_shares={p_sh} q_syn_shares={s_sh}',
            flush=True,
        )

        for gspec in adj_groups:
            gid = gspec['group_id']
            g_win_acc = np.zeros(TRUE_FULL.shape, dtype=np.float64)
            for wk in WINDOW_KEYS:
                key = task_key(gid, wk)
                print(now(), f'GPU {gpu_idx} BEGIN {key}', flush=True)
                t_start = time.perf_counter()
                fallback = None
                try:
                    arr, meta = run_wavefield_vjp_window(full_data, gspec, wk, q_splits[wk], [2, 1])
                except torch.cuda.OutOfMemoryError as exc:
                    fallback = dict(reason=str(exc), pair=[2, 1])
                    print(now(), f'GPU {gpu_idx} OOM {key}', fallback, flush=True)
                    clean()
                    arr, meta = run_wavefield_vjp_window(full_data, gspec, wk, q_splits[wk], [12, 8])
                clean()
                g_win_acc += arr['g_raw'].astype(np.float64)
                path = G / (key + '.npz')
                save_npz(path, **arr)
                meta.update(
                    sha256=sha256(path),
                    fallback=fallback,
                    finished=now(),
                    wall_s=time.perf_counter() - t_start,
                )
                save_json(G / (key + '.json'), meta)
                print(
                    now(),
                    f'GPU {gpu_idx} DONE {key} {meta["seconds"]:.2f}s peak={meta["peak_bytes"]/1e9:.2f}GB',
                    flush=True,
                )
                del arr

            # 在线核查三窗之和相对已存全窗参考梯度的线性闭合误差
            g_ref, _ = load_ref_grad(gspec['ref_npz'], gspec['ref_json'])
            rel_err = norm(g_win_acc - g_ref) / norm(g_ref)
            print(now(), f'GPU {gpu_idx} LINEAR CLOSURE {gid}: rel_l2_vs_saved={rel_err:.3e}', flush=True)
            require(rel_err < 1e-6, f'线性闭合门禁失败 {gid}: {rel_err}')

        del q_splits
        clean()

    del preds, full_data
    clean()
    print(now(), f'GPU {gpu_idx} ALL DONE', flush=True)


def prepare():
    preflight, _ = verify_preflight()
    cards = hardware()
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
            frozen=str(FROZEN_FULL),
            band=ST_FULL['file'],
            dt_s=DT_FULL,
            nt=NT_FULL,
            water_rows=WATER_FULL,
            vp_bounds=list(VP_BOUNDS),
            pml=CFG_FULL['pml'],
            preprocessing=CFG_FULL['preprocessing'],
            ws_bands=BANDS_FULL,
            windows=[dict(key=k, label=lab, t_lo=lo, t_hi=hi, n_samples=int(WINDOW_MASKS[k].sum()))
                     for k, lab, lo, hi in WINDOW_SPECS],
            window_application='post_preprocessing_vjp_entry_q_pred',
            groups=[
                dict(
                    group_id=g['group_id'],
                    family=g['family'],
                    label=g['label'],
                    objective=g['objective'],
                    jac_model=g['jac_model'],
                    adj_model=g['adj_model'],
                    adj_id=g['adj_id'],
                    eval_model=g['eval_model'],
                    gpu=g['gpu'],
                )
                for g in GROUPS
            ],
            stage_f_forward_sha256=preflight['stage_f_forward_sha256'],
            saved_adjoint_files=preflight['saved_adjoint_files'],
            adjoint_recompute_required=preflight['adjoint_recompute_required'],
            beta_models_sha256=preflight['beta_models_sha256'],
            oracle_sha256=preflight['oracle_sha256'],
            ref_meta=preflight['ref_meta'],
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
    with (LOGS / 'run.lock').open('x') as f_lock:
        f_lock.write(str(os.getpid()))
    require(not any(G.iterdir()) and not any(R.iterdir()), '拒绝覆盖已有 Stage-P2a 结果')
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
                        [sys.executable, '-B', str(D / 'run_p2a.py'), str(i)],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=cards[i]['uuid']),
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        status.update(pids=[x.pid for x in jobs], status='running')
        save_json(R / 'status.json', status)
        print(now(), status, flush=True)
        status.update(
            exit_codes=[x.wait() for x in jobs],
            gpu_finished=now(),
            through_gpu_s=time.perf_counter() - start,
        )
        require(status['exit_codes'] == [0, 0], 'GPU worker 失败，见分卡日志')
        status.update(status='gpu_completed')
    except BaseException as exc:
        status.update(status='failed', error=repr(exc))
        raise
    finally:
        status.update(finished=now(), wall_s=time.perf_counter() - start)
        save_json(R / 'status.json', status)
        print(now(), status, flush=True)


if __name__ == '__main__':
    main() if len(sys.argv) == 1 else worker(int(sys.argv[1]))
