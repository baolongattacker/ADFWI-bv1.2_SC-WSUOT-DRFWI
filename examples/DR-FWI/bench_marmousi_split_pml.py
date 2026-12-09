"""A10 显存与计算速度基准测试：对比 20m 旧 PML 与 20m/25m/12.5m split_pml（含 L2 与 WS-dUOT+CNN）。

每个配置在独立子进程中运行，避免显存碎片或 OOM 污染其他测试；支持双卡并行调度不同单卡测例。
不修改任何既有历史归档目录。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPT_DIR))

from ADFWI.dip import DIP_AcousticModel
from ADFWI.dip.model.CNN import CNN
from ADFWI.fwi.misfit.L2 import Misfit_waveform_L2
from ADFWI.fwi.misfit.ws_duot import Misfit_WS_dUOT
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator
from ADFWI.survey import Receiver, Source, Survey

OUT_DIR = SCRIPT_DIR / "data" / "marmousi_full_bench"


def make_ricker(nt: int, dt: float, f0: float, t0: float = 0.45) -> np.ndarray:
    t = np.arange(nt, dtype=np.float64) * dt
    arg = math.pi * f0 * (t - t0)
    return ((1.0 - 2.0 * arg * arg) * np.exp(-arg * arg)).astype(np.float32)


def build_synthetic_case(cfg: dict, n_shots: int, nt: int, device: str):
    nx, nz = cfg["nx"], cfg["nz"]
    dx, dz = cfg["dx"], cfg["dz"]
    dt = cfg["dt"]
    nabc = cfg["nabc"]
    abc_type = cfg["abc_type"]
    acq_z = cfg["acq_z"]
    n_rcv = cfg["n_rcv"]

    # 简单物理合理速度/密度场（速度在 [1028, 4700] 区间内，避免纯常数触发特殊优化）
    zz = np.linspace(0.0, 1.0, nz, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, nx, dtype=np.float32)[None, :]
    vp = (1500.0 + 3000.0 * zz + 150.0 * np.sin(6.0 * math.pi * xx) * np.sin(4.0 * math.pi * zz)).astype(np.float32)
    vp = np.clip(vp, cfg["vp_min"], cfg["vp_max"])
    rho = (1800.0 + 700.0 * zz + 0.0 * xx).astype(np.float32)

    src_x = np.rint(np.linspace(2, nx - 3, n_shots)).astype(int)
    rcv_x = np.rint(np.linspace(0, nx - 1, n_rcv)).astype(int)
    wav = make_ricker(nt, dt, cfg["f0"])

    source = Source(nt, dt, cfg["f0"])
    for ix in src_x:
        source.add_source(int(ix), acq_z, wav, "mt", np.eye(3))
    receiver = Receiver(nt, dt)
    receiver.add_receivers(rcv_x, np.full(len(rcv_x), acq_z, dtype=int), "pr")
    survey = Survey(source, receiver)

    if cfg["mode"] == "cnn_ws_duot":
        torch.manual_seed(1234)
        net = CNN((nz, nx), in_channels=[64, 64, 32], unit=1000, device=device).to(device)
        model = DIP_AcousticModel(
            0, 0, nx, nz, dx, dz,
            DIP_model_vp=net,
            reparameterization_strategy="vel_diff",
            reparameterization_inputs="random",
            vp_init=vp, rho_init=rho,
            vp_bound=[cfg["vp_min"], cfg["vp_max"]],
            auto_update_rho=False, auto_update_vp=False,
            free_surface=False, abc_type=abc_type, nabc=nabc, device=device,
        )
    else:
        model = AcousticModel(
            0, 0, nx, nz, dx, dz, vp, rho,
            vp_bound=[cfg["vp_min"], cfg["vp_max"]],
            vp_grad=True, auto_update_rho=False, auto_update_vp=False,
            free_surface=False, abc_type=abc_type, nabc=nabc, device=device,
        )

    prop = AcousticPropagator(model, survey, device=device)
    prop.boundary_condition(vmax=cfg["vp_max"])
    if abc_type.lower() == "pml" and cfg.get("pml_power", 2) != 2:
        power = cfg["pml_power"]
        length_m = (nabc - 1) * dx
        native_peak = -3.0 * cfg["vp_max"] * math.log(1e-6) / (2.0 * length_m)
        new_peak = -(power + 1.0) * cfg["vp_max"] * math.log(1e-6) / (2.0 * length_m)
        prop.damp = (prop.damp / native_peak).clamp(0.0, 1.0).pow(power / 2.0) * new_peak
    prop.record_velocity = False
    return model, prop


def run_worker(cfg: dict, device: str) -> dict:
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    bs = cfg["micro_batch"]
    nt = cfg["nt"]
    ckpt = cfg["ckpt"]
    n_rcv = cfg["n_rcv"]

    # 1) 短时间步热身（触发 TorchScript JIT 编译与 CUDA kernel 初始化，不污染峰值显存）
    nt_warm = min(128, nt)
    w_model, w_prop = build_synthetic_case(cfg, bs, nt_warm, device)
    w_opt = torch.optim.Adam(w_model.parameters(), lr=1e-4)
    w_obs = torch.zeros((bs, nt_warm, n_rcv), device=device, dtype=torch.float32)
    w_loss_fn = Misfit_waveform_L2(dt=cfg["dt"])
    w_opt.zero_grad(set_to_none=True)
    w_out = w_prop.forward(checkpoint_segments=min(ckpt, 4))["p"]
    w_loss_fn.forward(w_out, w_obs).backward()
    w_opt.step()
    del w_model, w_prop, w_opt, w_obs, w_out, w_loss_fn
    gc.collect()
    torch.cuda.empty_cache()

    # 2) 正式全 nt 测量：先测纯正演（no_grad），再测完整前向+反传+Adam
    model, prop = build_synthetic_case(cfg, bs, nt, device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    obs = torch.randn((bs, nt, n_rcv), device=device, dtype=torch.float32) * 1e-3

    if cfg["mode"] == "cnn_ws_duot":
        # 25 m 低频 3 Hz 典型 WS-dUOT 配置（与原 40 m 标定一致的物理时间尺度）
        time_bin = max(1, round(nt / 80))
        loss_fn = Misfit_WS_dUOT(
            cfg["dt"], frequencies=(2.0, 3.0, 4.0), J=6,
            epsilon=0.032, rho=0.81, time_bin=time_bin,
            chunk_size=128, max_iter=256, tolerance=1e-5,
            cache_observed=True, pre_trace_normalize=True,
        )
        # 预热观测散射缓存（正式训练每轮均命中缓存）
        with torch.no_grad():
            _ = loss_fn.forward(obs, obs)
    else:
        loss_fn = Misfit_waveform_L2(dt=cfg["dt"])

    # 2a) 纯正演测速（用于估算 prepare 数据生成耗时）
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        p_fwd = prop.forward(checkpoint_segments=0)["p"]
    torch.cuda.synchronize(device)
    fwd_s = time.perf_counter() - t0
    fwd_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    del p_fwd

    # 2b) 完整前向 + 反传 + Adam 单微批测速与峰值显存
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    fields = prop.forward(checkpoint_segments=ckpt)
    loss = loss_fn.forward(fields["p"], obs)
    loss.backward()
    opt.step()
    torch.cuda.synchronize(device)
    step_s = time.perf_counter() - t1

    alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
    loss_val = float(loss.detach().cpu())

    nx_ext = cfg["nx"] + 2 * cfg["nabc"]
    nz_ext = cfg["nz"] + 2 * cfg["nabc"]
    total_shots = cfg["total_shots"]
    n_mb_1gpu = math.ceil(total_shots / bs)
    # 2 GPU DDP: GPU 0 负责 ceil(total_shots/2) 炮
    shots_per_gpu = math.ceil(total_shots / 2)
    n_mb_2gpu = math.ceil(shots_per_gpu / bs)

    # 按有效炮数比例线性折算尾批（更接近真实耗时）与按整批折算（保守上界）
    est_1gpu_s = step_s * (total_shots / bs)
    est_2gpu_s = step_s * (shots_per_gpu / bs)
    est_2gpu_ceil_s = step_s * n_mb_2gpu

    return dict(
        name=cfg["name"],
        status="ok",
        device=device,
        gpu_name=torch.cuda.get_device_name(device),
        grid=f"{cfg['nx']}x{cfg['nz']}",
        ext_grid=f"{nx_ext}x{nz_ext}",
        ext_cells=nx_ext * nz_ext,
        abc_type=cfg["abc_type"],
        nabc=cfg["nabc"],
        nt=nt,
        dt_ms=cfg["dt"] * 1000.0,
        record_s=(nt - 1) * cfg["dt"],
        total_shots=total_shots,
        micro_batch=bs,
        ckpt=ckpt,
        mode=cfg["mode"],
        fwd_mb_s=round(fwd_s, 3),
        fwd_alloc_gb=round(fwd_alloc_gb, 3),
        step_mb_s=round(step_s, 3),
        peak_alloc_gb=round(alloc_gb, 3),
        peak_reserved_gb=round(res_gb, 3),
        est_1gpu_iter_s=round(est_1gpu_s, 2),
        est_2gpu_iter_s=round(est_2gpu_s, 2),
        est_2gpu_ceil_iter_s=round(est_2gpu_ceil_s, 2),
        n_mb_1gpu=n_mb_1gpu,
        n_mb_2gpu=n_mb_2gpu,
        loss_finite=bool(math.isfinite(loss_val)),
    )


CASES = [
    # --- Group 1: 20 m 裁剪模型基准（旧 PML 160 vs split_pml 32 / 40） ---
    dict(name="20m_old_pml160_bs20_ck12", nx=399, nz=151, dx=20.0, dz=20.0, dt=0.0015, nt=4000,
         abc_type="PML", nabc=160, pml_power=4, acq_z=4, n_rcv=200, total_shots=40,
         micro_batch=20, ckpt=12, f0=10.0, vp_min=1400.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="20m_split32_bs40_ck12", nx=399, nz=151, dx=20.0, dz=20.0, dt=0.0015, nt=4000,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=200, total_shots=40,
         micro_batch=40, ckpt=12, f0=10.0, vp_min=1400.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="20m_split32_bs40_ck16", nx=399, nz=151, dx=20.0, dz=20.0, dt=0.0015, nt=4000,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=200, total_shots=40,
         micro_batch=40, ckpt=16, f0=10.0, vp_min=1400.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="20m_split32_bs20_ck8", nx=399, nz=151, dx=20.0, dz=20.0, dt=0.0015, nt=4000,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=200, total_shots=40,
         micro_batch=20, ckpt=8, f0=10.0, vp_min=1400.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="20m_split40_bs40_ck16", nx=399, nz=151, dx=20.0, dz=20.0, dt=0.0015, nt=4000,
         abc_type="split_pml", nabc=40, acq_z=4, n_rcv=200, total_shots=40,
         micro_batch=40, ckpt=16, f0=10.0, vp_min=1400.0, vp_max=4800.0, mode="grid_l2"),

    # --- Group 2: 完整 25 m Marmousi-2（方案 B 去水层 681x121 & 方案 A 含水层 681x141） ---
    dict(name="25m_noW_10s_sp32_bs22_ck16_L2", nx=681, nz=121, dx=25.0, dz=25.0, dt=0.001875, nt=5334,
         abc_type="split_pml", nabc=32, acq_z=2, n_rcv=341, total_shots=85,
         micro_batch=22, ckpt=16, f0=5.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="25m_noW_10s_sp32_bs22_ck16_WS", nx=681, nz=121, dx=25.0, dz=25.0, dt=0.001875, nt=5334,
         abc_type="split_pml", nabc=32, acq_z=2, n_rcv=341, total_shots=85,
         micro_batch=22, ckpt=16, f0=5.0, vp_min=1000.0, vp_max=4800.0, mode="cnn_ws_duot"),
    dict(name="25m_noW_12s_sp32_bs22_ck24_L2", nx=681, nz=121, dx=25.0, dz=25.0, dt=0.001875, nt=6401,
         abc_type="split_pml", nabc=32, acq_z=2, n_rcv=341, total_shots=85,
         micro_batch=22, ckpt=24, f0=5.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="25m_noW_12s_sp32_bs43_ck32_L2", nx=681, nz=121, dx=25.0, dz=25.0, dt=0.001875, nt=6401,
         abc_type="split_pml", nabc=32, acq_z=2, n_rcv=341, total_shots=85,
         micro_batch=43, ckpt=32, f0=5.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="25m_withW_12s_sp32_bs22_ck24_L2", nx=681, nz=141, dx=25.0, dz=25.0, dt=0.001875, nt=6401,
         abc_type="split_pml", nabc=32, acq_z=2, n_rcv=341, total_shots=85,
         micro_batch=22, ckpt=24, f0=5.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),

    # --- Group 3: 完整 12.5 m Marmousi-2（方案 B 1361x241 & 方案 A 1361x281） ---
    dict(name="12.5m_noW_10s_sp32_bs11_ck32", nx=1361, nz=241, dx=12.5, dz=12.5, dt=0.0009375, nt=10667,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=341, total_shots=85,
         micro_batch=11, ckpt=32, f0=10.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="12.5m_noW_10s_sp32_bs15_ck48", nx=1361, nz=241, dx=12.5, dz=12.5, dt=0.0009375, nt=10667,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=341, total_shots=85,
         micro_batch=15, ckpt=48, f0=10.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="12.5m_noW_12s_sp32_bs8_ck32", nx=1361, nz=241, dx=12.5, dz=12.5, dt=0.0009375, nt=12801,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=341, total_shots=85,
         micro_batch=8, ckpt=32, f0=10.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="12.5m_noW_12s_sp32_bs11_ck48", nx=1361, nz=241, dx=12.5, dz=12.5, dt=0.0009375, nt=12801,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=341, total_shots=85,
         micro_batch=11, ckpt=48, f0=10.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="12.5m_noW_12s_sp40_bs8_ck32", nx=1361, nz=241, dx=12.5, dz=12.5, dt=0.0009375, nt=12801,
         abc_type="split_pml", nabc=40, acq_z=4, n_rcv=341, total_shots=85,
         micro_batch=8, ckpt=32, f0=10.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="12.5m_withW_12s_sp32_bs8_ck32", nx=1361, nz=281, dx=12.5, dz=12.5, dt=0.0009375, nt=12801,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=341, total_shots=85,
         micro_batch=8, ckpt=32, f0=10.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
    dict(name="12.5m_withW_12s_sp32_bs11_ck48", nx=1361, nz=281, dx=12.5, dz=12.5, dt=0.0009375, nt=12801,
         abc_type="split_pml", nabc=32, acq_z=4, n_rcv=341, total_shots=85,
         micro_batch=11, ckpt=48, f0=10.0, vp_min=1000.0, vp_max=4800.0, mode="grid_l2"),
]


def run_subprocess_case(idx: int, device: str) -> dict:
    cfg = CASES[idx]
    out_file = OUT_DIR / f"case_{idx:02d}_{cfg['name']}.json"
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--worker-idx", str(idx), "--device", device, "--out-file", str(out_file),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0 and out_file.is_file():
        return json.loads(out_file.read_text())
    err_tail = (proc.stderr or proc.stdout or "")[-600:]
    is_oom = "OutOfMemoryError" in err_tail or "CUDA out of memory" in err_tail
    res = dict(
        name=cfg["name"],
        status="OOM" if is_oom else f"ERR({proc.returncode})",
        device=device,
        grid=f"{cfg['nx']}x{cfg['nz']}",
        abc_type=cfg["abc_type"],
        nabc=cfg["nabc"],
        nt=cfg["nt"],
        micro_batch=cfg["micro_batch"],
        ckpt=cfg["ckpt"],
        mode=cfg["mode"],
        error_tail=err_tail.strip(),
    )
    out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-idx", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_idx is not None:
        res = run_worker(CASES[args.worker_idx], args.device)
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(max(1, min(n_gpu, 2)))]
    print(f"[bench] 共 {len(CASES)} 项，使用 {devices} 独立子进程测速...", flush=True)

    # 简单队列：每个 GPU 串行跑分配给自己的测例，保证每卡独占无干扰
    buckets = [[] for _ in devices]
    for i in range(len(CASES)):
        buckets[i % len(devices)].append(i)

    results = {}
    t_all = time.perf_counter()

    def run_bucket(dev, indices):
        out = []
        for idx in indices:
            r = run_subprocess_case(idx, dev)
            if r["status"] == "ok":
                print(
                    f"[OK ] {r['name']:34s} | {r['ext_grid']:10s} | bs={r['micro_batch']:2d} ck={r['ckpt']:2d} | "
                    f"alloc={r['peak_alloc_gb']:5.2f}GB res={r['peak_reserved_gb']:5.2f}GB | "
                    f"mb={r['step_mb_s']:6.2f}s | 1GPU={r['est_1gpu_iter_s']:6.1f}s/it | 2GPU={r['est_2gpu_iter_s']:6.1f}s/it",
                    flush=True,
                )
            else:
                print(f"[{r['status']:3s}] {r['name']:34s} | bs={r['micro_batch']:2d} ck={r['ckpt']:2d} | {dev}", flush=True)
            out.append((idx, r))
        return out

    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        futs = [ex.submit(run_bucket, dev, idxs) for dev, idxs in zip(devices, buckets)]
        for fut in as_completed(futs):
            for idx, r in fut.result():
                results[idx] = r

    ordered = [results[i] for i in range(len(CASES))]
    summary = dict(
        total_wall_seconds=round(time.perf_counter() - t_all, 1),
        devices=devices,
        results=ordered,
    )
    (OUT_DIR / "bench_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[bench] 全部完成，总耗时 {summary['total_wall_seconds']:.1f} s -> {OUT_DIR / 'bench_results.json'}", flush=True)


if __name__ == "__main__":
    main()
