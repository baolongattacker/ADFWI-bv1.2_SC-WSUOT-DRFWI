"""独立验收全宽 12.5 m Marmousi 的 CPML，依次检查小模型、参考收敛、波形、梯度和吞吐。"""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfilt
import torch

from ADFWI.fwi.misfit.L2 import Misfit_waveform_L2
from ADFWI.model import AcousticModel
from ADFWI.propagator import AcousticPropagator
from ADFWI.survey import Receiver, SeismicData, Source, Survey
from run_sc_wsuot_small import save_json, save_npz, sha256, wavelet


REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent / "data"
PILOT = ROOT / "marmousi_full_step2/step2-20261208-182557/pilot.npz"
DX, DT, VMAX = 12.5, .0009375, 4800.
BANDS = (11, 8, 3)


def propagator(vp, rho, pulse, shots, receivers, abc, cells, device, *, dt=DT, vmax=VMAX,
               trainable=False, dtype=torch.float32):
    """按物理格点 [x,z] 建立压力炮集算子，材料单位 m/s 和 kg/m³。"""
    nz, nx = vp.shape
    source = Source(len(pulse), dt, 6.)
    for x, z in shots:
        source.add_source(int(x), int(z), pulse, "mt", np.eye(3))
    receiver = Receiver(len(pulse), dt)
    receiver.add_receivers(receivers[:, 0], receivers[:, 1], "pr")
    model = AcousticModel(0, 0, nx, nz, DX, DX, vp, rho, vp_bound=[1000., VMAX],
                          vp_grad=trainable, auto_update_rho=False, auto_update_vp=False,
                          free_surface=False, abc_type=abc, nabc=cells, dtype=dtype, device=device)
    op = AcousticPropagator(model, Survey(source, receiver), device=device, dtype=dtype)
    op.boundary_condition(vmax=vmax)
    op.record_velocity = False
    return op


def predict(vp, rho, pulse, shots, receivers, abc, cells, device):
    """仅记录压力 [炮,时间,道]，检测非有限值并返回 CPU 数组。"""
    op = propagator(vp, rho, pulse, shots, receivers, abc, cells, device)
    with torch.no_grad():
        pressure = op.forward(checkpoint_segments=0)["p"].cpu().numpy()
    if not np.isfinite(pressure).all():
        raise ValueError(f"{abc} {cells} 压力含非有限值")
    return pressure


def rms(value):
    """以 FP64 累计波形或梯度的 RMS，保持输入单位。"""
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64))))


def rel(candidate, reference):
    """计算归一化 L2 差，输入同形同单位数组。"""
    return rms(candidate-reference) / max(rms(reference), 1.e-30)


def small_qc(out, device):
    """以无阻尼、全状态重算及加宽均匀介质对照验证新内核。"""
    nz, nx = 24, 38
    vp = np.linspace(1650., 2350., nz)[:, None] * np.ones(nx)
    rho = np.linspace(1800., 2200., nz)[:, None] * np.ones(nx)
    shots = np.array([[9, 3], [29, 9]])
    rec = np.column_stack((np.arange(1, nx, 4), np.full(len(range(1, nx, 4)), 4)))
    _, pulse = wavelet(192, DT, 14., t0=.07)

    def with_gradient(abc, segments, zero=False):
        op = propagator(vp, rho, pulse, shots, rec, abc, 12, device, trainable=True, dtype=torch.float64)
        op.record_velocity = True
        if zero and abc == "cpml":
            op.cpml_profiles = tuple(torch.stack((torch.zeros_like(c[0]), torch.ones_like(c[1]))) for c in op.cpml_profiles)
        if zero and abc == "split_pml":
            op.split_profiles = tuple(torch.zeros_like(c) for c in op.split_profiles)
        result = op.forward(checkpoint_segments=segments)
        result["p"].square().sum().backward()
        return {k: result[k].detach().cpu().numpy() for k in ("p", "u", "w")}, op.model.vp.grad.cpu().numpy()

    off, off_g = with_gradient("cpml", 0, True)
    reference, ref_g = with_gradient("split_pml", 0, True)
    full, full_g = with_gradient("cpml", 0)
    segments, segments_g = with_gradient("cpml", 4)
    result = dict(zero_damping={key: rel(off[key], reference[key]) for key in off},
                  zero_gradient_rel_l2=rel(off_g, ref_g),
                  checkpoint_max_trace_rel_l2=max(rel(full[key], segments[key]) for key in full),
                  checkpoint_gradient_rel_l2=rel(full_g, segments_g))

    # 12.5 m 均匀介质，源距顶界 50 m；宽参考的外沿回波在 3 s 后才返回。
    vp = np.full((61, 321), 2200., dtype=np.float32)
    rho = np.full_like(vp, 2000.)
    shots = np.array([[12, 4]])
    rec = np.array([[12, 10], [12, 35], [160, 4], [270, 4], [310, 4]])
    t, pulse = wavelet(3201, DT, 6., t0=.45)
    wide = propagator(vp, rho, pulse, shots, rec, "split_pml", 288, device, vmax=2200.)
    wide.split_profiles = tuple(torch.zeros_like(c) for c in wide.split_profiles)
    with torch.no_grad():
        reference = wide.forward(checkpoint_segments=0)["p"].cpu().numpy()
    del wide
    candidate = predict(vp, rho, pulse, shots, rec, "cpml", 32, device)
    errors = [rel(candidate[0, :, i], reference[0, :, i]) for i in range(len(rec))]
    result.update(uniform_receiver_errors=errors, normal_max=max(errors[:2]), grazing_max=max(errors[2:]),
                  uniform_final_rms_ratio=rms(candidate[:, t >= 2.7, :2]) /
                  max(rms(candidate[:, (t >= 2.4) & (t < 2.7), :2]), 1.e-30))
    result["passed"] = (max(result["zero_damping"].values()) < 1.e-8 and result["zero_gradient_rel_l2"] < 1.e-8
                        and result["checkpoint_max_trace_rel_l2"] < 1.e-5
                        and result["checkpoint_gradient_rel_l2"] < 1.e-4 and max(errors) < .01
                        and result["uniform_final_rms_ratio"] <= 1.1)
    save_json(out / "small_qc.json", result)
    print(f"小模型验收 {json.dumps(result, ensure_ascii=False)}", flush=True)
    return result["passed"]


def response_bands(p_or_source):
    """由冻结的 11 Hz 记录或子波得到 8/3 Hz；同一线性因果滤波器作用于二者。"""
    axis = 0 if p_or_source.ndim == 1 else 1
    return {band: p_or_source if band == 11 else sosfilt(
        butter(8, band, fs=1/DT, output="sos"), p_or_source, axis=axis).astype(np.float32) for band in BANDS}


def observations(case, pressure, reference, threshold):
    """按炮、频段、偏移距、时间窗输出误差；弱信号和 10–12 s 保留诊断状态。"""
    bands, refs = response_bands(pressure), response_bands(reference)
    t = case["t"]
    off = abs(case["shot_m"][:, None] - case["receiver_m"])
    traces = (("all", 0., np.inf, 0., 10.), ("10_12km", 10000., 12000., 0., 10.),
              ("12_17km", 12000., np.inf, 0., 10.), ("12_17km_8_10s", 12000., np.inf, 8., 10.),
              ("all_0_12s", 0., np.inf, 0., 12.), ("all_10_12s", 0., np.inf, 10., 12.),
              ("12_17km_10_12s", 12000., np.inf, 10., 12.))
    rows = []
    for band in BANDS:
        for i, shot in enumerate(case["shot_m"]):
            for name, near, far, start, stop in traces:
                mask = (off[i] >= near) & (off[i] < far)
                if not mask.any():
                    continue
                sample = (t >= start) & (t <= stop if stop == 12. else t < stop)
                ref = refs[band][i][np.ix_(sample, mask)]
                pred = bands[band][i][np.ix_(sample, mask)]
                ref_rms, err_rms = rms(ref), rms(pred-ref)
                whole = rms(refs[band][i][np.ix_(t < 10., mask)])
                weak = ref_rms < max(.01 * whole, 1.e-20)
                error = None if weak else err_rms/ref_rms
                required = stop < 12.
                rows.append(dict(band_hz=band, shot_m=float(shot), window=name, traces=int(mask.sum()),
                                 reference_rms=ref_rms, difference_rms=err_rms, relative_rms=error,
                                 weak_reference=weak, required=required,
                                 passed=(not weak and error < threshold) if required else None))
    return dict(passed=all(r["passed"] for r in rows if r["required"]), rows=rows)


def positions(x_m):
    """将已落点的米坐标转换为 [x,z] 整格索引，炮检埋深 75 m。"""
    indices = np.rint(x_m / DX).astype(int)
    np.testing.assert_array_equal(indices * DX, x_m)
    return np.column_stack((indices, np.full(len(indices), 6)))


def frozen_inputs(out, start_file):
    """读 Step 2 原始数组和可选冻结起点，保存在隔离归档中。"""
    with np.load(PILOT) as raw:
        case = dict(vp=raw["vp_m_s"], rho=raw["rho_kg_m3"], t=raw["t_s"], x=raw["x_m"], z=raw["original_z_m"],
                    pulse=raw["wavelet"], shot_m=raw["shot_m"], receiver_m=raw["receiver_m"])
    if start_file is None:
        case["start"] = gaussian_filter(case["vp"], sigma=300./DX, mode="nearest")
    else:
        with np.load(start_file) as raw:
            if not np.array_equal(raw["x_m"], case["x"]) or not np.array_equal(raw["z_m"], case["z"]):
                raise ValueError("全宽起点的 x_m、z_m 坐标与 Step 2 不一致")
            case["start"] = raw["vp"].astype(np.float32)
    if case["vp"].shape != (241, 1361) or case["t"].shape != (12801,) or case["start"].shape != case["vp"].shape:
        raise ValueError("冻结输入的物理网格、起点或时间采样不一致")
    if not np.isfinite(case["start"]).all() or case["start"].min() < 1000. or case["start"].max() > VMAX:
        raise ValueError("起点超出已检查的速度范围")
    case["shots"], case["receivers"] = positions(case["shot_m"]), positions(case["receiver_m"])
    files = [PILOT, Path(__file__).resolve(), REPO / "ADFWI/propagator/acoustic_cpml.py",
             REPO / "ADFWI/propagator/acoustic_propagator.py", REPO / "ADFWI/propagator/acoustic_split_pml.py"]
    if start_file is not None:
        files.append(start_file.resolve())
    save_npz(out / "inputs.npz", **case)
    save_json(out / "config.json", dict(input_sha256={str(p): sha256(p) for p in files},
              git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
              software=dict(torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__),
              dx_m=DX, dt_s=DT, nt=12801, shot_m=case["shot_m"].tolist(), acquisition_depth_m=75.,
              vp_reference_m_s=VMAX, bands_hz=BANDS, alpha_max_s_inv=float(np.pi*6), kappa=1., damping_power=2,
              profile_reflection=1.e-6, start=str(start_file) if start_file else "Gaussian sigma=300 m",
              reference_threshold=.0025, waveform_threshold=.01,
              weak_definition="RMS < 1% of the same shot and offset group's 0–10 s RMS"))
    return case


def make_reference(out, case, models, device):
    """按同一配置逐模型验证 160/224/320 格厚参考，并保存可复查的炮集。"""
    results = {}
    for name, vp in models.items():
        previous = None
        comparisons = {}
        accepted = False
        for cells in (160, 224, 320):
            print(f"{name} 参考正演 split_pml {cells}", flush=True)
            pressure = predict(vp, case["rho"], case["pulse"], case["shots"], case["receivers"], "split_pml", cells, device)
            if previous is not None:
                report = observations(case, previous, pressure, .0025)
                comparisons[f"{previous_cells}_vs_{cells}"] = report
                accepted = report["passed"]
                results[name] = dict(passed=accepted, cells=cells, comparisons=comparisons)
                save_json(out / "reference_qc.json", results)
                if accepted:
                    break
            previous, previous_cells = pressure, cells
        save_npz(out / f"reference_{name}.npz", pressure=pressure)
    return results


def waveform_qc(out, case, models, reference, abc, cells, device):
    """比较候选四侧吸收的波形；参考未收敛时仍保存观测到的差异。"""
    report = {}
    for name, vp in models.items():
        print(f"{name} 候选正演 {abc} {cells}", flush=True)
        pressure = predict(vp, case["rho"], case["pulse"], case["shots"], case["receivers"], abc, cells, device)
        with np.load(out / f"reference_{name}.npz") as data:
            stats = observations(case, pressure, data["pressure"], .01)
        stats["reference_converged"] = reference[name]["passed"]
        stats["passed"] = stats["passed"] and stats["reference_converged"]
        report[name] = stats
    save_json(out / f"waveform_{abc}_{cells}.json", report)
    return all(r["passed"] for r in report.values())


def raw_gradient(case, target, vp, abc, cells, nt, device):
    """逐炮累加未预处理的物理 Vp 梯度；参考厚网格逐炮反传控制峰值显存。"""
    gradient = np.zeros(vp.shape, dtype=np.float64)
    objective = Misfit_waveform_L2(dt=DT)
    for i in range(len(case["shots"])):
        op = propagator(vp, case["rho"], case["pulse"][:nt], case["shots"][i:i+1], case["receivers"],
                        abc, cells, device, trainable=True)
        expected = torch.as_tensor(target[i:i+1, :nt], device=device)
        p = op.forward(checkpoint_segments=96 if abc == "split_pml" else 48)["p"]
        objective(p, expected).backward()
        gradient += op.model.vp.grad.detach().cpu().numpy()
    if not np.isfinite(gradient).all():
        raise ValueError(f"{abc} {cells} 的 Vp 梯度含非有限值")
    return gradient


def loss_at(case, target, vp, cells, nt, device):
    """候选 CPML 的逐道 L2 范数和，使用 FP64 做差分目标值归约。"""
    pressure = predict(vp, case["rho"], case["pulse"][:nt], case["shots"], case["receivers"], "cpml", cells, device)
    residual = pressure.astype(np.float64) - target[:, :nt]
    return float(np.sqrt(DT * np.einsum("str,str->sr", residual, residual)).sum())


def gradient_metrics(value, ref, masks):
    """计算有效区域内的物理梯度相对差和向量夹角余弦。"""
    records = {}
    for name, mask in masks.items():
        a, b = value[mask], ref[mask]
        product = float(np.linalg.norm(a) * np.linalg.norm(b))
        cosine = float(a @ b / product) if product > 1.e-30 else None
        error = rel(a, b) if cosine is not None else None
        records[name] = dict(cosine=cosine, relative_l2=error,
                             passed=cosine is not None and cosine >= .99 and error <= .05)
    return records


def gradient_qc(out, case, ref_info, cells, device):
    """检验 CPML 方向导数、对厚参考的梯度一致性和 10 s 截断效应。"""
    nt_10 = int(np.searchsorted(case["t"], 10., side="right"))
    with np.load(out / "reference_truth.npz") as data:
        target = data["pressure"]
    vp = case["start"]
    ref_file = out / "gradient_reference.npz"
    if ref_file.is_file():
        with np.load(ref_file) as data:
            reference = data["gradient"]
    else:
        reference = raw_gradient(case, target, vp, "split_pml", ref_info["start"]["cells"], nt_10, device)
        save_npz(ref_file, gradient=reference)
    gradient = raw_gradient(case, target, vp, "cpml", cells, nt_10, device)
    long_gradient = raw_gradient(case, target, vp, "cpml", cells, len(case["pulse"]), device)
    z, x = np.meshgrid(case["z"], case["x"], indexing="ij")
    all_regions = dict(full=np.ones(vp.shape, dtype=bool), bottom500=z >= 3000., left8=x < 8*DX, right8=x > x.max()-8*DX)
    supports = dict(interior=(z >= 750.) & (z <= 3250.) & (x >= 100.) & (x <= 16900.),
                    bottom10=z > z.max()-10*DX, left8=all_regions["left8"], right8=all_regions["right8"])
    differences = {}
    for label, mask in supports.items():
        direction = np.where(mask, gradient, 0.)
        direction /= max(float(np.abs(direction).max()), 1.e-30)
        direction = direction.astype(np.float32)
        exact = float(np.sum(gradient * direction))
        errors = []
        for step in (.5, 1., 2.):
            plus = loss_at(case, target, vp+step*direction, cells, nt_10, device)
            minus = loss_at(case, target, vp-step*direction, cells, nt_10, device)
            numeric = (plus-minus)/(2.*step)
            errors.append(dict(step_m_s=step, relative_error=abs(numeric-exact)/abs(exact) if exact else None))
        passed_steps = [a["relative_error"] is not None and a["relative_error"] < .01 for a in errors]
        differences[label] = dict(autodiff=exact, checks=errors,
                                  passed=any(a and b for a, b in zip(passed_steps, passed_steps[1:])))
        print(f"CPML {cells} 方向导数 {label}: {differences[label]}", flush=True)
    spatial = gradient_metrics(gradient, reference, all_regions)
    duration = gradient_metrics(gradient, long_gradient, {k: v for k, v in all_regions.items() if k != "full"})
    save_npz(out / f"gradient_cpml_{cells}.npz", gradient_10s=gradient, gradient_12s=long_gradient)
    passed = all(item["passed"] for item in differences.values()) and all(item["passed"] for item in spatial.values())
    ten_seconds = all(item["passed"] for item in duration.values())
    save_json(out / f"gradient_cpml_{cells}.json", dict(passed=passed, ten_seconds_passed=ten_seconds,
              centered_difference=differences, thick_reference=spatial, truncate_10_vs_12=duration))
    return passed, ten_seconds


def benchmark_worker(out, cells, seconds):
    """用同一份真实几何和观测，在两张 GPU 上逐炮累加并比较完整 FWI 更新。"""
    import torch.distributed as dist
    import run_sc_wsuot_marmousi as coarse
    import run_sc_wsuot_marmousi_incremental as inc
    from run_sc_wsuot_ablation import ScaledGrid

    rank = int(os.environ["LOCAL_RANK"])
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    if dist.get_world_size() != 2:
        raise ValueError("完整单步对照要求两个进程")
    with np.load(out / "inputs.npz") as data:
        case = dict(data)
    nt = int(np.searchsorted(case["t"], seconds, side="right"))
    all_source_m = np.arange(100., 17000., 200.)
    rank_shots = positions(all_source_m[coarse.shot_shard(len(all_source_m), rank, 2)])
    pulse = case["pulse"][:nt]
    # 每卡只正演和保留本卡炮集，两种边界共用这份已验收 CPML 真值观测。
    common = np.concatenate([predict(case["vp"], case["rho"], pulse, chunk, case["receivers"], "cpml", cells, device)
                             for chunk in np.array_split(rank_shots, 4)], axis=0)
    config = dict(nx=1361, nz=241, dx_m=DX, dz_m=DX, dt_s=DT, acquisition_z=6, source_f0_hz=6.,
                  vp_bound_m_s=[1000., VMAX], z_start_m=500.)
    results = {}
    for abc, width in (("split_pml", 64), ("cpml", cells)):
        setup = dict(config, abc_type=abc, nabc=width, nt=nt)
        data = dict(source_x=rank_shots[:, 0], receiver_x=case["receivers"][:, 0])
        warm = propagator(case["start"], case["rho"], pulse[:256], rank_shots[:2], case["receivers"],
                          abc, width, device, trainable=True)
        warm.forward(checkpoint_segments=4)["p"].square().sum().backward()
        del warm
        model = ScaledGrid(case["start"], case["rho"], setup, inc.depth_scale(setup), device)
        survey = inc.imaging.make_survey(data, setup, pulse)
        observation = SeismicData(survey)
        observation.data = {"p": common}
        optimizer = torch.optim.Adam(model.parameters(), lr=8.)
        optimizer.register_step_post_hook(model.after_update)
        fwi = coarse.DistributedScaledFWI(
            propagator=coarse.make_fast_propagator(model, survey, device, setup), model=model, optimizer=optimizer,
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.),
            loss_fn=Misfit_waveform_L2(dt=DT), obs_data=observation, waveform_normalize=False,
            gradient_processor=inc.PhysicalIllumination(setup), regularization_fn=inc.DepthTaperTV(setup, .05/2),
            regularization_weights_x=[.25, 0.], regularization_weights_z=[.25, 0.], cache_result=False)
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        begin = time.monotonic()
        fwi.forward(iteration=1, batch_size=11, checkpoint_segments=48)
        torch.cuda.synchronize(device)
        dist.barrier()
        measured = torch.tensor([time.monotonic()-begin, torch.cuda.max_memory_allocated(device)/2**30,
                                 torch.cuda.max_memory_reserved(device)/2**30], dtype=torch.float64, device=device)
        timings = [torch.empty_like(measured) for _ in range(2)]
        dist.all_gather(timings, measured)
        update = torch.as_tensor(model.get_model("vp"), device=device)
        root_update = update.clone()
        dist.broadcast(root_update, src=0)
        mismatch = (update-root_update).abs().max()
        dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
        if rank == 0:
            rows = [dict(seconds=float(row[0]), allocated_gib=float(row[1]), reserved_gib=float(row[2])) for row in timings]
            results[f"{abc}_{width}"] = dict(per_rank=rows, max_seconds=max(row["seconds"] for row in rows),
                                            max_rank_vp_difference_m_s=float(mismatch))
            save_json(out / "benchmark.json", dict(shots=85, batch_size=11, checkpoint_segments=48, nt=nt,
                      record_s=float(case["t"][nt-1]), results=results))
        del model, survey, observation, optimizer, fwi, update, root_update
    dist.destroy_process_group()


def launch_benchmark(out, cells, seconds, peer):
    """仅在第二张卡空闲时提交双卡单步，以免干扰既有任务。"""
    primary = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if not primary.startswith("GPU-") or not peer or peer == primary:
        return "two_gpu_uuids_required"
    running = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                       "--format=csv,noheader,nounits"], text=True)
    for line in running.splitlines():
        gpu, pid = (field.strip() for field in line.split(",", 1))
        if gpu in (primary, peer) and pid != str(os.getpid()):
            return "gpu_busy"
    gc.collect()
    torch.cuda.empty_cache()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=f"{primary},{peer}", NCCL_P2P_DISABLE="1", NCCL_IB_DISABLE="1")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                    str(Path(__file__).resolve()), "--out", str(out), "--bench-cells", str(cells),
                    "--bench-seconds", str(seconds)], env=env, check=True)
    return "completed"


def run(out, device, args, identity):
    """依次执行冻结输入、参考波形、候选和有门槛的减薄及双卡对照。"""
    save_json(out / "run_status.json", dict(identity, state="running", phase="small_model_qc"))
    if args.small_qc is None:
        small_passed = small_qc(out, device)
    else:
        small_result = json.loads(args.small_qc.read_text())
        small_passed = small_result["passed"]
        save_json(out / "small_qc.json", dict(small_result, source_file=str(args.small_qc), source_sha256=sha256(args.small_qc)))
    if not small_passed:
        return dict(decision="small_model_failed")
    if args.small_only:
        return dict(decision="small_model_passed")

    save_json(out / "run_status.json", dict(identity, state="running", phase="thick_reference"))
    case = frozen_inputs(out, args.start_model)
    models = dict(truth=case["vp"], start=case["start"], upper_4800=np.full_like(case["vp"], VMAX))
    reference = make_reference(out, case, models, device)
    save_json(out / "run_status.json", dict(identity, state="running", phase="waveform_32"))
    waveform_passed = waveform_qc(out, case, models, reference, "cpml", 32, device)
    waveform_qc(out, case, models, reference, "split_pml", 64, device)
    if not waveform_passed:
        reason = "reference_unresolved" if not all(row["passed"] for row in reference.values()) else "waveform_32_failed"
        return dict(decision=reason)

    save_json(out / "run_status.json", dict(identity, state="running", phase="gradient_32"))
    passed, ten_seconds = gradient_qc(out, case, reference, 32, device)
    if not passed:
        return dict(decision="gradient_32_failed")
    preferred = 32
    save_json(out / "run_status.json", dict(identity, state="running", phase="candidate_24"))
    if waveform_qc(out, case, models, reference, "cpml", 24, device):
        passed_24, ten_seconds_24 = gradient_qc(out, case, reference, 24, device)
        if passed_24 and (not ten_seconds or ten_seconds_24):
            preferred, ten_seconds = 24, ten_seconds_24
    if not ten_seconds:
        return dict(decision="record_length_unresolved", candidate_cells=preferred, benchmark="not_run")
    duration = 10.
    summary = dict(decision="candidate_accepted", preferred_cells=preferred, record_s=duration, benchmark="pending")
    save_json(out / "selection.json", summary)
    save_json(out / "run_status.json", dict(identity, state="running", phase="benchmark"))
    summary["benchmark"] = launch_benchmark(out, preferred, duration, args.bench_peer)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--small-only", action="store_true")
    parser.add_argument("--small-qc", type=Path, help="同一内核已完成的小模型验收 JSON")
    parser.add_argument("--start-model", type=Path, help="包含 vp、x_m、z_m 的冻结全宽起点")
    parser.add_argument("--bench-peer", help="验收后用于双卡测速的备用物理 GPU UUID")
    parser.add_argument("--bench-cells", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--bench-seconds", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.out.resolve()
    if args.bench_cells is not None:
        benchmark_worker(out, args.bench_cells, args.bench_seconds)
        return
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and any((out / name).exists() for name in ("run_status.json", "config.json", "small_qc.json")):
        raise FileExistsError(f"请选择独立的新输出目录: {out}")
    identity = dict(pid=os.getpid(), host=os.uname().nodename, device=args.device,
                    cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    try:
        summary = run(out, args.device, args, identity)
        save_json(out / "summary.json", summary)
        save_json(out / "run_status.json", dict(identity, state="completed", phase="decision", **summary))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except Exception:
        save_json(out / "run_status.json", dict(identity, state="failed", error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
