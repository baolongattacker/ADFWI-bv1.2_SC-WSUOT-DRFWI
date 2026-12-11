"""V2 的冻结数据、单卡四进程反演和自动汇总。速度为 m/s，压力为 [炮, 时间, 道]。"""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np
import torch
import torch.nn.functional as F

import common as e

OPT = e.CONFIG["optimization"]
SWITCH = "ws_to_l2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def init_device():
    """校验单卡隔离，并在每个 CUDA 子进程使用同一精度与种子。"""
    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(e.DEVICE):
        raise RuntimeError("需要绑定配置中的单张 A100")
    torch.set_num_threads(1)
    seed = e.CONFIG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def acquisition():
    """以网格节点索引构造前 24 训练炮、后 4 留出炮及 151 道接收。"""
    acq = e.CONFIG["acquisition"]
    train = np.arange(*acq["source_x_train_grid_start_stop_step"])
    holdout = np.array(acq["source_x_holdout_grid"])
    receivers = np.arange(*acq["receiver_grid_start_stop_step"])
    if (len(train), len(holdout), len(receivers)) != (24, 4, 151) or np.intersect1d(train, holdout).size:
        raise ValueError("训练与留出炮的几何不符")
    shots = np.concatenate((train, holdout))
    return dict(source_x_train=train, source_x_holdout=holdout, source_x=shots,
                source_z=np.full(len(shots), acq["source_z_idx"]), receiver_x=receivers,
                receiver_z=np.full(len(receivers), acq["receiver_z_idx"]))


def wavelet_qc(pulse):
    """用零填充 Fourier 延迟求连续时移导数，正时移应得到正导数，单位按秒。"""
    started = perf_counter()
    dt = e.EFFECTIVE["dt_s"]
    wave = torch.as_tensor(pulse, device=e.DEVICE)
    padded = F.pad(wave, (2048, 2048))
    spectrum = torch.fft.rfft(padded)
    freq = torch.fft.rfftfreq(len(padded), dt, device=e.DEVICE)
    ws = e.make_ws(0.040)
    rows = []
    for value in (-.2, -.1, .1, .2):
        lag = torch.tensor(value, device=e.DEVICE, requires_grad=True)
        shifted = torch.fft.irfft(spectrum * torch.exp((-2j * math.pi) * freq * lag), n=len(padded))
        loss = ws(shifted[None, 2048:2048 + len(pulse), None], wave[None, :, None])
        derivative = float(torch.autograd.grad(loss, lag)[0])
        rows.append(dict(lag_s=value, objective=float(loss.detach()), derivative_per_s=derivative,
                         restoring=math.isfinite(derivative) and value * derivative > 0,
                         sinkhorn_iterations=ws.last_iterations, sinkhorn_residual=ws.last_residual))
    return dict(passed=all(row["restoring"] for row in rows), cases=rows, elapsed_s=perf_counter() - started)


def energy_ratio(total, scattered, ntrain):
    """计算整炮集平方范数比 ||散射||²/||总场||²，分别保留训练与留出。"""
    output = {}
    for label, selection in (("all", slice(None)), ("train", slice(0, ntrain)), ("holdout", slice(ntrain, None))):
        full = total[selection].astype(np.float64)
        sub = scattered[selection].astype(np.float64)
        output[label] = float(np.linalg.norm(sub.ravel()) ** 2 / np.linalg.norm(full.ravel()) ** 2)
    return output


def prepare():
    """保存同炮检系统下各 PML 的匹配直达波、真实观测和初始失配诊断。"""
    init_device()
    model, provenance, fit = e.load_model()
    geom = acquisition()
    ntrain = len(geom["source_x_train"])
    vp, rho = model["vp_true"], model["rho"]
    water_cfg = e.CONFIG["model"]
    rows = water_cfg["water_rows"]
    rho_w = float(rho[0, 0])
    if not np.all(rho[:rows] == rho_w):
        raise ValueError("前 19 行水层密度不均匀")
    vp_water = np.full_like(vp, water_cfg["water_velocity_m_s"])
    rho_water = np.full_like(rho, rho_w)
    dt, nt = e.EFFECTIVE["dt_s"], e.EFFECTIVE["nt"]
    cfl = e.check_cfl(dt, float(vp.max()))
    if not cfl["passed"]:
        raise ValueError(f"CFL 未通过 {cfl}")
    times, pulse, wave_qc = e.make_wavelet(dt, nt)
    np.savez(e.FROZEN / "models_and_geometry.npz", **model, **geom, vp_water=vp_water, rho_water=rho_water)
    np.savez(e.FROZEN / "wavelet.npz", wavelet=pulse, t_s=times)
    error = vp[rows:].astype(np.float64) - model["vp_init"][rows:]
    fit["initial_sediment_rmse_m_s"] = float(np.sqrt(np.mean(error ** 2)))
    manifest = dict(model_file="models_and_geometry.npz", wavelet_file="wavelet.npz",
                    model_sources=provenance, initial_fit=fit, water_density_kg_m3=rho_w,
                    shape_zx=list(vp.shape), time=dict(dt_s=dt, nt=nt, cfl=cfl),
                    acquisition={key: value.tolist() for key, value in geom.items()},
                    wavelet=wave_qc, runtime=e.EFFECTIVE["runtime"])
    path = e.FROZEN / "manifest.json"
    e.save_json(path, manifest)
    e.update_status("reference_64")
    bc = e.CONFIG["pml"]

    def simulate(speed, density, cells):
        return e.pressure(e.make_operator(speed, density, geom, pulse, cells), f"{cells} 格 Split-PML").cpu().numpy()

    reference_cells = bc["reference_cells"]
    obs_total = simulate(vp, rho, reference_cells)
    direct64 = simulate(vp_water, rho_water, reference_cells)
    obs = obs_total - direct64
    np.savez(e.FROZEN / "observed_pml64.npz", obs_total=obs_total, p_direct=direct64, obs_sub=obs)
    offset = np.abs(geom["source_x"][:, None] - geom["receiver_x"][None, :]) * water_cfg["dx_m"]
    far, late = offset > bc["far_offset_m_exclusive"], times > bc["late_time_s_exclusive"]
    checks = []
    for cells in (bc["preferred_cells"], bc["fallback_cells"]):
        e.update_status("checking_scattered_pml", pml_cells=cells)
        direct = simulate(vp_water, rho_water, cells)
        total = simulate(vp, rho, cells)
        sub = total - direct
        direct_file = f"direct_pml{cells}.npy"
        np.save(e.FROZEN / direct_file, direct)
        np.savez(e.FROZEN / f"true_pml{cells}.npz", pressure_total=total, pressure_sub=sub)
        checks.append(dict(cells=cells, direct_file=direct_file, **e.pml_error(sub, obs, far, late)))
        passed = checks[-1]["global_relative_l2"] <= bc["global_error_limit"]
        manifest["pml"] = dict(reference_cells=reference_cells, selected_cells=cells,
                               global_error_limit=bc["global_error_limit"], passed=passed, checks=checks)
        e.save_json(path, manifest)
        if passed:
            break
    if not passed:
        raise RuntimeError("40 格 Split-PML 的散射场全域误差仍超过 2%")
    e.update_status("checking_step0", pml_cells=cells)
    initial_total = simulate(model["vp_init"], rho, cells)
    initial = initial_total - direct
    np.savez(e.FROZEN / "step0_pressure.npz", total=initial_total, scattered=initial)
    manifest.update(observed_file="observed_pml64.npz", direct_file=direct_file, step0_file="step0_pressure.npz",
                    pressure_shape=list(obs.shape), reference_all_finite=bool(np.isfinite(obs).all()),
                    scattered_energy_fraction=dict(reference=energy_ratio(obs_total, obs, ntrain),
                                                   initial=energy_ratio(initial_total, initial, ntrain)))
    manifest["step0_cycle_skip"] = e.cycle_skip(initial, obs, offset, dt, wave_qc["f_peak_hz"], ntrain)
    manifest["wavelet_1d_derivative"] = wavelet_qc(pulse)
    e.save_json(path, manifest)
    if not manifest["wavelet_1d_derivative"]["passed"]:
        raise RuntimeError("单道 WS-dUOT 拉回方向检查未通过")
    e.update_status("frozen_ready", pml_cells=cells)


def smoother(sigma_zx):
    """返回沉积层 [z,x] 的可分离反射高斯核，sigma 单位为格。"""
    kernels = []
    for sigma in sigma_zx:
        radius = math.ceil(4 * sigma)
        samples = torch.arange(-radius, radius + 1, device=e.DEVICE, dtype=torch.float32)
        weight = torch.exp(-.5 * (samples / sigma).square())
        kernels.append((weight / weight.sum(), radius))
    return kernels


def smooth_gradient(gradient, kernels):
    """在海底下独立反射扩展，梯度形状 [z,x]，水层输出严格为零。"""
    rows = e.CONFIG["model"]["water_rows"]
    field = gradient[None, None, rows:, :]
    (kz, rz), (kx, rx) = kernels
    field = F.conv2d(F.pad(field, (rx, rx, 0, 0), mode="reflect"), kx[None, None, None, :])
    field = F.conv2d(F.pad(field, (0, 0, rz, rz), mode="reflect"), kz[None, None, :, None])
    return F.pad(field[0, 0], (0, 0, rows, 0))


def losses(op, obs, direct, ws, kind, weight, *, backward=False, split=False):
    """在固定散射场上求损失；诊断时分别将两项反传到同一网格。"""
    vp = op.model.vp
    segments = OPT["checkpoint_segments"] if backward else 0
    if backward:
        vp.grad = None
    with torch.set_grad_enabled(backward):
        indices = np.arange(len(obs))
        syn = op.forward(shot_index=indices, checkpoint_segments=segments)["p"] - direct
        data = syn.detach().requires_grad_(True) if split else syn
        j_ws = ws(data, obs, shot_index=indices) if kind in ("ws", "hybrid") else None
        j_l2 = e.peak_normalized_l2(data, obs) if kind in ("l2", "hybrid") else None
        loss = j_ws if kind == "ws" else j_l2 if kind == "l2" else j_ws + weight * j_l2
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("散射场失配非有限")
        result = dict(loss=float(loss.detach()), j_ws=float(j_ws.detach()) if j_ws is not None else None,
                      j_l2=float(j_l2.detach()) if j_l2 is not None else None,
                      sinkhorn_max_iterations=ws.last_iterations if j_ws is not None else None,
                      sinkhorn_max_residual=ws.last_residual if j_ws is not None else None)
        if split:
            adj_ws = torch.autograd.grad(j_ws, data)[0]
            adj_l2 = torch.autograd.grad(j_l2, data)[0]
            syn.backward(adj_ws, retain_graph=True)
            grad_ws = vp.grad
            vp.grad = None
            syn.backward(adj_l2)
            grad_l2 = vp.grad
            vp.grad = None
            if not bool(torch.isfinite(grad_ws).all() and torch.isfinite(grad_l2).all()):
                raise FloatingPointError("混合目标的分量梯度非有限")
            return result, (grad_ws, grad_l2)
        if backward:
            loss.backward()
    return result, None


def hybrid_diagnostics(step, result, gradients, weight, sediment, kernels):
    """同时记录原始物理梯度和沉积层平滑后梯度的实际比例及夹角。"""
    def norms_and_angle(grad_ws, grad_l2):
        a, b = grad_ws[sediment].double(), grad_l2[sediment].double()
        norm_a, norm_b = float(a.norm()), float(b.norm())
        cosine = float(torch.dot(a, b) / (norm_a * norm_b)) if norm_a and norm_b else None
        return norm_a, norm_b, cosine

    a, b, cosine = norms_and_angle(*gradients)
    sa, sb, smooth_cosine = norms_and_angle(*(smooth_gradient(g, kernels) for g in gradients))
    return dict(step=step, lambda_l2=weight,
                r_J=weight * result["j_l2"] / result["j_ws"] if result["j_ws"] else None,
                r_g=weight * b / a if a else None, cosine=cosine,
                raw_gradient_norm_ws=a, raw_gradient_norm_l2=b,
                smoothed_r_g=weight * sb / sa if sa else None, smoothed_cosine=smooth_cosine)


def worker(arm):
    """使用冻结散射炮集完成一组 120 次 Adam 更新及终模评估。"""
    init_device()
    manifest = read_json(e.FROZEN / "manifest.json")
    with np.load(e.FROZEN / manifest["model_file"]) as data:
        model = {key: data[key] for key in ("vp_init", "vp_true", "rho", "z_m")}
        geom = {key: data[key] for key in ("source_x", "source_z", "receiver_x", "receiver_z")}
    with np.load(e.FROZEN / manifest["wavelet_file"]) as data:
        pulse = data["wavelet"]
    with np.load(e.FROZEN / manifest["observed_file"]) as data:
        obs = torch.as_tensor(data["obs_sub"], device=e.DEVICE)
    direct = torch.as_tensor(np.load(e.FROZEN / manifest["direct_file"]), device=e.DEVICE)
    ntrain = OPT["batch_size"]
    if obs.shape != direct.shape or tuple(obs.shape) != tuple(manifest["pressure_shape"]) or len(obs) != ntrain + 4:
        raise ValueError("散射炮集或直达波张量尺寸不一致")
    holdout = np.arange(ntrain, len(obs))
    with np.load(e.FROZEN / manifest["step0_file"]) as data:
        baseline = torch.as_tensor(data["scattered"][ntrain:], device=e.DEVICE)
    vp_true = torch.as_tensor(model["vp_true"], device=e.DEVICE)
    z = torch.as_tensor(model["z_m"], device=e.DEVICE)[:, None].expand_as(vp_true)
    sediment = z >= e.CONFIG["model"]["water_rows"] * e.CONFIG["model"]["dz_m"]
    deep_min, deep_max = e.CONFIG["model"]["deep_bounds_m"]
    deep = (z >= deep_min) & (z <= deep_max)
    op = e.make_operator(model["vp_init"], model["rho"], geom, pulse, manifest["pml"]["selected_cells"],
                         trainable=True)
    vp = op.model.vp
    parameters = torch.nn.ParameterList([vp])
    bounds = tuple(e.CONFIG["model"]["inversion_clip_m_s"])
    guard_options = dict(OPT["physical_step_guard"])
    requested_rms = guard_options.pop("max_rms")
    # 原模块限制构造参数不超过 20 m/s；本轮显式采用 35 m/s，保留 inspect/step 的回滚逻辑。
    guard = e.PhysicalStepGuard(sediment, {"deep": deep}, bounds, max_rms=20.0, **guard_options)
    guard.max_rms = requested_rms
    arm_config = e.ARMS[arm]
    ws = e.make_ws(arm_config["rho"], training=True, ntrain=ntrain) if "rho" in arm_config else None
    start_kind = "hybrid" if arm == e.HYBRID else "l2" if arm == "l2" else "ws"
    phase_kernels = [smoother(values) for values in OPT["smoothing_sigma_zx_grid"]]
    output = e.RESULTS / arm
    steps = OPT["steps"]
    init_row = dict(step=0, holdout_raw_relative_l2=e.raw_relative_l2(baseline, obs[ntrain:]),
                    **e.model_metrics(vp, vp_true, sediment, deep))
    history = [init_row]
    e.append_history(output / "history.jsonl", init_row)
    weight0 = None
    diagnostics, optimizer_stages = [], []
    torch.cuda.reset_peak_memory_stats()
    worker_start = perf_counter()

    def hybrid_weight(step):
        first, last = arm_config["first_weight_factor"], arm_config["last_weight_factor"]
        return weight0 * (first + (last - first) * (step - 1) / (steps - 1))

    for step in range(1, steps + 1):
        start = perf_counter()
        stage_b = step >= 61
        kernels = phase_kernels[int(stage_b)]
        kind = "l2" if arm == SWITCH and stage_b else start_kind
        model_step = step - 1
        split = arm == e.HYBRID and model_step in OPT["hybrid_gradient_diagnostic_steps"]
        weight = (hybrid_weight(step) if weight0 is not None else 0.0) if arm == e.HYBRID else 0.0
        if step in (1, 61):
            e.update_status("computing_gradient", arm=arm, completed_steps=model_step, target_step=step)
        metrics, raw = losses(op, obs[:ntrain], direct[:ntrain], ws, kind, weight, backward=True, split=split)
        if split:
            if step == 1:
                norms = [float(item[sediment].double().norm()) for item in raw]
                if not all(math.isfinite(norm) and norm > 0.0 for norm in norms):
                    raise FloatingPointError("标定 lambda_0 需要非零有限的两项物理梯度")
                weight0 = arm_config["step0_target_gradient_ratio"] * norms[0] / norms[1]
                weight = hybrid_weight(1)
            diagnostic = hybrid_diagnostics(model_step, metrics, raw,
                                           weight0 if step == 1 else hybrid_weight(model_step), sediment, kernels)
            diagnostics.append(diagnostic)
            e.append_history(output / "hybrid_diagnostics.jsonl", diagnostic)
            if step == 1:
                e.save_json(output / "lambda_calibration.json",
                            dict(lambda_0=weight0, lambda_step1=weight, step0=diagnostic,
                                 first_update_r_g=diagnostic["r_g"] * arm_config["first_weight_factor"]))
                e.update_status("lambda_calibrated", arm=arm, completed_steps=0, lambda_0=weight0, lambda_step1=weight)
            vp.grad = raw[0] + weight * raw[1]
            metrics["loss"] = metrics["j_ws"] + weight * metrics["j_l2"]
        vp.grad = smooth_gradient(vp.grad, kernels)
        rms = float(vp.grad[sediment].double().square().mean().sqrt())
        if not math.isfinite(rms):
            raise FloatingPointError("平滑沉积层梯度非有限")

        stage_start = step == 1 or (arm == SWITCH and step == 61)
        if stage_start:
            target = arm_config["stage_b_start_rms_m_s"] if stage_b else OPT["start_rms_m_s"]
            epsilon = max(OPT["adam_epsilon"], OPT["adam_epsilon_rms_factor"] * rms)
            adam = torch.optim.Adam(parameters, lr=1.0, betas=tuple(OPT["adam_betas"]), eps=epsilon)
            rate = e.calibrate_learning_rate(vp, adam, guard, bounds, target, OPT["start_rms_tolerance_m_s"])
            adam.param_groups[0]["lr"] = rate
            horizon = 60 if arm == SWITCH else steps
            if arm == SWITCH:
                minimum = arm_config["stage_b_eta_min"] if stage_b else arm_config["stage_a_eta_min"]
            else:
                minimum = OPT["eta_min_fraction"] * rate
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=horizon, eta_min=minimum)
            optimizer_stages.append(dict(first_step=step, objective=kind, adam_epsilon=epsilon, gradient_rms=rms,
                                         lr_cal_m_s=rate, eta_min_m_s=minimum, target_first_update_rms_m_s=target))
            e.save_json(output / "optimizer_stages.json", optimizer_stages)

        def evaluate_trial():
            return losses(op, obs[:ntrain], direct[:ntrain], ws, kind, weight)[0]["loss"]

        previous = vp.detach().clone()
        # 首步精确对齐，若目标检查拒绝则原样回滚并报告；后续最多回退 5 次。
        retries = guard.max_retries
        try:
            if stage_start:
                guard.max_retries = 0
            _, attempts = guard.step(parameters, adam, schedule, previous,
                                     lambda: e.project_velocity(vp, bounds),
                                     evaluate=evaluate_trial, current_loss=metrics["loss"])
        except e.StepRejected as exc:
            e.save_json(output / "rejected_step.json", dict(step=step, lambda_l2=weight, attempts=exc.attempts))
            raise
        finally:
            guard.max_retries = retries

        actual = e.model_metrics(vp, vp_true, sediment, deep)
        if step % OPT["diagnostic_interval"] == 0 or step == steps:
            pred = e.pressure(op, f"{arm} 留出炮", holdout) - direct[ntrain:]
            actual["holdout_raw_relative_l2"] = e.raw_relative_l2(pred, obs[ntrain:])
        torch.cuda.synchronize()
        row = dict(step=step, objective_model_step=model_step, objective_kind=kind, lambda_l2=weight,
                   smoothing_sigma_zx_grid=OPT["smoothing_sigma_zx_grid"][int(stage_b)],
                   smoothed_grad_rms=rms, seconds=perf_counter() - start, **metrics, **actual,
                   step_guard=attempts[-1], step_attempts=attempts, next_nominal_lr=adam.param_groups[0]["lr"])
        history.append(row)
        e.append_history(output / "history.jsonl", row)
        e.update_status("inverting", arm=arm, completed_steps=step, total_steps=steps,
                        last_step_seconds=row["seconds"], sediment_rmse_m_s=actual["sediment_rmse_m_s"],
                        rmse_delta_from_init_m_s=actual["sediment_rmse_m_s"] - init_row["sediment_rmse_m_s"],
                        update_rms_m_s=attempts[-1]["rms_m_s"], lambda_l2=weight)

    final_loss, final_raw = losses(op, obs[:ntrain], direct[:ntrain], ws, kind, weight,
                                   backward=arm == e.HYBRID, split=arm == e.HYBRID)
    if arm == e.HYBRID:
        final_diagnostic = hybrid_diagnostics(steps, final_loss, final_raw, weight, sediment, phase_kernels[-1])
        diagnostics.append(final_diagnostic)
        e.append_history(output / "hybrid_diagnostics.jsonl", final_diagnostic)
    final = vp.detach().cpu().numpy()
    np.save(output / "vp_final.npy", final)
    summary = dict(pid=os.getpid(), final_metrics=actual, final_objective=final_loss, history=history,
                   optimizer_stages=optimizer_stages, lambda_0=weight0, hybrid_diagnostics=diagnostics,
                   elapsed_s=perf_counter() - worker_start,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
    e.save_json(output / "summary.json", summary)
    # update_status 负责记录 PID；此处只传完成阶段自己的字段。
    e.update_status("completed", arm=arm, completed_steps=steps, total_steps=steps,
                    elapsed_s=summary["elapsed_s"])


def start_child(arguments, log_name):
    """日志和文件描述符由独立后台调度器托管。"""
    with (e.LOGS / log_name).open("x", encoding="utf-8") as out:
        return subprocess.Popen([sys.executable, "-u", __file__, *arguments],
                                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)


def supervisor():
    """先验收冻结数据，再并发启动并等待四组，最后验证完成记录并出图。"""
    start = perf_counter()
    if os.environ.get("SANDBOX_LAUNCH_PID") != str(os.getpid()):
        raise RuntimeError("请通过本实验 launch.sh 提交")
    e.EFFECTIVE.update(dt_s=e.CONFIG["time"]["dt_s"], nt=e.CONFIG["time"]["nt"], time_bin=38,
                       ws_fwhm_s=0.128, time_bin_s=0.076, batch_size=OPT["batch_size"],
                       checkpoint_segments=OPT["checkpoint_segments"],
                       runtime=dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                                    scipy=e.scipy.__version__, numpy=np.__version__, tf32=False,
                                    gpu_uuid=e.CONFIG["gpu"]["uuid"], physical_gpu_index=1,
                                    repo_head=subprocess.check_output(["git", "-C", str(e.REPO), "rev-parse", "HEAD"],
                                                                      text=True).strip(),
                                    code_sha256={str(path.relative_to(e.REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
                                                 for path in (Path(__file__), Path(e.__file__),
                                                              e.REPO / "ADFWI/propagator/acoustic_split_pml.py",
                                                              e.REPO / "ADFWI/fwi/misfit/ws_duot.py",
                                                              e.REPO / "examples/DR-FWI/workflow/_step_guard.py")}))
    e.save_json(e.RUN / "config.json", e.CONFIG)
    prep = start_child(["prepare"], "prepare.log")
    e.update_status("preparing_frozen", preparation_pid=prep.pid)
    if prep.wait() != 0:
        raise RuntimeError("冻结验收未完成，请查看 logs/prepare.log")
    manifest = read_json(e.FROZEN / "manifest.json")
    e.EFFECTIVE["pml_cells"] = manifest["pml"]["selected_cells"]
    e.save_json(e.RUN / "config.json", e.CONFIG)
    jobs = {arm: start_child(["worker", arm], f"{arm}.log") for arm in e.ARMS}
    pids = {arm: job.pid for arm, job in jobs.items()}
    e.update_status("parallel_inverting", workers=pids, pml_cells=e.EFFECTIVE["pml_cells"],
                    batch_size=OPT["batch_size"], checkpoint_segments=OPT["checkpoint_segments"])
    codes = {arm: job.wait() for arm, job in jobs.items()}
    if any(codes.values()):
        raise RuntimeError(f"并发工作进程返回码: {codes}")
    summaries, finals = {}, {}
    with np.load(e.FROZEN / manifest["model_file"]) as model:
        for arm in e.ARMS:
            out = e.RESULTS / arm
            summary = read_json(out / "summary.json")
            final = np.load(out / "vp_final.npy")
            if ([row["step"] for row in summary["history"]] != list(range(OPT["steps"] + 1))
                    or not np.isfinite(final).all()
                    or not np.array_equal(final[:e.CONFIG["model"]["water_rows"]],
                                          model["vp_init"][:e.CONFIG["model"]["water_rows"]])):
                raise ValueError(f"{arm} 终模、迭代数或冻结水层不一致")
            finals[arm], summaries[arm] = final, summary
        e.update_status("plotting", workers=pids)
        e.plot_results(model, finals, summaries)
    e.EFFECTIVE["lambda_0"] = summaries[e.HYBRID]["lambda_0"]
    e.save_json(e.RUN / "config.json", e.CONFIG)
    e.save_json(e.RUN / "comparison_summary.json",
                dict(experiment=e.CONFIG["experiment"], seed=e.CONFIG["seed"],
                     effective=e.EFFECTIVE, frozen=manifest, worker_exit_codes=codes, arms=summaries,
                     final_table={arm: rows["final_metrics"] for arm, rows in summaries.items()},
                     elapsed_s=perf_counter() - start,
                     figures=["velocity_comparison.png", "residual_comparison.png", "curves_and_profiles.png"]))
    e.update_status("completed", workers=pids, worker_exit_codes=codes, summary="comparison_summary.json")


if __name__ == "__main__":
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != e.CONFIG["gpu"]["uuid"]:
            raise RuntimeError("CUDA_VISIBLE_DEVICES 与 GPU 1 的 A100 UUID 不一致")
        if sys.argv[1:] == ["prepare"]:
            e.STATUS_PATH = e.LOGS / "status_prepare.json"
            prepare()
        elif len(sys.argv) == 3 and sys.argv[1] == "worker":
            e.STATUS_PATH = e.LOGS / f"status_{sys.argv[2]}.json"
            worker(sys.argv[2])
        else:
            supervisor()
    except Exception as exc:
        traceback.print_exc()
        e.update_status("failed", error=str(exc))
        sys.exit(1)
