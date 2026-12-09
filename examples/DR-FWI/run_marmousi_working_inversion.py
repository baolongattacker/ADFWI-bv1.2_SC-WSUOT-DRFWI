"""全宽 Marmousi-2 双臂反演、首步学习率标定、显存测试与独立留出炮验收。"""

import argparse
from copy import deepcopy
import fcntl
import gc
import hashlib
import os
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
import torch
import torch.distributed as dist

from ADFWI.fwi.misfit.base import Misfit
import run_sc_wsuot_imaging as imaging
import run_sc_wsuot_marmousi as coarse
import run_sc_wsuot_marmousi_incremental as fine
from marmousi_working_window_common import align_time_support, build_stage_window, make_taper_10s, make_ws_duot, rms_fp64
from prepare_marmousi_observations import HOLDOUT, REPO, provenance, read_json, sha256
from run_sc_wsuot_small import SEED, save_json, save_npz
from run_sc_wsuot_wide import make_network, validate_recipe


CELLS = {3: 96, 5: 112, 8: 64, 11: 64}
ARMS = {"A": "l2", "B": "ws_duot"}
DEFAULT_DEPTH_TAPER = dict(start_m=2000., end_m=3000., minimum_multiplier=.10)
DEFAULT_TARGET_RMS = {3: 10., 5: 7.}
SLOWNESS_SIGMA_M = 150.


def validate_depth_taper(depth_taper):
    """校验深度增量衰减配置，返回标准化字典；None 表示不启用衰减。"""
    if depth_taper is None:
        return None
    if not isinstance(depth_taper, dict) or set(depth_taper) != {"start_m", "end_m", "minimum_multiplier"}:
        raise ValueError(f"深度衰减配置键无效：{depth_taper}")
    start_m = float(depth_taper["start_m"])
    end_m = float(depth_taper["end_m"])
    minimum = float(depth_taper["minimum_multiplier"])
    if not (np.isfinite(start_m) and np.isfinite(end_m) and np.isfinite(minimum)):
        raise ValueError("深度衰减参数必须为有限实数")
    if not (start_m < end_m and 0. < minimum <= 1.):
        raise ValueError(f"深度衰减参数越界：start_m={start_m}, end_m={end_m}, minimum_multiplier={minimum}")
    return dict(start_m=start_m, end_m=end_m, minimum_multiplier=minimum)


class DepthTaperedCNN(torch.nn.Module):
    """将同一 [z,x] CNN 输出增量（m/s）按物理深度平滑衰减。"""

    def __init__(self, network, depth_m, device, *, start_m=2000., end_m=3000., minimum_multiplier=.10):
        super().__init__()
        cfg = validate_depth_taper(dict(start_m=start_m, end_m=end_m, minimum_multiplier=minimum_multiplier))
        self.network = network
        fraction = np.clip((depth_m - cfg["start_m"]) / (cfg["end_m"] - cfg["start_m"]), 0., 1.)
        floor = cfg["minimum_multiplier"]
        taper = floor + .5 * (1. - floor) * (1. + np.cos(np.pi * fraction))
        self.register_buffer("weight", torch.as_tensor(taper[:, None], dtype=torch.float32, device=device))

    def forward(self):
        # 缩放的是速度增量，前向和自动微分遵循同一物理参数化。
        return self.weight * self.network()


def model_metrics(velocity, truth, z, dx, *, slowness_sigma_m=SLOWNESS_SIGMA_M):
    """在真值口径下计算原始速度、去均值结构、低波数慢度及分段深度误差。"""
    model = velocity.astype(np.float64)
    truth = truth.astype(np.float64)
    if model.shape != truth.shape or not (np.all(model > 0.) and np.all(truth > 0.)):
        raise ValueError("速度模型或真值形状/正性无效")
    error = model - truth
    slow_error = (1. / model - 1. / truth) * 1.e6
    low = gaussian_filter(slow_error, sigma=slowness_sigma_m / dx, mode="nearest")
    depth = {}
    for top in range(500, 3500, 500):
        rows = (z >= top) & ((z <= 3500.) if top == 3000 else (z < top + 500.))
        depth[f"{top}_{top + 500}"] = dict(rmse_m_s=rms_fp64(error[rows]), bias_m_s=float(error[rows].mean()))
    return dict(structure_rmse_m_s=float(error.std()), raw_rmse_m_s=rms_fp64(error),
                signed_bias_m_s=float(error.mean()), low_wavenumber_slowness_rmse_us_m=rms_fp64(low),
                depth=depth)


class WindowedMisfit(Misfit):
    """对 [炮,时间,道] 压力施加冻结振幅窗、逐道目标和后置边炮权重。"""

    _supports_shot_index = True

    def __init__(self, case, band, kind, device):
        self.dt = case["config"]["dt_s"]
        self.taper = torch.as_tensor(case["taper"], device=device)
        self.mask = torch.as_tensor(case["mask"], device=device)
        self.weight = torch.as_tensor(case["weight"], device=device)
        self.support_nt = case["support_nt"]
        self.ws = None
        if kind == "ws_duot":
            self.ws, _ = make_ws_duot(self.dt, self.support_nt, band, trace_mask=self.mask,
                                     amplitude_floor=1.e-3, mass_floor=1.e-6)
        self.residuals = []

    def forward(self, syn, obs, shot_index):
        """返回微批逐道目标加权和。L2 道内积分使用 dt（s）。"""
        syn, obs = syn * self.taper, obs * self.taper
        if self.ws is None:
            energy = (syn - obs).square().sum(dim=1) * self.dt
            active = self.mask[shot_index] & (energy > 0.)
            values = torch.where(active, torch.where(active, energy, 1.).sqrt(), 0.)
        else:
            values = self.ws.trace_losses(align_time_support(syn, self.support_nt),
                                          align_time_support(obs, self.support_nt), shot_index=shot_index)
            self.residuals.append(float(self.ws.last_residual))
        objective = (values * self.weight[shot_index]).sum()
        if not torch.isfinite(objective):
            raise RuntimeError("窗内数据目标含非有限值")
        return objective


def load_band(root, manifest, band, indices, *, benchmark=False):
    """读取指定炮的窗口和压力 [炮,时间,道]，材料使用 SI 单位。"""
    label = "coarse" if band <= 5 else "fine"
    paths = [root / f"{label}.npz", root / f"{label}_{band}hz.npy"]
    for path in paths[:1] if benchmark else paths:
        if sha256(path) != manifest["files"][path.name]:
            raise RuntimeError(f"炮集或模型指纹不符：{path}")
    with np.load(paths[0]) as archive:
        case = {name: archive[name] for name in ("vp", "rho", "start", "x", "z", "t", "receiver_x")}
        case.update({name: archive[name][indices] for name in ("shot_m", "source_x", "offset")})
        dx = manifest["profiles"][label]["dx_m"]
        dt = manifest["profiles"][label]["dt_s"]
        support = len(case["t"])
        nt = int(np.searchsorted(case["t"], 10., side="right"))
        case["pulse"] = archive[f"pulse_{band}"][:nt]
    case.update(t=case["t"][:nt], support_nt=support, shot_indices=indices,
                peak_hz=manifest["profiles"][label]["profiles"][str(band)]["peak_hz"])
    upper = 12000. if band <= 5 else 10000.
    if benchmark:
        # 测速使用相同几何与运算形状。残差由零压力生成，独立留出观测完全不读入。
        obs = np.zeros((len(indices), nt, len(case["receiver_x"])), dtype=np.float32)
        taper = make_taper_10s(case["t"], case["offset"][:1, :1])
        mask = case["offset"] < upper
        weight = np.broadcast_to(np.where((case["shot_m"] < 400.) | (case["shot_m"] > 16600.),
                                          .5, 1.).astype(np.float32)[:, None], mask.shape).copy()
    else:
        archive = np.load(paths[1], mmap_mode="r")
        obs = np.ascontiguousarray(archive[indices, :nt])
        masks, weights = [], []
        for i in range(len(indices)):
            taper, active, weight = build_stage_window(case["t"], case["offset"][i:i+1], case["shot_m"][i:i+1],
                                                       obs[i:i+1], max_offset_m=upper)
            masks.append(active)
            weights.append(weight)
        mask, weight = np.concatenate(masks), np.concatenate(weights)
    if band <= 5:
        mask &= case["offset"] >= 500.
    if not mask.any(axis=1).all() or not np.isfinite(obs).all():
        raise ValueError(f"{band} Hz 存在无有效道炮或非有限观测")
    case.update(obs=obs, taper=taper[:1, :, :1].copy(), mask=mask, weight=weight,
                config=dict(nx=len(case["x"]), nz=len(case["z"]), dx_m=dx, dz_m=dx, dt_s=dt, nt=nt,
                            acquisition_z=round(75. / dx), x_start_m=float(case["x"][0]),
                            z_start_m=float(case["z"][0]), source_f0_hz=6., free_surface=False,
                            abc_type="split_pml", nabc=CELLS[band], vp_bound_m_s=[1000., 4800.]))
    return case


def make_fwi(case, band, kind, velocity, recipe, world, device):
    """构造现有 CNN 或 ScaledGrid 入口，按炮累加全局目标并更新物理速度。"""
    cfg = case["config"]
    if band <= 5:
        network = make_network(velocity.shape, device)
        # 保留随机隐向量，续跑和跨卡可恢复同一个物理参数化。
        latent = network.backbone.random_latent_vector
        del network.backbone.random_latent_vector
        network.backbone.register_buffer("random_latent_vector", latent)
        taper = validate_depth_taper(recipe.get("depth_taper"))
        if taper is not None:
            network = DepthTaperedCNN(network, case["z"], device, **taper)
        model = imaging.make_model(velocity, case["rho"], cfg, device, network=network)
        processor, regularizer = None, None
        fwi_type = imaging.DIP_AcousticFWI
    else:
        model = fine.ScaledGrid(velocity, case["rho"], cfg, fine.depth_scale(cfg), device)
        processor = fine.PhysicalIllumination(cfg)
        processor.span = round(recipe["illumination_smoothing_m"] / cfg["dx_m"])
        regularizer = fine.DepthTaperTV(cfg, recipe["tv_coefficient"] / world)
        fwi_type = coarse.DistributedScaledFWI
    coarse.broadcast_model_state(model)
    model.forward()
    np.testing.assert_array_equal(model.get_model("vp"), velocity)
    survey = imaging.make_survey(case, cfg, case["pulse"])
    observation = imaging.SeismicData(survey)
    observation.data = {"p": case["obs"]}
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe["lr"])
    if band <= 5:
        coarse.register_grad_allreduce_hook(optimizer)
    else:
        optimizer.register_step_post_hook(model.after_update)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=recipe["decay_every"], gamma=recipe["decay"])
    loss = WindowedMisfit(case, band, kind, device)
    fwi = fwi_type(propagator=coarse.make_fast_propagator(model, survey, device, cfg), model=model,
                   loss_fn=loss, obs_data=observation, optimizer=optimizer, scheduler=scheduler,
                   gradient_processor=processor, regularization_fn=regularizer,
                   regularization_weights_x=[.25, 0.], regularization_weights_z=[.25, 0.],
                   waveform_normalize=False, cache_result=True, cache_result_epoch=1)
    return fwi, optimizer, scheduler


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def update(fwi, recipe, step, device):
    """运行一个全炮梯度更新，返回全局目标、Vp（m/s）及微批求解残差。"""
    fwi.forward(iteration=1, start_iter=step, batch_size=recipe["micro_batch"],
                checkpoint_segments=recipe["checkpoint_segments"])
    vp = fwi.iter_vp[-1].copy()
    summary = torch.tensor([fwi.iter_loss[-1], max(fwi.loss_fn.residuals, default=0.)],
                           device=device, dtype=torch.float64)
    if dist.is_initialized():
        dist.all_reduce(summary[:1], op=dist.ReduceOp.SUM)
        dist.all_reduce(summary[1:], op=dist.ReduceOp.MAX)
    native_loss, sinkhorn_residual = summary.tolist()
    if not np.isfinite(vp).all() or not np.isfinite([native_loss, sinkhorn_residual]).all():
        raise RuntimeError("更新含非有限 Vp、目标或 Sinkhorn 残差")
    for field in ("iter_vp", "iter_rho", "iter_loss", "cache_iter_index", "iter_vp_grad"):
        if hasattr(fwi, field):
            getattr(fwi, field).clear()
    fwi.loss_fn.residuals.clear()
    return vp, native_loss, sinkhorn_residual


def regional_errors(vp, case):
    """在统一物理域输出 Vp RMSE 与有符号偏差，单位 m/s。"""
    err = vp - case["vp"]
    left, right = case["x"] < 5000., case["x"] >= 12000.
    deep = case["z"] >= 3000.
    regions = dict(full=err, bottom500=err[deep], left=err[:, left], right=err[:, right],
                   bottom500_left=err[np.ix_(deep, left)], bottom500_right=err[np.ix_(deep, right)])
    return {name: dict(rmse_m_s=rms_fp64(values), bias_m_s=float(values.mean(dtype=np.float64)))
            for name, values in regions.items()}


def code_identity():
    """记录会影响训练、数据窗、CNN、正演及梯度的实际文件版本。"""
    folder = Path(__file__).resolve().parent
    examples = (Path(__file__).name, "prepare_marmousi_observations.py", "marmousi_working_window_common.py",
                "run_sc_wsuot_wide.py", "run_sc_wsuot_marmousi.py", "run_sc_wsuot_marmousi_incremental.py",
                "run_sc_wsuot_imaging.py", "run_sc_wsuot_small.py", "run_sc_wsuot_ablation.py")
    modules = ("ADFWI/dip/dip_acoustic_fwi.py", "ADFWI/dip/dip_acoustic_model.py", "ADFWI/dip/model/CNN.py",
               "ADFWI/fwi/acoustic_fwi.py", "ADFWI/fwi/misfit/ws_duot.py", "ADFWI/propagator/acoustic_propagator.py",
               "ADFWI/propagator/acoustic_split_pml.py", "ADFWI/propagator/gradient_process.py")
    return provenance([folder / name for name in examples] + [REPO / name for name in modules])


def run_band(root, manifest, band, kind, velocity, indices, recipe, output, rank, world, device):
    """按完整梯度更新原子保存模型、Adam、调度器和诊断，支持同配置续跑。"""
    if min(recipe["updates"], recipe["micro_batch"], recipe["checkpoint_segments"], recipe["decay_every"]) < 1:
        raise ValueError("迭代、微批、检查点分段与衰减间隔必须为正")
    if not np.isfinite(recipe["lr"]) or recipe["lr"] <= 0. or not 0. < recipe["decay"] <= 1.:
        raise ValueError("学习率或衰减倍率无效")
    if band <= 5:
        validate_depth_taper(recipe.get("depth_taper"))
    if band >= 8 and (not np.isfinite(recipe["tv_coefficient"]) or recipe["tv_coefficient"] <= 0. or
                      not np.isfinite(recipe["illumination_smoothing_m"]) or
                      recipe["illumination_smoothing_m"] < 12.5):
        raise ValueError("细网格需要明确的正 TV 系数和照明平滑长度")
    local = indices[coarse.shot_shard(len(indices), rank, world)]
    case = load_band(root, manifest, band, local)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        validate_recipe(output / "recipe.json", dict(recipe=recipe, model_config=case["config"], band=band,
                        kind=kind, shots=indices.tolist(), ranks=world, seed=SEED,
                        data_manifest_sha256=sha256(root / "manifest.json"),
                        start_sha256=hashlib.sha256(velocity.tobytes()).hexdigest(), code=code_identity()))
    coarse.dist_barrier()
    fwi, optimizer, scheduler = make_fwi(case, band, kind, velocity, recipe, world, device)
    checkpoint = output / "checkpoint.pt"
    history, models = [], []
    vp = velocity
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu")
        fwi.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        fwi.model.forward()
        history, models = state["history"], state["models"]
        vp = models[-1]
        np.testing.assert_allclose(fwi.model.get_model("vp"), vp, atol=1.e-3, rtol=0.)
    for step in range(len(history), recipe["updates"]):
        start = time.perf_counter()
        before = vp
        lr = optimizer.param_groups[0]["lr"]
        vp, loss, residual = update(fwi, recipe, step, device)
        synchronize(device)
        delta = vp - before
        delta_deep = delta[case["z"] >= 3000.]
        row = dict(update=step + 1, lr=lr, wall_s=time.perf_counter() - start, native_loss=loss,
                   update_rms_m_s=rms_fp64(delta), update_mean_m_s=float(delta.mean(dtype=np.float64)),
                   bottom500_update_rms_m_s=rms_fp64(delta_deep),
                   bottom500_update_mean_m_s=float(delta_deep.mean(dtype=np.float64)),
                   max_sinkhorn_residual_s2=residual, model_error=regional_errors(vp, case))
        history.append(row)
        models.append(vp)
        if rank == 0:
            temp = output / "checkpoint.pt.tmp"
            torch.save(dict(model=fwi.model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), history=history, models=models), temp)
            temp.replace(checkpoint)
            save_json(output / "history.json", history)
            print(f"{output.name} {step + 1}/{recipe['updates']} | Vp RMS 更新 {row['update_rms_m_s']:.3f} m/s", flush=True)
        coarse.dist_barrier()
    if rank == 0:
        save_json(output / "history.json", history)
        save_npz(output / "final.npz", vp=vp, x=case["x"], z=case["z"], history_vp=np.asarray(models))
    coarse.dist_barrier()
    return vp


def calibrate(root, manifest, indices, output, args, device):
    """在共同平滑初模上重用一次全炮梯度，实测每个目标的非线性首步 Adam 更新 RMS。"""
    results, stages = {}, {arm: {} for arm in ARMS}
    targets = {3: args.target_rms, 5: args.target_rms_5hz}
    depth_taper = None if args.no_depth_taper else validate_depth_taper(
        dict(start_m=args.depth_taper_start, end_m=args.depth_taper_end, minimum_multiplier=args.depth_taper_min))
    for band in (3, 5):
        target = targets[band]
        case = load_band(root, manifest, band, indices)
        for arm, kind in ARMS.items():
            recipe = dict(lr=1.e-4, updates=args.pilot_updates, micro_batch=args.micro_batch,
                          checkpoint_segments=args.checkpoint_segments, decay_every=50, decay=.75,
                          depth_taper=depth_taper)
            fwi, optimizer, scheduler = make_fwi(case, band, kind, case["start"], recipe, 1, device)
            initial = deepcopy(fwi.model.state_dict())
            first, loss, residual = update(fwi, recipe, 0, device)
            measurements = [dict(lr=recipe["lr"], update_rms_m_s=rms_fp64(first - case["start"]))]
            for _ in range(2):
                last = measurements[-1]
                if abs(last["update_rms_m_s"] / target - 1.) <= .02:
                    break
                if last["update_rms_m_s"] <= 0.:
                    raise RuntimeError("首步 Vp RMS 更新为零")
                rate = last["lr"] * target / last["update_rms_m_s"]
                fwi.model.load_state_dict(initial)
                # 每次试算都从相同权重、相同梯度和空 Adam 记忆出发。
                torch.optim.Adam(fwi.model.parameters(), lr=rate).step()
                fwi.model.forward()
                measurements.append(dict(lr=rate, update_rms_m_s=rms_fp64(fwi.model.get_model("vp") - case["start"])))
            best = min(measurements, key=lambda row: abs(row["update_rms_m_s"] - target))
            results[f"{band}hz_{arm}"] = dict(kind=kind, target_rms_m_s=target, trials=measurements, selected=best,
                                              native_loss=loss, max_sinkhorn_residual_s2=residual)
            recipe["lr"] = best["lr"]
            stages[arm][str(band)] = recipe
            del fwi, optimizer, scheduler, initial
        save_json(output / "calibration.json", dict(target_rms_m_s={str(b): t for b, t in targets.items()},
                  depth_taper=depth_taper, shot_indices=indices.tolist(), results=results,
                  data_manifest_sha256=sha256(root / "manifest.json"), code=code_identity()))
    checked = all(abs(row["selected"]["update_rms_m_s"] / row["target_rms_m_s"] - 1.) <= .05 for row in results.values())
    ratios = [results[f"{band}hz_A"]["selected"]["update_rms_m_s"] /
              results[f"{band}hz_B"]["selected"]["update_rms_m_s"] for band in (3, 5)]
    if not checked or not all(abs(ratio - 1.) <= .05 for ratio in ratios):
        raise RuntimeError(f"首步标定未达到目标与双臂相差 5% 的试验容差：{ratios}")
    save_json(output / "pilot_recipe.json", dict(stages=stages, shot_indices=indices.tolist(), depth_taper=depth_taper,
              targets_m_s={str(b): t for b, t in targets.items()},
              data_manifest_sha256=sha256(root / "manifest.json"), first_step_update_rms_ratios_A_over_B=ratios))


def benchmark(root, manifest, output, args, rank, world, device):
    """以 85 炮几何测速一轮 12.5 m L2，采集各卡耗时、峰值内存和同步差。"""
    if world != 2:
        raise ValueError("完整单轮测速需要 torchrun 启动双卡")
    band = 8
    ids = coarse.shot_shard(len(manifest["shots_m"]), rank, world)
    case = load_band(root, manifest, band, ids, benchmark=True)
    recipe = dict(lr=8., updates=1, micro_batch=args.micro_batch, checkpoint_segments=args.checkpoint_segments,
                  decay_every=1, decay=1., tv_coefficient=.05, illumination_smoothing_m=1600.)
    if rank == 0:
        validate_recipe(output / "recipe.json", dict(recipe=recipe, model_config=case["config"], band=band,
                        shots_per_rank=[43, 42], seed=SEED, surrogate_obs="zero pressure", code=code_identity(),
                        data_manifest_sha256=sha256(root / "manifest.json")))
        if (output / "benchmark.json").exists():
            raise FileExistsError("测速结果已存在，请使用新目录")
    coarse.dist_barrier()
    warm = dict(case, config=dict(case["config"], nt=128), pulse=case["pulse"][:128],
                source_x=case["source_x"][:1], obs=case["obs"][:1, :128].copy(), taper=case["taper"][:, :128],
                mask=case["mask"][:1], weight=case["weight"][:1])
    fwi, optimizer, scheduler = make_fwi(warm, band, "l2", case["start"], recipe, world, device)
    update(fwi, dict(recipe, micro_batch=1, checkpoint_segments=2), 0, device)
    del fwi, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    fwi, optimizer, scheduler = make_fwi(case, band, "l2", case["start"], recipe, world, device)
    synchronize(device)
    coarse.dist_barrier()
    start = time.perf_counter()
    vp, _, _ = update(fwi, recipe, 0, device)
    synchronize(device)
    coarse.dist_barrier()
    stats = dict(rank=rank, device=torch.cuda.get_device_name(device),
                 wall_s=time.perf_counter() - start, allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                 reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
                 capacity_gib=torch.cuda.get_device_properties(device).total_memory / 2**30)
    gathered = [None] * world
    dist.all_gather_object(gathered, stats)
    vp_tensor = torch.as_tensor(vp, device=device)
    reference = vp_tensor.clone()
    dist.broadcast(reference, src=0)
    difference = (vp_tensor - reference).abs().max()
    dist.all_reduce(difference, op=dist.ReduceOp.MAX)
    if rank == 0:
        save_json(output / "benchmark.json", dict(band_hz=band, pml_cells=CELLS[band], shots=85,
                  shots_per_rank=[43, 42], micro_batch=recipe["micro_batch"], checkpoint_segments=recipe["checkpoint_segments"],
                  wall_seconds_max=max(row["wall_s"] for row in gathered), ranks=gathered,
                  update_rms_m_s=rms_fp64(vp - case["start"]), max_rank_vp_difference_m_s=float(difference),
                  passed=float(difference) < 1.e-4))
    if float(difference) >= 1.e-4:
        raise RuntimeError("测速结束时双卡模型不一致")


def evaluate_holdout(case, velocity, output, device):
    """在下一频带对独立 7 炮估计初至时移，弱道和未匹配道计入未达标。"""
    cfg = case["config"]
    survey = imaging.make_survey(case, cfg, case["pulse"])
    model = imaging.make_model(velocity, case["rho"], cfg, device)
    prop = coarse.make_fast_propagator(model, survey, device, cfg)
    pred = np.empty_like(case["obs"])
    with torch.no_grad():
        for i in range(0, len(pred), 2):
            ids = np.arange(i, min(i + 2, len(pred)))
            pred[ids] = prop.forward(shot_index=ids, checkpoint_segments=0)["p"].cpu().numpy()
    if not np.isfinite(pred).all():
        raise RuntimeError("留出炮压力含非有限值")
    obs, syn = case["obs"] * case["taper"], pred * case["taper"]
    report, lag, corr = coarse.arrival_qc(obs, syn, dict(stage1_mask=case["mask"]),
                                         dict(dt_s=cfg["dt_s"], bands={str(coarse.LOW_BAND): {
                                             "source_peak_hz": case["peak_hz"]}}))
    offset = case["offset"]
    passed = np.isfinite(lag) & (np.abs(lag) < report["half_cycle_ms"])
    eligible = offset < (12000. if cfg["dx_m"] == 25. else 10000.)
    if cfg["dx_m"] == 25.:
        eligible &= offset >= 500.
    bins = {}
    for lo, hi in ((0, 5), (5, 8), (8, 10), (10, 12)):
        selected = eligible & (offset >= lo * 1000.) & (offset < hi * 1000.)
        if selected.any():
            bins[f"{lo}_{hi}km"] = dict(eligible=int(selected.sum()), weak=int((selected & ~case["mask"]).sum()),
                                        matched=int((selected & np.isfinite(lag)).sum()),
                                        pass_fraction=float(passed[selected].mean()))
    summary = dict(half_period_ms=report["half_cycle_ms"], spectrum_peak_hz=case["peak_hz"],
                   counts_and_lags_active=report, pass_fraction=float(passed[eligible].mean()), bins=bins,
                   pressure_relative_rms=rms_fp64((syn - obs).transpose(0, 2, 1)[case["mask"]]) /
                   rms_fp64(obs.transpose(0, 2, 1)[case["mask"]]), model_error=regional_errors(velocity, case))
    save_npz(output / "holdout.npz", vp=velocity, x=case["x"], z=case["z"], time_s=case["t"],
             shot_indices=case["shot_indices"], shot_m=case["shot_m"], offset_m=offset, active=case["mask"],
             observed=case["obs"], synthetic=pred, taper=case["taper"], lag_ms=lag, xcorr=corr)
    save_json(output / "holdout.json", summary)
    return summary


def handoff(root, manifest, input_root, output, arm, device, gate_recipe):
    """以物理坐标将 25 m 终模插值到 12.5 m，结合原始细网格真值及 8 Hz 留出炮验收。"""
    model_path = input_root / arm / "band_5hz/final.npz"
    data_digest = sha256(root / "manifest.json")
    model_recipe = read_json(model_path.with_name("recipe.json"))
    if (model_recipe["data_manifest_sha256"] != data_digest or model_recipe["band"] != 5 or
            model_recipe["kind"] != ARMS[arm]):
        raise ValueError("升格输入的 25 m 终模与数据归档或目标函数不一致")
    limits = read_json(gate_recipe) if gate_recipe is not None else None
    if limits is not None:
        if not 0. < limits.get("min_half_cycle_pass_fraction", 0.) <= 1.:
            raise ValueError("升格需给出有效的半周期达标率下限 min_half_cycle_pass_fraction")
        if "max_rmse_m_s" in limits:
            max_rmse = limits["max_rmse_m_s"]
            if (set(max_rmse) != {"full", "bottom500", "left", "right"} or
                    not all(np.isfinite(limit) and limit > 0. for limit in max_rmse.values())):
                raise ValueError("升格需给出全域、深部、左右侧翼的正 RMSE 上限")
        else:
            required = ("max_bottom500_rmse_m_s", "max_pressure_relative_rms",
                        "max_structure_rmse_m_s", "max_low_wavenumber_slowness_rmse_us_m")
            if not all(key in limits and np.isfinite(limits[key]) and limits[key] > 0. for key in required):
                raise ValueError(f"升格护栏需包含 {required}")
    source_digest = sha256(model_path)
    validate_recipe(output / "recipe.json", dict(data_manifest_sha256=data_digest, source_sha256=source_digest,
                    arm=arm, limits=limits, code=code_identity()))
    fine_case = load_band(root, manifest, 8, np.asarray(HOLDOUT))
    with np.load(model_path) as model:
        source_vp = model["vp"]
        np.testing.assert_array_equal(model["z"], fine_case["z"][::2])
        np.testing.assert_array_equal(model["x"], fine_case["x"][::2])
        interpolate = RegularGridInterpolator((model["z"], model["x"]), source_vp, bounds_error=True)
    zz, xx = np.meshgrid(fine_case["z"], fine_case["x"], indexing="ij")
    vp = interpolate((zz, xx)).astype(np.float32)
    np.testing.assert_array_equal(vp[::2, ::2], source_vp)
    summary = evaluate_holdout(fine_case, vp, output, device)
    fine_dx = float(fine_case["x"][1] - fine_case["x"][0])
    metrics = model_metrics(vp, fine_case["vp"], fine_case["z"], fine_dx)
    start_metrics = model_metrics(fine_case["start"], fine_case["vp"], fine_case["z"], fine_dx)
    summary["model_metrics"] = metrics
    summary["start_model_metrics"] = start_metrics
    if limits is not None:
        if "max_rmse_m_s" in limits:
            max_rmse = limits["max_rmse_m_s"]
            tests = dict(
                holdout_half_cycle=summary["pass_fraction"] >= limits["min_half_cycle_pass_fraction"],
                regional_rmse=all(summary["model_error"][key]["rmse_m_s"] <= limit for key, limit in max_rmse.items()),
            )
        else:
            tests = dict(
                holdout_half_cycle=summary["pass_fraction"] >= limits["min_half_cycle_pass_fraction"],
                waveform_rms=summary["pressure_relative_rms"] < limits["max_pressure_relative_rms"],
                slowness_rmse=metrics["low_wavenumber_slowness_rmse_us_m"] < limits["max_low_wavenumber_slowness_rmse_us_m"],
                structure_rmse=metrics["structure_rmse_m_s"] < limits["max_structure_rmse_m_s"],
                bottom500_guard=summary["model_error"]["bottom500"]["rmse_m_s"] <= limits["max_bottom500_rmse_m_s"],
            )
        summary["gate_tests"] = tests
        summary["passed"] = all(tests.values())
    summary.update(arm=arm, source_sha256=source_digest, training_shot_indices=model_recipe["shots"],
                   data_manifest_sha256=data_digest, handoff_sha256=sha256(output / "holdout.npz"),
                   limits=limits, start_model_error=regional_errors(fine_case["start"], fine_case))
    save_json(output / "handoff.json", summary)


def select_shots(manifest, count):
    """在固定训练炮内取等索引间距子集，留出炮始终独立。"""
    train = np.asarray(manifest["train_shot_indices"])
    if count > len(train):
        raise ValueError("请求的训练炮数超过 78")
    return train[np.linspace(0, len(train) - 1, count).round().astype(int)]


def compare(input_root, output, digest):
    """按同一物理指标汇总双臂短程轨迹和 5/8 Hz 留出炮。"""
    bands, arrivals = {}, {}
    for band in (3, 5):
        rows = {}
        recipes = {}
        for arm in ARMS:
            folder = input_root / "coarse" / arm / f"band_{band}hz"
            recipe = read_json(folder / "recipe.json")
            if recipe["data_manifest_sha256"] != digest:
                raise ValueError("双臂训练记录使用了不同观测归档")
            recipes[arm] = recipe
            history = read_json(folder / "history.json")
            regions = history[-1]["model_error"]
            best = {}
            for name in regions:
                row = min(history, key=lambda entry: entry["model_error"][name]["rmse_m_s"])
                best[name] = dict(update=row["update"], rmse_m_s=row["model_error"][name]["rmse_m_s"])
            rows[arm] = dict(first_update_rms_m_s=history[0]["update_rms_m_s"], updates=len(history),
                             final_model_error=regions, lowest_rmse_in_trajectory=best)
        for key in ("model_config", "shots", "ranks", "seed"):
            if recipes["A"][key] != recipes["B"][key]:
                raise ValueError(f"双臂对照条件不同：{key}")
        bands[str(band)] = rows
    for level, file, frequency in (("coarse", "holdout.json", 5), ("handoff", "handoff.json", 8)):
        scores = {arm: read_json(input_root / level / arm / file) for arm in ARMS}
        arrivals[str(frequency)] = dict(arms=scores, pass_fraction_B_minus_A=
                                        scores["B"]["pass_fraction"] - scores["A"]["pass_fraction"],
                                        rmse_B_minus_A_m_s={name: scores["B"]["model_error"][name]["rmse_m_s"] -
                                            scores["A"]["model_error"][name]["rmse_m_s"]
                                            for name in scores["A"]["model_error"]})
    save_json(output / "comparison.json", dict(data_manifest_sha256=digest, training=bands, holdout=arrivals))


def dispatch(args, manifest, rank, world, device):
    root, output = args.data, args.out
    if args.action == "calibrate":
        calibrate(root, manifest, select_shots(manifest, args.shots), output, args, device)
    elif args.action == "benchmark":
        benchmark(root, manifest, output, args, rank, world, device)
    elif args.action == "handoff":
        handoff(root, manifest, args.input, output, args.arm, device, args.gate_recipe)
    elif args.action == "compare":
        compare(args.input, output, sha256(root / "manifest.json"))
    else:
        config = read_json(args.recipe)
        digest = sha256(root / "manifest.json")
        if config["data_manifest_sha256"] != digest:
            raise ValueError("实验方案与观测归档不匹配")
        indices = np.asarray(config["shot_indices"], dtype=int)
        train = np.asarray(manifest["train_shot_indices"])
        if not len(indices) or len(np.unique(indices)) != len(indices) or not np.isin(indices, train).all():
            raise ValueError("实验方案的炮号存在重复、越界或留出炮")
        stages = config["stages"][args.arm]
        if args.action == "coarse":
            with np.load(root / "coarse.npz") as grid:
                vp = grid["start"]
            bands, kind = (3, 5), ARMS[args.arm]
        else:
            gate = read_json(args.input / "handoff.json")
            path = args.input / "holdout.npz"
            if (not gate.get("passed") or gate["arm"] != args.arm or gate["data_manifest_sha256"] != digest or
                    sha256(path) != gate["handoff_sha256"]):
                raise ValueError("12.5 m 精修需要同臂、同数据归档的已通过交接结果")
            with np.load(path) as archive:
                vp = archive["vp"]
            np.testing.assert_array_equal(np.sort(indices), train)
            np.testing.assert_array_equal(np.sort(gate["training_shot_indices"]), train)
            bands, kind = (8, 11), "l2"
        for band in bands:
            vp = run_band(root, manifest, band, kind, vp, indices, stages[str(band)],
                          output / f"band_{band}hz", rank, world, device)
        if rank == 0:
            last = bands[-1]
            case = load_band(root, manifest, last, np.asarray(HOLDOUT))
            evaluate_holdout(case, vp, output, device)
        coarse.dist_barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "benchmark", "coarse", "handoff", "fine", "compare"))
    parser.add_argument("--data", required=True, type=Path, help="85 炮归档目录")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--recipe", type=Path, help="频档迭代、学习率、微批及正则化的冻结方案")
    parser.add_argument("--input", type=Path, help="交接前的双臂根目录或精修前的交接目录")
    parser.add_argument("--gate-recipe", type=Path, help="min_half_cycle_pass_fraction 与分区 max_rmse_m_s")
    parser.add_argument("--shots", type=int, default=9, help="标定使用的等间距训练炮数")
    parser.add_argument("--pilot-updates", type=int, default=20)
    parser.add_argument("--target-rms", type=float, default=DEFAULT_TARGET_RMS[3], help="3 Hz 首步速度更新目标 RMS（m/s）")
    parser.add_argument("--target-rms-5hz", type=float, default=DEFAULT_TARGET_RMS[5], help="5 Hz 首步速度更新目标 RMS（m/s）")
    parser.add_argument("--micro-batch", type=int, default=5)
    parser.add_argument("--checkpoint-segments", type=int, default=32)
    parser.add_argument("--depth-taper-start", type=float, default=DEFAULT_DEPTH_TAPER["start_m"])
    parser.add_argument("--depth-taper-end", type=float, default=DEFAULT_DEPTH_TAPER["end_m"])
    parser.add_argument("--depth-taper-min", type=float, default=DEFAULT_DEPTH_TAPER["minimum_multiplier"])
    parser.add_argument("--no-depth-taper", action="store_true", help="关闭 25 m CNN 深度增量衰减")
    args = parser.parse_args()
    if (min(args.shots, args.pilot_updates, args.micro_batch, args.checkpoint_segments) < 1 or
            not np.isfinite(args.target_rms) or args.target_rms <= 0. or
            not np.isfinite(args.target_rms_5hz) or args.target_rms_5hz <= 0.):
        parser.error("炮数、迭代、微批、检查点分段和首步目标都必须为正")
    if args.action in ("coarse", "fine", "handoff") and not args.arm:
        parser.error("此入口需要 --arm")
    if args.action in ("coarse", "fine") and not args.recipe:
        parser.error("此入口需要 --recipe")
    if args.action in ("handoff", "fine", "compare") and not args.input:
        parser.error("此入口需要 --input")
    manifest = read_json(args.data / "manifest.json")
    np.testing.assert_array_equal(manifest["holdout_shot_indices"], HOLDOUT)
    np.testing.assert_array_equal(manifest["train_shot_indices"], np.setdiff1d(np.arange(85), HOLDOUT))
    torch.set_num_threads(2)
    rank, world, device = coarse.init_distributed(args.device)
    try:
        if args.action in ("calibrate", "handoff", "compare") and world != 1:
            parser.error("标定、交接和汇总使用单进程")
        lock = None
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            lock = (args.out / ".lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            save_json(args.out / "run_status.json", dict(state="running", action=args.action, pid=os.getpid()))
        coarse.dist_barrier()
        try:
            dispatch(args, manifest, rank, world, device)
        except Exception as exc:
            if rank == 0:
                save_json(args.out / "run_status.json", dict(state="failed", action=args.action, error=repr(exc)))
            raise
        else:
            if rank == 0:
                save_json(args.out / "run_status.json", dict(state="completed", action=args.action, pid=os.getpid()))
        finally:
            if lock is not None:
                lock.close()
    finally:
        coarse.cleanup_distributed()


if __name__ == "__main__":
    main()
