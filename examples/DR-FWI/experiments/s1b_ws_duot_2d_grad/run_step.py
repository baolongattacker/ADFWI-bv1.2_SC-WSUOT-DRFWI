"""S1b-1 合成 Marmousi 单步诊断。每组一次全炮反传，投影后仅复测一次。"""
from copy import deepcopy
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import os
import platform
import random
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DR = HERE.parents[1]
ROOT = DR.parents[1]
sys.path[:0] = [str(ROOT), str(DR)]
from workflow import config, model_loss as ml, engine, evaluate
from workflow.data_io import load_custom_bundle, read_json, require, save_json, save_npz, sha256
from marmousi_working_window_common import rel_l2_fp64
from ADFWI.propagator.acoustic_deepwave import cuda_memory_snapshot, release_cuda_cache

FROZEN = HERE.parent / "a100_multiscale_v4_dw/frozen"
OUT = HERE / "results"
DEVICE = "cuda:0"
LOCK = {
    "manifest.json": "b8fd9f0e2684ece1de3ac09477c084d7a2dbf87571a4962924077d0f40f39c3d",
    "bands/band_8p5.npz": "3196b32051d01cd9189d78666c3327199ceb9822d07c25703103b139695900a6",
    "bands/band_15.npz": "506e6c6aa39b2df3da9602e0ac7e8ab65ea2cd8dd193d7605623295843fb9d9e",
    "models_and_geometry.npz": "b5c5f2b7e931a0f6970b7644a9c193b34355c3c18d8a0b4c2d1a09430e29f7c7",
}
SAFE = dict(relative_tolerance=True, tolerance=1e-5, cache_observed=True,
            chunk_size=1024, symmetric_self=True, normalize_mass=False)
ARMS = {
    "B0_l2_peak": ("l2_peak", None),
    "B1_ws_l2": ("ws_l2", SAFE),
    "B2_ws_base": ("ws_duot", SAFE),
    "B3_ws_rho012": ("ws_duot", dict(SAFE, rho=.12)),
    "B4_ws_m6a": ("ws_duot", dict(SAFE, normalize_mass=True)),
    "B5a_ws_lowfreq": ("ws_duot", dict(SAFE, frequencies=[3., 5., 7.5], rho_ref=.04)),
    "B5b_ws_perband": ("ws_duot", dict(SAFE, frequencies=[3., 5., 7.5], per_band_matched=True, rho_ref=.035)),
    "B6_hybrid_step1": ("hybrid", SAFE),
}
NAMES = list(ARMS)
SHARDS = [[0, 2, 3, 7], [1, 4, 5, 6]]
SIX = DR / "configs/ablation/marmousi_six.yaml"
TEMPLATE = DR / "configs/marmousi_12p5m_dw/grid_stage1_hybrid.yaml"


def inputs():
    """核对冻结文件及单步配方，返回八组配置与两带 [炮,时间,道] 数据。"""
    require(version("deepwave") == "0.1.0", "Deepwave 版本不符")
    require({k: sha256(FROZEN/k) for k in LOCK} == LOCK, "冻结输入 SHA-256 不符")
    six = read_json(SIX)
    base = read_json(TEMPLATE)
    require(six["hybrid_calibration"] == base["training"]["hybrid_calibration"]
            == dict(mode="grad_norm_ratio", target_ratio=.25, schedule=[.5, 2.5]), "Hybrid 规则不符")
    base["observations"] = str(FROZEN.relative_to(ROOT))
    base["training"].update(updates=1, first_step_rms_targets_m_s=[2.], allow_segment_fallback=False)
    configs, resolved = {}, {}
    for name, (kind, ws) in ARMS.items():
        cfg = deepcopy(base)
        tr = cfg["training"]
        tr["loss_type"] = kind
        if kind != "hybrid":
            tr.pop("hybrid_calibration")
        if ws:
            tr["ws_config"] = ws
            resolved[name] = ml.resolve_ws_params(.001, 5501, cfg["band_hz"], ws)
        path = HERE/"configs"/(name+".json")
        if not path.exists():
            save_json(path, cfg)
        configs[name] = config.load_config(path, training=True)
        require(configs[name] == cfg, "已有配置不一致")
    require(resolved[NAMES[6]]["bands"][0]["rho"] <= .56, "最低频 ρ 超限")
    params = resolved[NAMES[2]]
    require(list(params["frequencies"]) == [4.4,6.4,8.] and params["J"] == 8
            and abs(params["epsilon"]-.01320054)<5e-9 and abs(params["rho"]-.33001358)<5e-9, "基准尺度漂移")
    bundles = {}
    for key, hi in [("band_8p5",8.5), ("band_15",15.)]:
        b = load_custom_bundle(FROZEN, dict(base, band_hz=[2.5, hi]))
        require(b["water_rows"] == 37 and b["bounds"] == (1400.,4800.) and b["obs_preprocessed"]
                and b["case"]["dx_m"] == b["case"]["dz_m"] == 12.5 and b["dt_s"] == .001
                and b["obs"].shape == (24,5501,151) and b["holdout_obs"].shape == (4,5501,151)
                and b["data"]["start"].shape == (221,601) and b["mask"].all(), "归档参数不符")
        bundles[key] = b
    return configs, resolved, bundles


def now():
    """CUDA 同步后取墙钟秒数，供各计算阶段计时。"""
    torch.cuda.synchronize()
    return perf_counter()


class TimedProp:
    """转发原传播器并用压力梯度到达时刻分隔失配反传与波场反传，单位 s。"""
    def __init__(self, prop):
        self.prop = prop
        self.rows = []

    def forward(self, **kwargs):
        """按原炮序调用 Deepwave 并原样返回压力与梯度路径。"""
        t = now()
        pred = self.prop.forward(**kwargs)
        row = dict(start=t, forward_end=now(), indices=kwargs["shot_index"].tolist(),
                   step_ratio=int(self.prop.last_run_info.step_ratio))
        self.rows.append(row)
        if pred["p"].requires_grad:
            pred["p"].register_hook(lambda grad: row.update(misfit_end=now()))
        return pred


def measured(prop, loss, obs, tr, backward):
    """运行一次工作流 24 炮目标，返回标量、两批分段墙钟秒数及收敛记录。"""
    clock = TimedProp(prop)
    t = now()
    value = ml.objective(clock, loss, obs, tr, backward=backward)
    end = now()
    require([r["indices"] for r in clock.rows] == [list(range(12)),list(range(12,24))], "炮序不符")
    times = dict(wall_s=end-t, forward_s=0., misfit_s=0., backward_s=0.)
    for row, stop in zip(clock.rows, [clock.rows[1]["start"], end]):
        mid = row["misfit_end"] if backward else stop
        times["forward_s"] += row["forward_end"] - row["start"]
        times["misfit_s"] += mid - row["forward_end"]
        times["backward_s"] += stop - mid
    return dict(loss=value, times=times, batches=clock.rows, components=list(loss.components),
                sinkhorn_iter_residual_s2=list(loss.sinkhorn))


def calibrate(prop, network, stage, cfg, bundle, previous, mask):
    """固定一份平滑梯度，投影后按沉积层 FP64 RMS 细化空 Adam 步长，单位 m/s。"""
    opt, _ = engine._make_optimizer_and_scheduler(network, stage, cfg["training"])
    empty = deepcopy(opt.state_dict())
    def restore():
        """每次试算恢复同一初模和空动量，梯度始终不变。"""
        with torch.no_grad():
            network.vp.copy_(previous)
        opt.load_state_dict(deepcopy(empty))

    velocity = lambda: engine._velocity(prop)
    target = 2.
    _, best, trials = engine.adam_rms_candidate(opt, restore, velocity, previous, mask, target, stage["lr"])
    # 固定方向下，限幅后的更新 RMS 随学习率单调。仅试算参数，不额外传播。
    lo, hi = 0., float("inf")
    lr = best["lr"]
    for _ in range(32):
        restore()
        opt.param_groups[0]["lr"] = lr
        opt.step()
        candidate = velocity()
        rms = float((candidate-previous)[mask].double().square().mean().sqrt())
        require(np.isfinite(rms) and rms > 0, "无效 RMS")
        trials.append(dict(lr=lr, rms_m_s=rms))
        if abs(rms-target) < 1e-8:
            break
        if rms < target:
            lo = lr
        else:
            hi = lr
        nxt = lr*target/rms
        if not lo < nxt < hi or np.float32(nxt) == np.float32(lr):
            nxt = (lo+hi)/2 if np.isfinite(hi) else lr*1.00001
        if np.float32(nxt) == np.float32(lr):
            break
        lr = nxt
    best = min(trials, key=lambda r: abs(r["rms_m_s"]-target))
    restore()
    opt.param_groups[0]["lr"] = best["lr"]
    opt.step()
    candidate = velocity()
    guard = engine._make_guard(cfg, bundle, DEVICE).inspect(previous, candidate)
    require(not guard["reasons"] and abs(guard["rms_m_s"]-target) <= 1e-6, str(guard))
    require(int(opt.state[network.vp]["step"]) == 1, "Adam 步数异常")
    return candidate, dict(lr=best["lr"], trials=trials, guard=guard,
                           water_max_m_s=float((candidate-previous)[~mask].abs().max()))


def holdout(fields, vp):
    """对给定 Vp [z,x] m/s，返回各频带整体及各留出炮无量纲相对 L2。"""
    result = {}
    for key, (ref, predict) in fields.items():
        pred = predict(vp)
        result[key] = [rel_l2_fp64(pred, ref)] + [rel_l2_fp64(a,b) for a,b in zip(pred,ref)]
    return result


def run_one(name, cfg, bundle, fields, gpu):
    """单组一次梯度及等 RMS 首步，保存原始/平滑梯度、投影速度和实测数据。"""
    stage, = config.resolve_stages(cfg)
    tr = cfg["training"]
    release_cuda_cache()
    torch.cuda.reset_peak_memory_stats()
    print(datetime.now().isoformat(), name, "start", flush=True)
    prop, net, loss = ml.build_stage(cfg, bundle, bundle["data"]["start"], DEVICE, stage=stage)
    require(isinstance(net, ml.PhysicalGrid), "必须为物理网格")
    previous = engine._velocity(prop)
    np.testing.assert_array_equal(previous.cpu().numpy(), bundle["data"]["start"])
    mask = torch.as_tensor(bundle["sediment"], device=DEVICE)
    obs = torch.as_tensor(bundle["obs"], device=DEVICE)
    hybrid = None
    if name == NAMES[7]:
        # B2 和 B0 各已完成一次全炮反传，不重复计算标定分量。
        grads = [torch.as_tensor(np.load(OUT/(NAMES[i]+".npz"))["g_raw"],device=DEVICE) for i in (2,0)]
        stats = ml.hybrid_gradient_metrics(grads, mask, 1.)
        base = stage["hybrid_calibration"]["target_ratio"] * stats["gradient_norm_ratio_ws_over_l2"]
        loss.hybrid_weight = base * ml.hybrid_multiplier(stage, 1)
        hybrid = dict(lambda0=base, weight=loss.hybrid_weight, delayed=NAMES[2])
    t = now()
    before = measured(prop, loss, obs, tr, True)
    raw = net.vp.grad.detach().clone()
    ml._apply_grid_gradient_smoothing(net, 37, stage["grad_sigma_zx"])
    smooth = net.vp.grad.detach()
    require(bool(torch.isfinite(raw).all() & torch.isfinite(smooth).all()) and not bool(smooth[:37].any()), "梯度异常")
    if hybrid:
        expected = grads[0]+loss.hybrid_weight*grads[1]
        hybrid["linear_combination_relative_l2"] = float((raw-expected)[mask].double().norm()/expected[mask].double().norm())
    vp, step = calibrate(prop, net, stage, cfg, bundle, previous, mask)
    after = measured(prop, loss, obs, tr, False)
    train_s = now()-t
    mem = cuda_memory_snapshot()
    require(mem["peak_reserved_fraction"] <= tr["memory_hard_limit_fraction"], "显存超出统一硬上限")
    np.testing.assert_array_equal(vp.cpu().numpy(), engine._velocity(prop).cpu().numpy())
    vp1 = vp.cpu().numpy()
    held = holdout(fields, vp1)
    total_s = now()-t
    path = OUT/(name+".npz")
    save_npz(path, g_raw=raw.cpu().numpy(), g_smooth=smooth.cpu().numpy(), vp1=vp1,
             delta_vp=(vp-previous).cpu().numpy())
    row = dict(name=name, gpu=gpu, before=before, after=after, step=step, hybrid=hybrid,
               train_s=train_s, including_holdout_s=total_s, memory=mem, holdout=held,
               arrays_sha256=sha256(path), loss_decrease_fraction=1-after["loss"]/before["loss"])
    save_json(OUT/(name+".json"), row)
    print(datetime.now().isoformat(), name, "done", before["loss"], after["loss"], step["guard"]["rms_m_s"], flush=True)


def main(gpu):
    """按固定分组执行短诊断，记录版本、设备、输入指纹和完成状态。"""
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configs, resolved, bundles = inputs()
    b = bundles["band_8p5"]
    props = torch.cuda.get_device_properties(0)
    sources = [Path(__file__), SIX, TEMPLATE, DR/"marmousi_working_window_common.py",
               *(DR/"workflow"/(n+".py") for n in ("config","data_io","engine","evaluate","model_loss","_step_guard")),
               *(ROOT/"ADFWI"/n for n in ("fwi/misfit/ws_duot.py","model/acoustic_model.py",
                                           "propagator/acoustic_propagator.py","propagator/acoustic_deepwave.py"))]
    info = dict(host=platform.node(), gpu=props.name, uuid=str(props.uuid), pid=os.getpid(),
                git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources},
                frozen=str(FROZEN), sha256=LOCK, python=sys.executable, python_version=platform.python_version(),
                packages={n: version(n) for n in ("numpy","torch","deepwave","scipy","matplotlib")},
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), seed=1234,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                initial="init_linear_fine", shape_zx=[221,601], water_rows=37, vp_bounds_m_s=b["bounds"],
                train=b["ids"].tolist(), holdout=b["holdout_ids"].tolist(), resolved=resolved,
                names=[NAMES[i] for i in SHARDS[gpu]], started=datetime.now().astimezone().isoformat())
    require(not info["matmul_tf32"] and not info["cudnn_tf32"], "TF32 未关闭")
    manifest = OUT/f"gpu{gpu}.json"
    if manifest.exists():
        old = read_json(manifest)
        for k in ("source_sha256","sha256","uuid","packages"):
            require(info[k] == old[k], "续算条件已变")
        info["previous_pid"] = old["pid"]
    save_json(manifest, info)
    fields = {k:evaluate.holdout_fields(dict(configs[NAMES[0]],band_hz=[2.5,hi]),bundles[k],DEVICE)
              for k,hi in (("band_8p5",8.5),("band_15",15.))}
    if gpu == 0 and not (OUT/"initial.json").exists():
        save_json(OUT/"initial.json", holdout(fields, b["data"]["start"]))
    for name in info["names"]:
        if (OUT/(name+".json")).exists():
            require(read_json(OUT/(name+".json"))["arrays_sha256"] == sha256(OUT/(name+".npz")), "已存档结果异常")
            continue
        run_one(name, configs[name], b, fields, gpu)
    info["finished"] = datetime.now().astimezone().isoformat()
    save_json(manifest, info)


if __name__ == "__main__":
    main(int(sys.argv[1]))
