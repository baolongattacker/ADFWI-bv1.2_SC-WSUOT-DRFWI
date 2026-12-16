"""读取实验 YAML 和启动器冻结的参数。支持 ADFWI 与 Deepwave 双后端及多阶段配置。"""

from copy import deepcopy
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]

VALIDATED_LOSSES = ("l2_squared", "l2_peak", "ws_duot", "ws_l2", "hybrid")
VALIDATED_METHODS = ("grid", "smooth_grid", "deep_cnn")
VALIDATED_BACKENDS = ("adfwi", "deepwave")
WS_SCALE_KEYS = ("J", "epsilon", "rho", "time_bin")
WS_REFERENCE_KEYS = ("rho_ref", "epsilon_ref", "bin_dt_ref")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"配置键重复：{key}")
        result[key] = value
    return result


def read_yaml(path):
    """读取 YAML 1.2 的 JSON 子集，保持配置在现有环境中可用。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}：请使用仓库示例的 JSON 格式 YAML（{error}）") from error


def resolve(value):
    """仓库相对路径和绝对路径均可用于配置。"""
    return (REPO / value).resolve()


def fields(values, required, optional=()):
    if not isinstance(values, dict):
        raise ValueError("配置必须为映射")
    missing = sorted(set(required) - values.keys())
    extra = sorted(values.keys() - set(required) - set(optional))
    if missing or extra:
        raise ValueError(f"配置缺少 {missing}，未知字段 {extra}")


def positive(value, *, integer=False):
    if isinstance(value, bool):
        return False
    return (type(value) is int if integer else type(value) in (float, int)) and math.isfinite(value) and value > 0


def nonnegative(value, *, integer=False):
    if isinstance(value, bool):
        return False
    return (type(value) is int if integer else type(value) in (float, int)) and math.isfinite(value) and value >= 0


def resolve_backend(cfg):
    """返回规范化后端名：缺省兼容历史配置，回落为 'adfwi'。"""
    backend = cfg.get("backend", "adfwi")
    if backend not in VALIDATED_BACKENDS:
        raise ValueError(f"未知后端 {backend!r}，仅支持 {VALIDATED_BACKENDS}")
    return backend


def _validate_band(band, *, dataset, backend):
    if backend == "adfwi" and dataset == "marmousi_221x601":
        if type(band) is not int or band not in (6, 10):
            raise ValueError("221×601 Split-PML 频带须为 6 或 10 Hz")
        return
    if backend == "adfwi" and dataset == "marmousi_25m":
        if type(band) is not int or band not in (3, 5):
            raise ValueError("25 m Split-PML 频带须为 3 或 5 Hz")
        return
    if positive(band):
        return
    if isinstance(band, list) and len(band) == 2 and all(positive(v) for v in band) and band[0] < band[1]:
        return
    raise ValueError(f"无效频带配置：{band!r}（须为正数或递增二元区间 [f_low, f_high]）")


def _validate_pml(pml, *, dataset, backend, band_hz=None):
    if not isinstance(pml, dict):
        raise ValueError("pml 配置必须为映射")
    if backend == "adfwi":
        fields(pml, ("type", "cells"), ("free_surface",))
        if pml["type"] != "split_pml" or not positive(pml["cells"], integer=True):
            raise ValueError("adfwi 后端仅支持 split_pml 且 cells 须为正整数")
        if dataset in ("marmousi_221x601", "marmousi_25m"):
            allowed = {6: 64, 10: 64} if dataset == "marmousi_221x601" else {3: 96, 5: 112}
            if band_hz is not None and (type(band_hz) is not int or band_hz not in allowed
                                        or pml["cells"] != allowed[band_hz]):
                raise ValueError("频带与冻结 Split-PML 配方不一致")
    else:
        fields(pml, ("type", "cells", "max_vel_m_s", "pml_freq_hz", "accuracy", "strict_step_ratio_one"),
               ("free_surface",))
        if pml["type"] != "deepwave_cpml":
            raise ValueError("deepwave 后端必须使用 pml.type='deepwave_cpml'")
        if not positive(pml["cells"], integer=True):
            raise ValueError("deepwave_cpml 的 cells 须为正整数")
        if not positive(pml["max_vel_m_s"]):
            raise ValueError("deepwave_cpml 必须显式锁定正的 max_vel_m_s")
        if not positive(pml["pml_freq_hz"]):
            raise ValueError("deepwave_cpml 必须显式锁定正的 pml_freq_hz")
        if type(pml["accuracy"]) is not int or pml["accuracy"] not in (2, 4, 6, 8):
            raise ValueError("deepwave_cpml 的 accuracy 须为 2/4/6/8")
        if type(pml["strict_step_ratio_one"]) is not bool:
            raise ValueError("deepwave_cpml 的 strict_step_ratio_one 须为布尔值")
    if "free_surface" in pml and type(pml["free_surface"]) is not bool:
        raise ValueError("pml.free_surface 须为布尔值")


def _validate_preprocessing(prep):
    fields(prep, (), ("subtract_direct", "record_taper_s"))
    if "subtract_direct" in prep and type(prep["subtract_direct"]) is not bool:
        raise ValueError("preprocessing.subtract_direct 须为布尔值")
    if "record_taper_s" in prep and not nonnegative(prep["record_taper_s"]):
        raise ValueError("preprocessing.record_taper_s 须为非负有限数值")


def _validate_ws_config(ws_cfg):
    boolean_keys = ("cache_observed", "pre_trace_normalize", "relative_tolerance",
                    "normalize_mass", "symmetric_self", "per_band_matched")
    fields(ws_cfg, (), ("frequencies", "chunk_size", "amplitude_floor", "mass_floor",
                        "tolerance", "max_iter", *WS_SCALE_KEYS, *WS_REFERENCE_KEYS, *boolean_keys))
    for key in boolean_keys:
        if key in ws_cfg and type(ws_cfg[key]) is not bool:
            raise ValueError(f"ws_config.{key} 须为布尔值")
    if "frequencies" in ws_cfg:
        freqs = ws_cfg["frequencies"]
        if not isinstance(freqs, list) or not freqs or not all(positive(v) for v in freqs):
            raise ValueError("ws_config.frequencies 须为非空正数列表")
    for key in ("J", "time_bin", "chunk_size", "max_iter"):
        if key in ws_cfg and not positive(ws_cfg[key], integer=True):
            raise ValueError(f"ws_config.{key} 须为正整数")
    for key in ("epsilon", "rho", "amplitude_floor", "mass_floor", "tolerance", *WS_REFERENCE_KEYS):
        if key in ws_cfg and not positive(ws_cfg[key]):
            raise ValueError(f"ws_config.{key} 须为正数")
    if ws_cfg.get("per_band_matched") and any(key in ws_cfg for key in WS_SCALE_KEYS):
        raise ValueError("ws_config.per_band_matched=True 与 J、epsilon、rho、time_bin 标量覆盖互斥")


def _validate_guard_config(guard_cfg):
    fields(guard_cfg, (), ("max_rms", "max_p99", "max_clip", "backoff", "max_retries", "max_loss_multiple"))
    if "max_rms" in guard_cfg and not positive(guard_cfg["max_rms"]):
        raise ValueError("guard_config.max_rms 须为正数")
    if "max_p99" in guard_cfg and not positive(guard_cfg["max_p99"]):
        raise ValueError("guard_config.max_p99 须为正数")
    if "max_clip" in guard_cfg and (not positive(guard_cfg["max_clip"]) or guard_cfg["max_clip"] > 1):
        raise ValueError("guard_config.max_clip 须位于 (0, 1]")
    if "backoff" in guard_cfg and (not positive(guard_cfg["backoff"]) or guard_cfg["backoff"] >= 1):
        raise ValueError("guard_config.backoff 须位于 (0, 1)")
    if "max_retries" in guard_cfg and not nonnegative(guard_cfg["max_retries"], integer=True):
        raise ValueError("guard_config.max_retries 须为非负整数")
    if "max_loss_multiple" in guard_cfg and (not positive(guard_cfg["max_loss_multiple"])
                                             or guard_cfg["max_loss_multiple"] < 1):
        raise ValueError("guard_config.max_loss_multiple 须不小于 1")


def _validate_targets(targets):
    if not isinstance(targets, list) or not all(positive(v) for v in targets):
        raise ValueError("实际首步 ΔVp RMS 目标须为正数列表（m/s）")
    if any(b >= a for a, b in zip(targets, targets[1:])):
        raise ValueError("首步回溯目标必须严格递减")


def _validate_grad_sigma(sigma_zx):
    if (not isinstance(sigma_zx, list) or len(sigma_zx) != 2
            or not all(positive(v) for v in sigma_zx)):
        raise ValueError("grad_sigma_zx 须为二元正数列表 [sigma_z, sigma_x]")


def _validate_hybrid(options, loss_type, *, required=True):
    weight = options.get("hybrid_weight")
    calibration = options.get("hybrid_calibration")
    if "hybrid_weight" in options and not positive(weight):
        raise ValueError("hybrid_weight 须为正数")
    if "hybrid_calibration" in options:
        fields(calibration, ("mode", "target_ratio"), ("schedule",))
        if loss_type != "hybrid" or weight is not None:
            raise ValueError("hybrid_calibration 仅用于 hybrid，且与 hybrid_weight 互斥")
        if calibration["mode"] != "grad_norm_ratio" or not positive(calibration["target_ratio"]):
            raise ValueError("标定要求 grad_norm_ratio 模式和正的 target_ratio")
        schedule = calibration.get("schedule", [1.0, 1.0])
        if (not isinstance(schedule, list) or len(schedule) != 2
                or not nonnegative(schedule[0]) or not positive(schedule[1])):
            raise ValueError("hybrid_calibration.schedule 须为 [有限非负乘子, 有限正乘子]")
    if required and loss_type == "hybrid" and weight is None and calibration is None:
        raise ValueError("hybrid 须显式配置 hybrid_weight 或 hybrid_calibration")


def _stage_hybrid(stage, training, loss_type):
    keys = ("hybrid_weight", "hybrid_calibration")
    if any(key in stage for key in keys):
        return {key: deepcopy(stage[key]) for key in keys if key in stage}
    return {key: deepcopy(training[key]) for key in keys
            if key in training and (key == "hybrid_weight" or loss_type == "hybrid")}


def _validate_training(tr, *, dataset, backend, has_stages):
    small = dataset == "marmousi_221x601"
    is_25m = dataset == "marmousi_25m"
    required = ("loss_type", "parameterization", "center_sediment", "batch_size",
                "checkpoint_segments", "lr", "adam_eps", "decay_every", "decay")
    optional = ("updates", "first_step_rms_targets_m_s", "subsequent_guard", "guard_config",
                "grad_sigma_zx", "betas", "scheduler_type", "eta_min_fraction",
                "hybrid_weight", "hybrid_calibration", "ws_config", "cnn_channels", "cnn_unit", "cnn_random_state_num",
                "cnn_canvas_shape", "cnn_freeze_conv",
                "grid_sigma", "memory_soft_limit_fraction", "memory_hard_limit_fraction",
                "allow_segment_fallback", "depth_taper")
    if not has_stages:
        required = required + ("updates",)
    fields(tr, required, optional)

    losses = ("l2_trace_norm", "ws_duot") if (is_25m and backend == "adfwi") else VALIDATED_LOSSES
    methods = ("deep_cnn",) if (is_25m and backend == "adfwi") else VALIDATED_METHODS
    if tr["loss_type"] not in losses or tr["parameterization"] not in methods:
        raise ValueError("参数化或目标与已接入的数据集不兼容")
    if type(tr["center_sediment"]) is not bool or (is_25m and tr["center_sediment"]):
        raise ValueError("center_sediment 须显式布尔配置，25 m 历史配方为 false")
    int_keys = ("batch_size", "checkpoint_segments", "decay_every")
    if "updates" in tr:
        int_keys = int_keys + ("updates",)
    for key in int_keys:
        if not positive(tr[key], integer=True):
            raise ValueError(f"{key} 须为正整数")
    for key in ("lr", "adam_eps", "decay"):
        if not positive(tr[key]):
            raise ValueError(f"{key} 须为有限且正的数值")
    if tr["decay"] > 1:
        raise ValueError("decay 须不大于 1")
    if "first_step_rms_targets_m_s" in tr:
        _validate_targets(tr["first_step_rms_targets_m_s"])
    if "subsequent_guard" in tr:
        if type(tr["subsequent_guard"]) is not bool or (tr["subsequent_guard"] and is_25m and backend == "adfwi"):
            raise ValueError("subsequent_guard 须为布尔值，25 m 历史配方不支持")
    if "guard_config" in tr:
        _validate_guard_config(tr["guard_config"])
    if "grad_sigma_zx" in tr:
        _validate_grad_sigma(tr["grad_sigma_zx"])
    if "betas" in tr:
        betas = tr["betas"]
        if (not isinstance(betas, list) or len(betas) != 2
                or not all(positive(v) and v < 1 for v in betas)):
            raise ValueError("betas 须为二元列表且每项位于 (0, 1)")
    if "scheduler_type" in tr:
        if tr["scheduler_type"] not in ("step_lr", "cosine"):
            raise ValueError("scheduler_type 仅支持 'step_lr' 或 'cosine'")
    if "eta_min_fraction" in tr:
        if not nonnegative(tr["eta_min_fraction"]) or tr["eta_min_fraction"] > 1:
            raise ValueError("eta_min_fraction 须位于 [0, 1]")
    _validate_hybrid(tr, tr["loss_type"], required=not has_stages)
    if "ws_config" in tr:
        _validate_ws_config(tr["ws_config"])
    if "cnn_channels" in tr:
        ch = tr["cnn_channels"]
        if not isinstance(ch, list) or len(ch) < 2 or not all(positive(v, integer=True) for v in ch):
            raise ValueError("cnn_channels 须为长度不少于 2 的正整数列表")
    if "cnn_canvas_shape" in tr:
        canvas = tr["cnn_canvas_shape"]
        if not isinstance(canvas, list) or len(canvas) != 2 or not all(positive(v, integer=True) for v in canvas):
            raise ValueError("cnn_canvas_shape 须为 [nz, nx] 正整数列表")
    if type(tr.get("cnn_freeze_conv", False)) is not bool:
        raise ValueError("cnn_freeze_conv 须为布尔值")
    if ("cnn_canvas_shape" in tr or tr.get("cnn_freeze_conv")) and (
            tr["parameterization"] != "deep_cnn" or (is_25m and backend == "adfwi")):
        raise ValueError("画布和冻结卷积仅适用于共享 deep_cnn 构造器")
    if "cnn_unit" in tr and not positive(tr["cnn_unit"]):
        raise ValueError("cnn_unit 须为正数")
    if "cnn_random_state_num" in tr and not positive(tr["cnn_random_state_num"], integer=True):
        raise ValueError("cnn_random_state_num 须为正整数")
    if "grid_sigma" in tr and not positive(tr["grid_sigma"]):
        raise ValueError("grid_sigma 须为正数")
    soft = tr.get("memory_soft_limit_fraction", 0.70)
    hard = tr.get("memory_hard_limit_fraction", 0.75)
    if not positive(soft) or not positive(hard) or soft > hard or hard > 1.0:
        raise ValueError("显存阈值须满足 0 < memory_soft_limit_fraction <= memory_hard_limit_fraction <= 1")
    if "allow_segment_fallback" in tr and type(tr["allow_segment_fallback"]) is not bool:
        raise ValueError("allow_segment_fallback 须为布尔值")
    if "depth_taper" in tr and small:
        raise ValueError("depth_taper 仅用于 25 m CNN 配方")


def _validate_stages(stages, *, dataset, backend, tr):
    if not isinstance(stages, list) or not stages:
        raise ValueError("stages 须为非空阶段配置列表")
    seen_names = set()
    total_updates = 0
    for stage in stages:
        fields(stage, ("name", "band_hz", "updates"),
               ("file", "loss_type", "first_step_rms_targets_m_s", "grad_sigma_zx",
                "lr", "adam_eps", "decay_every", "decay", "scheduler_type",
                "eta_min_fraction", "hybrid_weight", "hybrid_calibration", "ws_config", "pml_freq_hz"))
        name = stage["name"]
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", "..") or name in seen_names:
            raise ValueError(f"阶段名无效或重复：{name!r}")
        seen_names.add(name)
        _validate_band(stage["band_hz"], dataset=dataset, backend=backend)
        if not positive(stage["updates"], integer=True):
            raise ValueError(f"阶段 {name} 的 updates 须为正整数")
        total_updates += stage["updates"]
        if "file" in stage and (not isinstance(stage["file"], str) or not stage["file"]):
            raise ValueError(f"阶段 {name} 的 file 须为非空字符串")
        stage_loss = stage.get("loss_type", tr["loss_type"] if tr else None)
        if "loss_type" in stage and stage["loss_type"] not in VALIDATED_LOSSES:
            raise ValueError(f"阶段 {name} 的 loss_type 无效：{stage['loss_type']!r}")
        _validate_hybrid(_stage_hybrid(stage, tr or {}, stage_loss), stage_loss, required=tr is not None)
        if "first_step_rms_targets_m_s" in stage:
            _validate_targets(stage["first_step_rms_targets_m_s"])
        if "grad_sigma_zx" in stage:
            _validate_grad_sigma(stage["grad_sigma_zx"])
        for key in ("lr", "adam_eps", "decay", "pml_freq_hz"):
            if key in stage and not positive(stage[key]):
                raise ValueError(f"阶段 {name} 的 {key} 须为正数")
        if "decay" in stage and stage["decay"] > 1:
            raise ValueError(f"阶段 {name} 的 decay 须不大于 1")
        if "decay_every" in stage and not positive(stage["decay_every"], integer=True):
            raise ValueError(f"阶段 {name} 的 decay_every 须为正整数")
        if "scheduler_type" in stage and stage["scheduler_type"] not in ("step_lr", "cosine"):
            raise ValueError(f"阶段 {name} 的 scheduler_type 仅支持 'step_lr' 或 'cosine'")
        if "eta_min_fraction" in stage and (not nonnegative(stage["eta_min_fraction"])
                                            or stage["eta_min_fraction"] > 1):
            raise ValueError(f"阶段 {name} 的 eta_min_fraction 须位于 [0, 1]")
        if "ws_config" in stage:
            _validate_ws_config(stage["ws_config"])
            if tr is not None and "ws_config" in tr:
                _validate_ws_config({**tr["ws_config"], **stage["ws_config"]})
    if tr is not None and "updates" in tr and tr["updates"] != total_updates:
        raise ValueError(f"training.updates ({tr['updates']}) 与各阶段 updates 之和 ({total_updates}) 不一致")


def resolve_stages(cfg):
    """返回规范化阶段列表；单阶段配置自动包装为长度为 1 的列表。"""
    tr = cfg["training"]
    if "stages" not in cfg:
        return [dict(
            name="stage_1",
            band_hz=cfg["band_hz"],
            updates=tr["updates"],
            loss_type=tr["loss_type"],
            first_step_rms_targets_m_s=list(tr.get("first_step_rms_targets_m_s", [])),
            grad_sigma_zx=tr.get("grad_sigma_zx"),
            lr=tr["lr"],
            adam_eps=tr["adam_eps"],
            decay_every=tr["decay_every"],
            decay=tr["decay"],
            scheduler_type=tr.get("scheduler_type", "step_lr"),
            eta_min_fraction=tr.get("eta_min_fraction", 0.5),
            hybrid_weight=tr.get("hybrid_weight"),
            ws_config=deepcopy(tr.get("ws_config")),
            pml_freq_hz=cfg["pml"].get("pml_freq_hz"),
            **{k: deepcopy(tr[k]) for k in ("hybrid_calibration",) if k in tr},
        )]
    resolved = []
    for stage in cfg["stages"]:
        merged = dict(
            name=stage["name"],
            band_hz=stage["band_hz"],
            updates=stage["updates"],
            loss_type=stage.get("loss_type", tr["loss_type"]),
            first_step_rms_targets_m_s=list(stage.get("first_step_rms_targets_m_s",
                                                      tr.get("first_step_rms_targets_m_s", []))),
            grad_sigma_zx=stage.get("grad_sigma_zx", tr.get("grad_sigma_zx")),
            lr=stage.get("lr", tr["lr"]),
            adam_eps=stage.get("adam_eps", tr["adam_eps"]),
            decay_every=stage.get("decay_every", tr["decay_every"]),
            decay=stage.get("decay", tr["decay"]),
            scheduler_type=stage.get("scheduler_type", tr.get("scheduler_type", "step_lr")),
            eta_min_fraction=stage.get("eta_min_fraction", tr.get("eta_min_fraction", 0.5)),
            ws_config={**tr.get("ws_config", {}), **stage.get("ws_config", {})} or None,
            pml_freq_hz=stage.get("pml_freq_hz", cfg["pml"].get("pml_freq_hz")),
        )
        merged["hybrid_weight"] = None
        merged.update(_stage_hybrid(stage, tr, merged["loss_type"]))
        if "file" in stage:
            merged["file"] = stage["file"]
        resolved.append(merged)
    return resolved


def load_config(path, *, training):
    """校验后端、频带（Hz）、PML 配方、预处理、目标和更新配方；返回原始配置。"""
    cfg = read_yaml(path)
    fields(cfg, ("dataset", "observations", "pml"),
           ("backend", "band_hz", "stages", "preprocessing", "event_reference",
            "training", "train_shots", "holdout_band_hz", "initial_vp", "diagnostics"))
    dataset = cfg["dataset"]
    if dataset not in ("marmousi_221x601", "marmousi_25m", "custom_acoustic"):
        raise ValueError("未知数据集")
    if not isinstance(cfg["observations"], str) or not cfg["observations"]:
        raise ValueError("observations 必须为观测归档路径")
    if "initial_vp" in cfg and (not isinstance(cfg["initial_vp"], str) or not cfg["initial_vp"]):
        raise ValueError("initial_vp 必须为 [z,x] 的 FP32 .npy 速度文件")
    backend = resolve_backend(cfg)
    has_stages = "stages" in cfg
    if not has_stages and "band_hz" not in cfg:
        raise ValueError("配置缺少 ['band_hz']（单阶段配置必须提供 band_hz）")
    if "band_hz" in cfg:
        _validate_band(cfg["band_hz"], dataset=dataset, backend=backend)
    _validate_pml(cfg["pml"], dataset=dataset, backend=backend, band_hz=cfg.get("band_hz"))
    if has_stages and isinstance(cfg["stages"], list):
        for stage in cfg["stages"]:
            if isinstance(stage, dict) and "pml_freq_hz" in stage and (
                    backend != "deepwave" or stage["pml_freq_hz"] != cfg["pml"]["pml_freq_hz"]):
                raise ValueError("阶段 pml_freq_hz 必须与冻结后端一致")
    if "preprocessing" in cfg:
        _validate_preprocessing(cfg["preprocessing"])

    small = dataset == "marmousi_221x601"
    is_25m = dataset == "marmousi_25m"
    if "event_reference" in cfg and (not small or not isinstance(cfg["event_reference"], str)
                                     or not cfg["event_reference"]):
        raise ValueError("event_reference 必须是 221×601 的冻结事件目录")
    if "holdout_band_hz" in cfg:
        if not is_25m or type(cfg["holdout_band_hz"]) is not int or cfg["holdout_band_hz"] not in (3, 5, 8, 11):
            raise ValueError("25 m 留出评测频带应为 3、5、8 或 11 Hz")
    if is_25m:
        count = cfg.get("train_shots")
        if count != 9 or type(count) is not int:
            raise ValueError("25 m 工作流当前接入 9 炮预演配方")
    elif "train_shots" in cfg:
        raise ValueError("221×601 或 custom_acoustic 炮集由观测归档定义")

    if "diagnostics" in cfg:
        if dataset != "custom_acoustic":
            raise ValueError("新诊断选项仅用于 custom_acoustic")
        diag = cfg["diagnostics"]
        fields(diag, (), ("every", "save_waveforms", "gradient_step"))
        for key in ("every", "gradient_step"):
            if key in diag and not positive(diag[key], integer=True):
                raise ValueError(f"diagnostics.{key} 须为正整数")
        if "save_waveforms" in diag and type(diag["save_waveforms"]) is not bool:
            raise ValueError("save_waveforms 须为布尔值")
    if "training" not in cfg and not training:
        if has_stages:
            _validate_stages(cfg["stages"], dataset=dataset, backend=backend, tr=None)
        return cfg
    tr = cfg.get("training")
    _validate_training(tr, dataset=dataset, backend=backend, has_stages=has_stages)
    if has_stages:
        _validate_stages(cfg["stages"], dataset=dataset, backend=backend, tr=tr)
        tr.setdefault("updates", sum(s["updates"] for s in cfg["stages"]))
    if cfg.get("diagnostics", {}).get("gradient_step", 0) > tr["updates"]:
        raise ValueError("梯度快照步超过反演总步数")
    return cfg


def launch_context():
    """返回冻结配置、独占输出路径和显式种子。"""
    names = ("ADFWI_EXPERIMENT_CONFIG", "ADFWI_EXPERIMENT_DIR", "ADFWI_EXPERIMENT_SEED")
    if any(name not in os.environ for name in names):
        raise ValueError("请通过 launch_experiment.py 启动")
    config, out, seed = (os.environ[name] for name in names)
    return Path(config), Path(out), int(seed)
