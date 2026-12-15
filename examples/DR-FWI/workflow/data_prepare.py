"""配置驱动的二维合成观测准备。速度 [z,x] 单位 m/s，密度 kg/m³，压力 [炮,时间,道]。"""

from importlib.metadata import version
from pathlib import Path
import subprocess

import numpy as np
import torch

from ADFWI.utils import wavelet
from .config import REPO, _validate_band, _validate_pml, fields, positive, resolve, resolve_backend
from .data_io import _band_file_key, backend_fingerprint, require, sha256, write_observation_bundle
from .model_loss import pressure


def build_models(spec, dz_m, bounds, water_rows):
    """读取同格 NPZ 或按层顶深度(m)生成真模、初模(m/s)和固定密度(kg/m³)。"""
    if spec.get("type") == "layered":
        fields(spec, ("type", "nx", "nz", "layers"))
        nz, nx = spec["nz"], spec["nx"]
        require(all(positive(v, integer=True) and v > 1 for v in (nz, nx)), "网格须为整数且至少两点")
        layers = spec["layers"]
        for row in layers:
            fields(row, ("top_m", "vp_m_s", "initial_m_s", "rho_kg_m3"))
        tops = np.asarray([row["top_m"] for row in layers], dtype=float)
        require(tops.size and tops[0] == 0 and (np.diff(tops) > 0).all()
                and tops[-1] <= (nz - 1) * dz_m, "层顶深度须从 0 m 严格递增并落在网格内")
        # 层顶所在节点属于下层，拒绝未采到任何节点的薄层。
        index = np.searchsorted(tops, np.arange(nz) * dz_m, side="right") - 1
        require(np.unique(index).size == len(layers), "存在网格无法解析的层")
        truth, start, rho = [
            np.repeat(np.asarray([row[key] for row in layers], dtype=np.float32)[index, None], nx, axis=1)
            for key in ("vp_m_s", "initial_m_s", "rho_kg_m3")]
    elif spec.get("type") == "npz":
        fields(spec, ("type", "file"))
        with np.load(resolve(spec["file"]), allow_pickle=False) as data:
            truth, start, rho = [data[k].astype(np.float32) for k in ("vp_true", "vp_start", "rho")]
    else:
        raise ValueError("model.type 仅支持 layered 或 npz")
    require(truth.ndim == 2 and min(truth.shape) > 1 and start.shape == truth.shape == rho.shape,
            "模型须为相同 [z,x] 网格")
    require(type(water_rows) is int and 0 <= water_rows < len(truth)
            and np.array_equal(start[:water_rows], truth[:water_rows]), "水层行数或初模水层不一致")
    require(len(bounds) == 2 and 0 < bounds[0] < bounds[1] and np.isfinite(bounds).all()
            and all(np.isfinite(a).all() and a.min() >= bounds[0] and a.max() <= bounds[1]
                    for a in (truth, start)), "速度非有限或超出限界")
    require(np.isfinite(rho).all() and rho.min() > 0, "密度须为有限正数")
    return truth, start, rho


def acquisition(spec, shape):
    """校验零基网格索引及独立炮集，返回共享检波排列和训练、留出炮序号。"""
    keys = ("source_x", "source_z", "receiver_x", "receiver_z", "train_indices", "holdout_indices")
    fields(spec, keys)
    arrays = {}
    for key in keys:
        values = np.asarray(spec[key])
        size = len(spec["source_x"]) if key.endswith("indices") else shape[1 if key.endswith("_x") else 0]
        require(values.ndim == 1 and values.size and values.dtype.kind in "iu"
                and values.min() >= 0 and values.max() < size, f"{key} 应为非空零基整数索引")
        arrays[key] = values.astype(np.int64)
    for group in ("source", "receiver"):
        positions = np.stack([arrays[group + "_x"], arrays[group + "_z"]], axis=1)
        require(len(np.unique(positions, axis=0)) == len(positions), f"{group} 位置重复")
    ids = np.r_[arrays["train_indices"], arrays["holdout_indices"]]
    require(np.unique(ids).size == ids.size, "训练、留出炮重复或重叠")
    return arrays


def prepare(cfg, root, device="cpu"):
    """用同一后端分批生成原始全波场和可选直达波，返回新归档清单，不覆盖已有目录。"""
    fields(cfg, ("model", "acquisition", "dx_m", "dz_m", "dt_s", "nt", "water_rows",
                 "vp_bounds_m_s", "backend", "pml", "bands", "batch_size"), ("direct_reference",))
    root = Path(root)
    if root.exists():
        raise FileExistsError(root)
    backend = resolve_backend(cfg)
    _validate_pml(cfg["pml"], dataset="custom_acoustic", backend=backend)
    dx, dz, dt = cfg["dx_m"], cfg["dz_m"], cfg["dt_s"]
    nt, batch, bounds = cfg["nt"], cfg["batch_size"], cfg["vp_bounds_m_s"]
    require(all(positive(v) for v in (dx, dz, dt)) and positive(nt, integer=True) and nt >= 2
            and positive(batch, integer=True), "网格、采样和批量参数无效")
    inputs = {}
    if cfg["model"].get("type") == "npz":
        path = resolve(cfg["model"]["file"])
        inputs[str(path)] = sha256(path)
    truth, start, rho = build_models(cfg["model"], dz, bounds, cfg["water_rows"])
    geometry = acquisition(cfg["acquisition"], truth.shape)
    ref = cfg.get("direct_reference")
    if ref is not None:
        fields(ref, ("vp_m_s", "rho_kg_m3"))
        require(bounds[0] <= ref["vp_m_s"] <= bounds[1] and positive(ref["rho_kg_m3"]), "均匀参考介质无效")
    if backend == "deepwave":
        require(cfg["pml"]["max_vel_m_s"] >= bounds[1], "Deepwave 锁定速度不能低于反演上界")
    else:
        require(dx == dz, "当前 Split-PML 数据准备只支持等间距网格")
    require(cfg["bands"], "至少指定一个子波")
    bands = {}
    for band in cfg["bands"]:
        fields(band, ("band_hz",), ("wavelet_npy", "delay_s"))
        freq = band["band_hz"]
        _validate_band(freq, dataset="custom_acoustic", backend=backend)
        high = freq[-1] if isinstance(freq, list) else freq
        require(high < 0.5 / dt, "频率超过 Nyquist 限制")
        key = _band_file_key(freq)
        require(key not in bands, "重复频带")
        if "wavelet_npy" in band:
            require("delay_s" not in band, "外部子波不能再指定延迟")
            path = resolve(band["wavelet_npy"])
            inputs[str(path)] = sha256(path)
            pulse = np.load(path, allow_pickle=False).astype(np.float32)
        else:
            require(not isinstance(freq, list), "带通区间必须提供已处理的 wavelet_npy")
            delay = band.get("delay_s", 1.2 / freq)
            require(0 <= delay < (nt - 1) * dt, "Ricker 峰值时间超出记录")
            pulse = wavelet(nt, dt, freq, t0=delay)[1].astype(np.float32)
        require(pulse.shape == (nt,) and np.isfinite(pulse).all() and pulse.any(), "子波须为非零有限 [nt] 数组")
        bands[key] = dict(band_hz=freq, wavelet=pulse, obs_preprocessed=False)

    def simulate(vp, density, pulse):
        """按固定炮序分批正演，返回 [炮,时间,道] 原始压力。"""
        records = []
        for i in range(0, len(geometry["source_x"]), batch):
            case = {k: geometry[k][i:i + batch] for k in ("source_x", "source_z")}
            case.update(receiver_x=geometry["receiver_x"], receiver_z=geometry["receiver_z"],
                        rho=density, dx_m=dx, dz_m=dz, dt_s=dt)
            records.append(pressure(case, vp, pulse, cfg["pml"]["cells"], device, cfg=cfg, bounds=bounds))
        return np.concatenate(records)

    for band in bands.values():
        band["obs"] = simulate(truth, rho, band["wavelet"])
        if ref is not None:
            band["direct"] = simulate(np.full_like(truth, ref["vp_m_s"]), np.full_like(rho, ref["rho_kg_m3"]),
                                      band["wavelet"])
        require(band["obs"].any(), "所有观测为零，请检查几何及记录长度")
    require(all(sha256(path) == digest for path, digest in inputs.items()), "输入文件在准备过程中变化")
    provenance = dict(config=cfg, inputs=inputs, device=str(device), torch=str(torch.__version__), numpy=np.__version__,
                      deepwave=version("deepwave") if backend == "deepwave" else None,
                      git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                      source_sha256={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")})
    root.mkdir(parents=True, exist_ok=False)
    return write_observation_bundle(root, backend_fp=backend_fingerprint(cfg), vp_true=truth, vp_start=start,
                                    rho=rho, dx_m=dx, dz_m=dz, dt_s=dt, water_rows=cfg["water_rows"],
                                    bounds=bounds, bands=bands, provenance=provenance, **geometry)
