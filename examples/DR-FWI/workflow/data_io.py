"""冻结观测、网格及检查点读写。压力维度 [炮,时间,道]，Vp 维度 [z,x]。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfilt

from .config import REPO, resolve
from run_sc_wsuot_small import save_json, save_npz


def sha256(path):
    """流式计算大压力文件及检查点的 SHA-256。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# 固定 221×601 合成模型的网格、采样和物理速度范围。
SHAPE = (221, 601)
DT = .001  # s
NT = 6001
HOLDOUT = (4, 10, 16, 22, 28)
BOUNDS = (1400., 4800.)  # m/s
WATER_ROWS = 37
PML_CELLS = 64
REFERENCE_CELLS = 160


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_inputs():
    """读取 SI 单位的 [z,x] 介质、全炮检网格索引和两档子波。"""
    files = dict(truth="vp_00221_00601_12.5m.bin", start="vp_smooth_00221_00601_12.5m.bin",
                 rho="rho_00221_00601_12.5m.bin", geometry="acquisition.json",
                 wavelet="ricker_6001_1ms_10Hz_delay0.15ms.bin")
    paths = {name: (REPO / "ADFWI/model/model_geometry") / filename for name, filename in files.items()}
    data = {name: np.fromfile(paths[name], dtype="<f4").reshape(SHAPE, order="F").copy()
            for name in ("truth", "start", "rho")}
    geometry = json.loads(paths["geometry"].read_text())
    require(geometry["model"] == dict(nx=601, nz=221, dx=12.5, dz=12.5), "模型网格与炮检头不一致")
    records = geometry["record"]
    require([row["shotID"] for row in records] == list(range(1, 31)), "炮号异常")
    x, z = np.arange(SHAPE[1]) * 12.5, np.arange(SHAPE[0]) * 12.5
    for row in records:
        require(row["ntr"] == len(x) and np.array_equal(row["gx"], x)
                and np.array_equal(row["gz"], np.full(len(x), 25.)) and row["sz"] == 25.
                and row["sx"] == x[(row["shotID"] - 1) * 20], "炮检坐标与原生网格不一致")
    require(all(np.isfinite(v).all() for v in data.values()) and np.min(data["rho"]) > 0, "物性无效")
    for name in ("truth", "start"):
        require(np.all(data[name][:WATER_ROWS] == 1500.)
                and np.min(data[name]) >= BOUNDS[0] and np.max(data[name]) <= BOUNDS[1], "速度或水层无效")
    raw = np.fromfile(paths["wavelet"], dtype="<f4")
    require(raw.shape == (NT,) and np.isfinite(raw).all() and np.argmax(np.abs(raw)) == 150, "子波异常")
    lp = butter(8, 6., fs=1/DT, btype="lowpass", output="sos")
    high = sosfilt(butter(8, [1.5, 10.], fs=1/DT, btype="bandpass", output="sos"), raw)
    pulse = {6: sosfilt(lp, high).astype(np.float32), 10: high.astype(np.float32)}
    source_x = np.array([int(row["sx"] / 12.5) for row in records])
    receiver_x = np.arange(0, SHAPE[1], 4)
    case = dict(source_x=source_x, receiver_x=receiver_x, rho=data["rho"])
    return data, case, pulse, (x, z, np.arange(NT) * DT), source_x


def check_pilot(directory):
    """确认三炮门槛已通过，复用的源代码和原始数据与该次运行一致。"""
    result = json.loads((directory / "run_status.json").read_text())
    gates = json.loads((directory / "gates.json").read_text())
    require(result["state"] == "passed" and gates and all(gates.values()), "三炮验收未通过")
    manifest = json.loads((directory / "manifest.json").read_text())
    for name in ("input_sha256", "source_sha256"):
        for path, digest in manifest[name].items():
            require(sha256(REPO / path) == digest, f"当前文件与三炮记录不同: {path}")
    return manifest


def load_221(root, band):
    """核对冻结 25 炮训练压力、固定五炮留出、坐标及原始数据指纹。"""
    manifest_file = root / "manifest.json"
    manifest = read_json(manifest_file)
    require(read_json(root / "run_status.json")["state"] == "passed", "25 炮训练观测尚未验收")
    pilot = Path(manifest["pilot_directory"])
    check_pilot(pilot)
    for path, digest in manifest["source_sha256"].items():
        require(sha256(REPO / path) == digest, f"冻结程序指纹不同：{path}")
    data, full_case, pulses, coords, source_x = load_inputs()
    mask_file = root / "training_mask.npz"
    pressure_file = root / f"training_pressure_{band}hz.npz"
    with np.load(mask_file) as frozen:
        ids, mask, taper, offsets = (frozen[key] for key in ("shot_ids", "mask", "taper", "offset_m"))
        np.testing.assert_array_equal(frozen["receiver_x"], full_case["receiver_x"])
    with np.load(pressure_file) as saved:
        np.testing.assert_array_equal(saved["shot_ids"], ids)
        obs, initial = saved["truth"], saved["start"]
    holdout = np.asarray(HOLDOUT)
    require(ids.tolist() == manifest["training_shot_ids"] and ids.size == 25 and
              not np.isin(ids, holdout).any(), "冻结训练与留出炮划分不一致")
    require(obs.shape == initial.shape == (ids.size, NT, full_case["receiver_x"].size)
              and mask.shape == offsets.shape == obs.shape[::2] and taper.size == NT
              and mask.dtype == bool and mask.sum() == 3750
              and np.isfinite(obs).all() and np.isfinite(initial).all() and np.isfinite(taper).all(),
              "冻结压力、掩码或时间窗无效")
    np.testing.assert_array_equal(offsets, 12.5 * np.abs(source_x[ids - 1, None] - full_case["receiver_x"]))
    sediment = np.broadcast_to(np.arange(SHAPE[0])[:, None] >= WATER_ROWS, SHAPE)
    return dict(data=data, coords=coords, ids=ids, holdout_ids=holdout,
                mask=mask, taper=taper, offsets=offsets, obs=obs, pulse=pulses[band],
                case=dict(full_case, source_x=source_x[ids - 1]),
                holdout=dict(full_case, source_x=source_x[holdout - 1]),
                sediment=sediment, bounds=BOUNDS,
                fingerprints={path.name: sha256(path) for path in (mask_file, pressure_file, manifest_file)})


def load_data(cfg):
    """以配置选择已经验证的观测归档，返回带指纹的训练与留出信息。"""
    root = resolve(cfg["observations"])
    band = cfg["band_hz"]
    if cfg["dataset"] == "marmousi_221x601":
        return load_221(root, band)
    import run_marmousi_working_inversion as legacy
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    ids = legacy.select_shots(manifest, cfg["train_shots"])
    holdout = np.asarray(manifest["holdout_shot_indices"], dtype=int)
    if not np.array_equal(holdout, legacy.HOLDOUT) or np.isin(ids, holdout).any():
        raise ValueError("25 m 冻结留出炮不同或与训练炮重叠")
    case = legacy.load_band(root, manifest, band, ids)
    if case["config"]["nabc"] != cfg["pml"]["cells"]:
        raise ValueError("配置与 25 m 观测配方 PML 格数不一致")
    files = ("coarse.npz", f"coarse_{band}hz.npy")
    return dict(data=dict(start=case["start"], truth=case["vp"], rho=case["rho"]),
                coords=(case["x"], case["z"], case["t"]), bounds=tuple(case["config"]["vp_bound_m_s"]),
                sediment=np.ones(case["vp"].shape, dtype=bool), case=case, obs=case["obs"],
                root=root, manifest=manifest, ids=ids + 1, holdout_ids=holdout + 1,
                fingerprints={"manifest.json": sha256(manifest_path), **{name: manifest["files"][name] for name in files}})


def read_checkpoint(path):
    """读取本地张量检查点，允许历史 Vp/终模 NPZ 用于只读取物理速度。"""
    if path.suffix == ".npz":
        with np.load(path) as arrays:
            return {key: torch.from_numpy(arrays[key]) for key in ("vp", "rho") if key in arrays}
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict):
        raise ValueError("检查点必须包含命名字段")
    if "vp" not in saved:
        companion = path.with_name("final_model.npz")
        if not companion.exists():
            raise ValueError("该历史检查点需提供同目录 final_model.npz")
        saved.update(read_checkpoint(companion))
    return saved


def checked_vp(saved, bundle):
    """核对物性尺寸、水层、固定密度及限界，返回连续性检查所用 Vp（m/s）。"""
    vp = saved["vp"].numpy()
    data = bundle["data"]
    low, high = bundle["bounds"]
    active = bundle["sediment"]
    if (vp.shape != data["start"].shape or not np.isfinite(vp).all()
            or vp.min() < low or vp.max() > high
            or not np.array_equal(vp[~active], data["start"][~active])
            or ("rho" in saved and not np.array_equal(saved["rho"].numpy(), data["rho"]))):
        raise ValueError("输入 Vp 或密度与目标网格的物性约束不一致")
    return vp


def atomic_checkpoint(path, **state):
    """原子发布一个接受步的完整状态，供同频续跑。"""
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)
