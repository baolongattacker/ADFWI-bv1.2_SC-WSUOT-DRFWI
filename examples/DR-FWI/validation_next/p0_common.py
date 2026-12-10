"""221×601 Marmousi P0 的冻结数据接口。"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "examples/DR-FWI/data/marmousi_221x601_validation"
BASELINE = DATA / "training25-20261209-170700-rP5kH0"
REPAIR = DATA / "repair20-batch25-20261209-192808-sqQHi4"
sys.path.insert(0, str(DATA))

import run_short_inversion as original
import run_repaired_comparison as repair


p = original.p
training = original.training


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    """流式计算存档和脚本指纹，避免把压力文件整体读入内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_training(band):
    """读取冻结训练压力 [炮, 时间, 道]、口径和 SI 单位的物性。"""
    manifest = read_json(BASELINE / "manifest.json")
    p.require(read_json(BASELINE / "run_status.json")["state"] == "passed", "25 炮训练归档未通过")
    training.check_pilot(Path(manifest["pilot_directory"]))
    for path, digest in manifest["source_sha256"].items():
        p.require(sha256(ROOT / path) == digest, f"冻结程序指纹不同: {path}")
    data, full_case, pulses, _, coords, source_x, _, _, _ = p.load_inputs()
    mask_file = BASELINE / "training_mask.npz"
    pressure_file = BASELINE / f"training_pressure_{band}hz.npz"
    with np.load(mask_file) as frozen:
        ids, mask, taper, offsets = (frozen[key] for key in ("shot_ids", "mask", "taper", "offset_m"))
        p.require(np.array_equal(frozen["receiver_x"], full_case["receiver_x"]), "接收点不一致")
    with np.load(pressure_file) as saved:
        p.require(np.array_equal(saved["shot_ids"], ids), "掩码与压力炮号不一致")
        obs, initial = saved["truth"], saved["start"]
    holdout_ids = np.asarray(p.HOLDOUT)
    p.require(ids.tolist() == manifest["training_shot_ids"] and ids.size == 25
              and not np.isin(ids, holdout_ids).any(), "训练与留出炮划分不一致")
    p.require(obs.shape == initial.shape == (ids.size, p.NT, full_case["receiver_x"].size)
              and mask.shape == offsets.shape == obs.shape[::2] and taper.size == p.NT,
              "冻结压力、掩码或时间窗尺寸不一致")
    p.require(np.isfinite(obs).all() and np.isfinite(initial).all() and mask.sum() == 3750
              and np.array_equal(offsets, 12.5 * np.abs(source_x[ids - 1, None] - full_case["receiver_x"])),
              "冻结压力、道数或偏移距不一致")
    return dict(data=data, coords=coords, ids=ids, mask=mask, taper=taper, offsets=offsets,
                obs=obs, initial=initial, pulse=pulses[band],
                case=dict(full_case, source_x=source_x[ids - 1]),
                holdout=dict(full_case, source_x=source_x[holdout_ids - 1]),
                fingerprints={path.name: sha256(path) for path in (mask_file, pressure_file, BASELINE / "manifest.json")})


def repair_models(data):
    """返回两组 6 Hz 物理终模 [z,x]（m/s）及其续跑输入指纹。"""
    models, records = {}, {}
    launcher = REPAIR / "run_batch25.py"
    for kind in training.ARMS:
        path = REPAIR / f"smooth_grid_{kind}"
        recipe = read_json(path / "recipe.json")
        p.require(recipe["source_sha256"] == sha256(launcher)
                  and Path(recipe["baseline"]) == BASELINE and recipe["band_hz"] == 6
                  and recipe["updates"] == 20 and recipe["grid_sigma_cells"] == repair.SIGMA,
                  f"{kind} 存档配方不同")
        final_file, history_file, ckpt = (path / name for name in ("final_model.npz", "history.npz", "checkpoint.pt"))
        with np.load(final_file) as final, np.load(history_file) as history:
            vp = final["vp"]
            p.require(vp.shape == p.SHAPE and history["update"][-1] == 20
                      and np.array_equal(vp, history["vp"][-1])
                      and np.array_equal(data["start"], history["initial_vp"])
                      and np.array_equal(data["rho"], final["rho"])
                      and np.array_equal(vp[:p.WATER_ROWS], data["start"][:p.WATER_ROWS])
                      and np.isfinite(vp).all() and vp.min() >= p.BOUNDS[0] and vp.max() <= p.BOUNDS[1],
                      f"{kind} 终模、历史与初模不一致")
        models[kind] = vp
        records[kind] = {str(file): sha256(file) for file in (final_file, history_file, ckpt, path / "recipe.json")}
    return models, records


def region_masks(x, z):
    """返回与冻结验收一致的 [z,x] 地区掩码，输入坐标单位 m。"""
    x, z = x[None, :], z[:, None]
    center = (x >= 1000.) & (x <= 6500.)
    deep = z >= 1800.
    sediment = np.broadcast_to(np.arange(z.size)[:, None] >= p.WATER_ROWS, p.SHAPE).copy()
    return dict(sediment=sediment, center_shallow=sediment & center & (z < 1000.),
                center_middle=center & (z >= 1000.) & ~deep, center_deep=center & deep,
                left_deep=(x < 1000.) & deep, right_deep=(x > 6500.) & deep)


def device_name():
    p.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "须绑定一张指定的 CUDA GPU")
    return "cuda:0"
