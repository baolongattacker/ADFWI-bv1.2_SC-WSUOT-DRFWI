"""冻结观测、网格及检查点读写。压力维度 [炮,时间,道]，Vp 维度 [z,x]。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import REPO, resolve, resolve_backend


def save_json(path, value):
    """先写同目录临时文件，再原子发布完整 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def save_npz(path, **arrays):
    """原子保存实验数组；中途退出时保留上一份完整快照。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez(file, **arrays)
    temporary.replace(path)


def sha256(path):
    """流式计算大压力文件及检查点的 SHA-256。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def cosine_record_taper(nt, dt, record_taper_s):
    """与 V4-DW 完全一致的末端余弦渐灭窗，返回长度 nt 的 float32 一维数组。"""
    nt_int = int(nt)
    dt_val = float(dt)
    taper_s = float(record_taper_s)
    if nt_int <= 0 or dt_val <= 0:
        raise ValueError(f"nt ({nt}) 与 dt ({dt}) 必须为正")
    if taper_s < 0:
        raise ValueError(f"record_taper_s ({record_taper_s}) 必须为非负数")
    if taper_s == 0.0:
        return np.ones(nt_int, dtype=np.float32)
    times = np.arange(nt_int, dtype=np.float64) * dt_val
    rev = times[::-1]
    taper = 0.5 * (1.0 - np.cos(np.pi * np.clip(rev / taper_s, 0.0, 1.0)))
    return taper.astype(np.float32)


def backend_fingerprint(cfg):
    """提取规范化的后端与边界条件指纹，用于观测清单绑定和跨后端拦截。"""
    backend = resolve_backend(cfg)
    pml = cfg["pml"]
    if backend == "adfwi":
        return dict(
            backend="adfwi",
            pml_type=str(pml["type"]),
            pml_cells=int(pml["cells"]),
            free_surface=bool(pml.get("free_surface", False)),
        )
    return dict(
        backend="deepwave",
        pml_type=str(pml["type"]),
        pml_cells=int(pml["cells"]),
        max_vel_m_s=float(pml["max_vel_m_s"]),
        pml_freq_hz=float(pml["pml_freq_hz"]),
        accuracy=int(pml["accuracy"]),
        strict_step_ratio_one=bool(pml["strict_step_ratio_one"]),
        free_surface=bool(pml.get("free_surface", False)),
    )


def verify_observation_backend(manifest, cfg):
    """强制校验观测归档清单的后端与边界指纹，拦截任何跨后端混用。"""
    expected = backend_fingerprint(cfg)
    recorded = manifest.get("backend_fingerprint")
    if recorded is None:
        # 历史 Split-PML 观测归档未写 backend_fingerprint，按 adfwi/split_pml 严格归属。
        recorded = dict(
            backend=manifest.get("backend", "adfwi"),
            pml_type=manifest.get("pml_type", "split_pml"),
            free_surface=bool(manifest.get("free_surface", False)),
        )
        if "pml_cells" in manifest:
            recorded["pml_cells"] = int(manifest["pml_cells"])

    if recorded.get("backend") != expected["backend"]:
        raise ValueError(
            f"跨后端混用被拦截：观测归档由 backend={recorded.get('backend')!r} 生成，"
            f"但当前配置要求 backend={expected['backend']!r}"
        )
    if recorded.get("pml_type") != expected["pml_type"]:
        raise ValueError(
            f"边界类型不匹配被拦截：观测归档 pml_type={recorded.get('pml_type')!r}，"
            f"当前配置 pml.type={expected['pml_type']!r}"
        )
    if bool(recorded.get("free_surface", False)) != expected["free_surface"]:
        raise ValueError(
            f"自由面配置不匹配被拦截：观测归档 free_surface={recorded.get('free_surface')!r}，"
            f"当前配置 free_surface={expected['free_surface']!r}"
        )

    if expected["backend"] == "deepwave":
        for key in ("max_vel_m_s", "pml_freq_hz", "accuracy", "strict_step_ratio_one"):
            if key not in recorded:
                raise ValueError(f"Deepwave 观测归档缺少必须的边界指纹字段 {key!r}")
            rec_val = recorded[key]
            exp_val = expected[key]
            if isinstance(exp_val, float):
                if not np.isclose(float(rec_val), exp_val, rtol=0.0, atol=1e-9):
                    raise ValueError(
                        f"Deepwave 边界指纹 {key} 不匹配：观测={rec_val!r} vs 配置={exp_val!r}"
                    )
            elif rec_val != exp_val:
                raise ValueError(
                    f"Deepwave 边界指纹 {key} 不匹配：观测={rec_val!r} vs 配置={exp_val!r}"
                )
        # 允许观测归档声明 reference_pml_cells（参考大 PML）+ inversion_pml_cells，或单一 pml_cells。
        if "inversion_pml_cells" in recorded:
            if int(recorded["inversion_pml_cells"]) != expected["pml_cells"]:
                raise ValueError(
                    f"Deepwave 反演 PML 格数不匹配：观测声明 {recorded['inversion_pml_cells']} "
                    f"vs 配置 {expected['pml_cells']}"
                )
        elif "pml_cells" in recorded and int(recorded["pml_cells"]) != expected["pml_cells"]:
            raise ValueError(
                f"Deepwave PML 格数不匹配：观测声明 {recorded['pml_cells']} "
                f"vs 配置 {expected['pml_cells']}"
            )
    else:
        if "pml_cells" in recorded and int(recorded["pml_cells"]) != expected["pml_cells"]:
            raise ValueError(
                f"Split-PML 格数不匹配：观测声明 {recorded['pml_cells']} "
                f"vs 配置 {expected['pml_cells']}"
            )


def load_inputs():
    """读取 SI 单位的 [z,x] 介质、全炮检网格索引和两档子波。"""
    from scipy.signal import butter, sosfilt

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


def load_221(root, band, *, cfg=None):
    """核对冻结 25 炮训练压力、固定五炮留出、坐标及原始数据指纹。"""
    manifest_file = root / "manifest.json"
    manifest = read_json(manifest_file)
    if cfg is not None:
        verify_observation_backend(manifest, cfg)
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
                case=dict(full_case, source_x=source_x[ids - 1], dx_m=12.5, dz_m=12.5,
                          dt_s=DT, acquisition_z=2, water_rows=WATER_ROWS,
                          source_z=np.full(ids.size, 2, dtype=int),
                          receiver_z=np.full(full_case["receiver_x"].size, 2, dtype=int)),
                holdout=dict(full_case, source_x=source_x[holdout - 1], dx_m=12.5, dz_m=12.5,
                             dt_s=DT, acquisition_z=2, water_rows=WATER_ROWS,
                             source_z=np.full(holdout.size, 2, dtype=int),
                             receiver_z=np.full(full_case["receiver_x"].size, 2, dtype=int)),
                sediment=sediment, bounds=BOUNDS, water_rows=WATER_ROWS, dt_s=DT,
                obs_preprocessed=False, direct=None,
                fingerprints={path.name: sha256(path) for path in (mask_file, pressure_file, manifest_file)})


def _band_file_key(band_hz, stage=None):
    if stage is not None and stage.get("file"):
        return str(stage["file"])
    if isinstance(band_hz, list):
        lo, hi = band_hz
        return f"band_{str(lo).replace('.', 'p')}_{str(hi).replace('.', 'p')}hz"
    return f"band_{str(band_hz).replace('.', 'p')}hz"


def v4_dw_metadata(manifest):
    """将已验收 V4-DW 观测清单映射到工作流字段；读取原始归档且复用其 SHA256。"""
    if manifest.get("runtime", {}).get("deepwave") != "0.1.0" or "artifacts" not in manifest:
        return manifest
    cfg = manifest["config"]
    pml = cfg["pml"]
    fingerprint = dict(backend="deepwave", pml_type="deepwave_cpml",
                       inversion_pml_cells=pml["inversion_cells"], reference_pml_cells=pml["reference_cells"],
                       max_vel_m_s=pml["reference_speed_m_s"], pml_freq_hz=pml["frequency_hz"],
                       accuracy=4, strict_step_ratio_one=True, free_surface=False)
    bands = {_band_file_key(stage["band_hz"]): dict(file=f'bands/{stage["file"]}.npz',
                                                  band_hz=stage["band_hz"], obs_preprocessed=True)
             for stage in cfg["stages"]}
    return dict(manifest, format="dual_backend_observation_v1", v4_dw=True, backend_fingerprint=fingerprint,
                files=manifest["artifacts"], bands=bands, water_rows=manifest["model"]["water_rows"],
                dx_m=cfg["spacing_m"], dz_m=cfg["spacing_m"], dt_s=cfg["dt_s"],
                vp_bounds_m_s=cfg["vp_bounds_m_s"])


def write_observation_bundle(
    root,
    *,
    backend_fp,
    vp_true,
    vp_start,
    rho,
    dx_m,
    dz_m,
    dt_s,
    water_rows,
    bounds,
    source_x,
    source_z,
    receiver_x,
    receiver_z,
    train_indices,
    holdout_indices,
    bands,
    provenance=None,
):
    """写出带后端与边界指纹及 SHA-256 的自包含观测归档（供双后端与多阶段统一加载）。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    nz, nx = vp_true.shape
    model_file = root / "models_and_geometry.npz"
    save_npz(
        model_file,
        vp_true=np.asarray(vp_true, dtype=np.float32),
        vp_start=np.asarray(vp_start, dtype=np.float32),
        rho=np.asarray(rho, dtype=np.float32),
        source_x=np.asarray(source_x, dtype=np.int64),
        source_z=np.asarray(source_z, dtype=np.int64),
        receiver_x=np.asarray(receiver_x, dtype=np.int64),
        receiver_z=np.asarray(receiver_z, dtype=np.int64),
        train_indices=np.asarray(train_indices, dtype=np.int64),
        holdout_indices=np.asarray(holdout_indices, dtype=np.int64),
    )
    band_entries = {}
    file_hashes = {"models_and_geometry.npz": sha256(model_file)}
    bands_dir = root / "bands"
    bands_dir.mkdir(parents=True, exist_ok=True)
    for key, payload in bands.items():
        rel = f"bands/{key}.npz"
        path = root / rel
        arrays = dict(
            obs=np.asarray(payload["obs"], dtype=np.float32),
            wavelet=np.asarray(payload["wavelet"], dtype=np.float32),
        )
        if payload.get("direct") is not None:
            arrays["direct"] = np.asarray(payload["direct"], dtype=np.float32)
        if payload.get("mask") is not None:
            arrays["mask"] = np.asarray(payload["mask"], dtype=bool)
        if payload.get("taper") is not None:
            arrays["taper"] = np.asarray(payload["taper"], dtype=np.float32)
        save_npz(path, **arrays)
        file_hashes[rel] = sha256(path)
        band_entries[str(key)] = dict(
            file=rel,
            nt=int(arrays["wavelet"].shape[-1]),
            obs_preprocessed=bool(payload.get("obs_preprocessed", False)),
            has_direct=payload.get("direct") is not None,
            band_hz=payload.get("band_hz"),
            preprocessing=payload.get("preprocessing"),
        )
    manifest = dict(
        format="dual_backend_observation_v1",
        backend_fingerprint=dict(backend_fp),
        shape_zx=[int(nz), int(nx)],
        dx_m=float(dx_m),
        dz_m=float(dz_m),
        dt_s=float(dt_s),
        water_rows=int(water_rows),
        vp_bounds_m_s=[float(bounds[0]), float(bounds[1])],
        bands=band_entries,
        files=file_hashes,
    )
    if provenance is not None:
        manifest["preparation"] = provenance
    manifest_file = root / "manifest.json"
    save_json(manifest_file, manifest)
    return manifest


def load_custom_bundle(root, cfg, *, stage=None):
    """加载带后端指纹锁定的自包含观测归档（支持 Deepwave/ADFWI 与多阶段）。"""
    root = Path(root)
    manifest_file = root / "manifest.json"
    manifest = v4_dw_metadata(read_json(manifest_file))
    verify_observation_backend(manifest, cfg)
    manifest_hash = sha256(manifest_file)
    if manifest.get("v4_dw"):
        qc = read_json(root / "qc_report.json")
        require(qc["passed"] is True and qc["manifest_sha256"] == manifest_hash, "V4-DW 观测清单未通过冻结 QC")

    files = manifest.get("files", {})
    model_path = root / "models_and_geometry.npz"
    model_hash = sha256(model_path)
    require(model_hash == files.get("models_and_geometry.npz"), "模型与几何文件指纹不匹配")
    with np.load(model_path, allow_pickle=False) as m:
        vp_true = m["vp_true"].astype(np.float32).copy()
        v4_dw = manifest.get("v4_dw", False)
        vp_start = m["init_linear_fine" if v4_dw else "vp_start"].astype(np.float32).copy()
        rho = m["rho"].astype(np.float32).copy()
        source_x = m["source_x"].astype(np.int64).copy()
        source_z = m["source_z"].astype(np.int64).copy()
        receiver_x = m["receiver_x"].astype(np.int64).copy()
        receiver_z = m["receiver_z"].astype(np.int64).copy()
        if v4_dw:
            split = m["source_x_train"].size
            np.testing.assert_array_equal(source_x, np.r_[m["source_x_train"], m["source_x_holdout"]])
            train_idx, holdout_idx = np.arange(split), np.arange(split, source_x.size)
        else:
            train_idx = m["train_indices"].astype(np.int64).copy()
            holdout_idx = m["holdout_indices"].astype(np.int64).copy()

    all_ids = np.r_[train_idx, holdout_idx]
    require(train_idx.size and np.unique(all_ids).size == all_ids.size
            and all_ids.min() >= 0 and all_ids.max() < source_x.size, "训练、留出炮为空、重复或越界")
    nz, nx = vp_true.shape
    dx_m = float(manifest["dx_m"])
    dz_m = float(manifest["dz_m"])
    dt_s = float(manifest["dt_s"])
    water_rows = int(manifest["water_rows"])
    bounds = tuple(float(v) for v in manifest["vp_bounds_m_s"])

    band_hz = stage["band_hz"] if stage is not None else cfg["band_hz"]
    if stage and stage.get("pml_freq_hz") is not None and stage["pml_freq_hz"] != cfg["pml"].get("pml_freq_hz"):
        raise ValueError("阶段 PML 频率与已校验指纹不同")
    band_key = _band_file_key(band_hz, stage)
    bands_meta = manifest.get("bands", {})
    if band_key not in bands_meta and not (stage and stage.get("file")):
        matches = [key for key, meta in bands_meta.items() if meta.get("band_hz") == band_hz]
        if len(matches) == 1:
            band_key = matches[0]
    if band_key not in bands_meta:
        raise ValueError(f"观测归档中缺少频带键 {band_key!r}（可用：{sorted(bands_meta.keys())}）")
    bmeta = bands_meta[band_key]
    if bmeta.get("band_hz") is not None and bmeta["band_hz"] != band_hz:
        raise ValueError("阶段指定文件与声明频带不一致")
    band_rel = bmeta["file"]
    band_path = root / band_rel
    band_hash = sha256(band_path)
    require(band_hash == files.get(band_rel), f"频带观测文件指纹不匹配：{band_rel}")
    with np.load(band_path, allow_pickle=False) as b:
        obs_all = b["obs"].astype(np.float32).copy()
        wavelet = b["wavelet"].astype(np.float32).copy()
        direct_all = b["direct"].astype(np.float32).copy() if "direct" in b else None
        mask_saved = b["mask"].astype(bool).copy() if "mask" in b else None
        taper_saved = b["taper"].astype(np.float32).copy() if "taper" in b else None

    nt = int(wavelet.shape[-1])
    expected = (source_x.size, nt, receiver_x.size)
    require(wavelet.ndim == 1 and obs_all.shape == expected and
            (direct_all is None or direct_all.shape == expected), "子波或压力数组维度不一致")
    prep = cfg.get("preprocessing", {})
    subtract_direct = bool(prep.get("subtract_direct", False))
    locked = bmeta.get("preprocessing")
    if v4_dw:
        locked = dict(subtract_direct=True, record_taper_s=manifest["config"]["wavelet"]["record_taper_s"])
    if bmeta.get("obs_preprocessed"):
        # 冻结散射场不可恢复为全波场，已施加的窗也不能由新配置替换。
        if locked is not None:
            duration = prep.get("record_taper_s", locked["record_taper_s"])
            if subtract_direct != locked["subtract_direct"] or duration != locked["record_taper_s"]:
                raise ValueError("配置与冻结观测预处理不一致")
        elif direct_all is not None and not subtract_direct:
            raise ValueError("已处理归档含直达波参考场，需要明确扣除直达波")
    if subtract_direct and direct_all is None:
        raise ValueError("配置要求 subtract_direct=True，但观测归档未提供 direct 场")
    if "record_taper_s" in prep:
        taper_1d = cosine_record_taper(nt, dt_s, prep["record_taper_s"])
        taper = taper_1d[None, :, None]
    elif locked is not None:
        taper = cosine_record_taper(nt, dt_s, locked["record_taper_s"])[None, :, None]
    elif taper_saved is not None:
        taper = taper_saved.reshape(1, nt, 1) if taper_saved.ndim == 1 else taper_saved
    else:
        taper = np.ones((1, nt, 1), dtype=np.float32)

    if bmeta.get("obs_preprocessed") and taper_saved is not None:
        frozen = taper_saved.reshape(1, nt, 1) if taper_saved.ndim == 1 else taper_saved
        require(np.array_equal(taper, frozen), "时间窗与已处理观测不一致")
    require(taper.ndim == 3 and taper.shape[0] in (1, source_x.size) and taper.shape[1] == nt
            and taper.shape[2] in (1, receiver_x.size), "时间窗须可广播至全炮记录")
    holdout_taper = taper if taper.shape[0] == 1 else taper[holdout_idx]
    taper = taper if taper.shape[0] == 1 else taper[train_idx]
    obs_train = obs_all[train_idx]
    direct_train = direct_all[train_idx] if direct_all is not None else None
    obs_holdout = obs_all[holdout_idx] if holdout_idx.size else None
    direct_holdout = direct_all[holdout_idx] if (direct_all is not None and holdout_idx.size) else None

    if mask_saved is None:
        mask = np.ones((train_idx.size, receiver_x.size), dtype=bool)
    elif mask_saved.shape[0] == source_x.size:
        mask = mask_saved[train_idx]
    else:
        mask = mask_saved

    require(mask.shape == (train_idx.size, receiver_x.size) and mask.any(), "训练道掩码无效")
    holdout_mask = mask_saved[holdout_idx] if mask_saved is not None and mask_saved.shape[0] == source_x.size else None
    sediment = np.broadcast_to(np.arange(nz)[:, None] >= water_rows, (nz, nx)).copy()
    x = np.arange(nx, dtype=np.float64) * dx_m
    z = np.arange(nz, dtype=np.float64) * dz_m
    t = np.arange(nt, dtype=np.float64) * dt_s
    offsets = dx_m * np.abs(source_x[train_idx, None] - receiver_x[None, :])
    case = dict(
        source_x=source_x[train_idx],
        source_z=source_z[train_idx],
        receiver_x=receiver_x,
        receiver_z=receiver_z,
        rho=rho,
        dx_m=dx_m,
        dz_m=dz_m,
        dt_s=dt_s,
        water_rows=water_rows,
    )
    holdout_case = dict(
        source_x=source_x[holdout_idx],
        source_z=source_z[holdout_idx],
        receiver_x=receiver_x,
        receiver_z=receiver_z,
        rho=rho,
        dx_m=dx_m,
        dz_m=dz_m,
        dt_s=dt_s,
        water_rows=water_rows,
    )
    fingerprints = {
        "manifest.json": manifest_hash,
        "models_and_geometry.npz": sha256(model_path),
        band_rel: sha256(band_path),
    }
    return dict(
        data=dict(truth=vp_true, start=vp_start, rho=rho),
        coords=(x, z, t),
        ids=train_idx + 1,
        holdout_ids=holdout_idx + 1,
        mask=mask,
        taper=taper,
        offsets=offsets,
        obs=obs_train,
        direct=direct_train,
        holdout_obs=obs_holdout,
        holdout_direct=direct_holdout,
        holdout_taper=holdout_taper,
        holdout_mask=holdout_mask,
        obs_preprocessed=bool(bmeta.get("obs_preprocessed", False)),
        pulse=wavelet,
        case=case,
        holdout=holdout_case,
        sediment=sediment,
        bounds=bounds,
        water_rows=water_rows,
        dt_s=dt_s,
        manifest=manifest,
        band_key=band_key,
        fingerprints=fingerprints,
    )


def load_data(cfg, *, stage=None):
    """以配置选择已经验证的观测归档，强制校验后端指纹，返回训练与留出信息。"""
    root = resolve(cfg["observations"])
    manifest_path = root / "manifest.json"
    manifest = v4_dw_metadata(read_json(manifest_path))
    verify_observation_backend(manifest, cfg)

    if cfg["dataset"] == "custom_acoustic" or manifest.get("format") == "dual_backend_observation_v1":
        bundle = load_custom_bundle(root, cfg, stage=stage)
        if "initial_vp" in cfg:
            path = resolve(cfg["initial_vp"])
            digest = sha256(path)
            vp = np.load(path, allow_pickle=False)
            require(vp.dtype == np.float32 and sha256(path) == digest, "初模须为稳定的 FP32 .npy 文件")
            bundle["data"]["reference_start"] = bundle["data"]["start"]
            bundle["data"]["start"] = checked_vp(dict(vp=torch.from_numpy(vp)), bundle)
            bundle["fingerprints"]["initial_vp"] = digest
        return bundle
    if "initial_vp" in cfg:
        raise ValueError("initial_vp 需要双后端观测归档；历史 Split-PML 入口使用 --relay-from")

    band = stage["band_hz"] if stage is not None else cfg["band_hz"]
    if cfg["dataset"] == "marmousi_221x601":
        return load_221(root, band, cfg=cfg)

    from ._marmousi_25m import HOLDOUT_25M, load_band, select_shots
    ids = select_shots(manifest, cfg["train_shots"])
    holdout = np.asarray(manifest["holdout_shot_indices"], dtype=int)
    if not np.array_equal(holdout, HOLDOUT_25M) or np.isin(ids, holdout).any():
        raise ValueError("25 m 冻结留出炮不同或与训练炮重叠")
    case = load_band(root, manifest, band, ids)
    if case["config"]["nabc"] != cfg["pml"]["cells"]:
        raise ValueError("配置与 25 m 观测配方 PML 格数不一致")
    files = ("coarse.npz", f"coarse_{band}hz.npy")
    return dict(data=dict(start=case["start"], truth=case["vp"], rho=case["rho"]),
                coords=(case["x"], case["z"], case["t"]), bounds=tuple(case["config"]["vp_bound_m_s"]),
                sediment=np.ones(case["vp"].shape, dtype=bool), case=case, obs=case["obs"],
                root=root, manifest=manifest, ids=ids + 1, holdout_ids=holdout + 1,
                water_rows=0, dt_s=float(case["config"]["dt_s"]), obs_preprocessed=False, direct=None,
                fingerprints={"manifest.json": sha256(manifest_path), **{name: manifest["files"][name] for name in files}})


def read_checkpoint(path):
    """读取本地张量检查点，允许历史 Vp/终模 NPZ 用于只读取物理速度。"""
    path = Path(path)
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
    """原子发布一个接受步的完整状态，供同频或跨阶段续跑。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)
