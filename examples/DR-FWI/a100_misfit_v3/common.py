"""复用只读 V2 算子与目标。速度网格为 [z,x]，散射压力为 [炮,时间,道]。"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


CONFIG = read_json(ROOT / "config.json")
V2_DIR = (ROOT / CONFIG["source_v2"]["directory"]).resolve()
HYBRID = "ws_hybrid_2d"
WEIGHT = CONFIG["fixed_hybrid"]["lambda_l2"]
OPT = CONFIG["continuation"]
DIAG = CONFIG["diagnostics"]


def load_v2_module(name, filename):
    """按独立模块名读取 V2 Python 源码，跳过字节码的读写。"""
    path = V2_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


v2 = load_v2_module("fwi_v2_common", "common.py")
# V2 入口按其原始名字导入 common，仅在加载该入口时绑定到 V2。
local_common = sys.modules["common"]
try:
    sys.modules["common"] = v2
    v2_run = load_v2_module("fwi_v2_run", "run_v2.py")
finally:
    sys.modules["common"] = local_common


@contextmanager
def new_output(path):
    """独占一个空输出目录，拒绝覆盖历史结果和受保护源码。"""
    path = Path(path).resolve()
    protected = (V2_DIR, REPO / "ADFWI", ROOT.parent / "workflow")
    if any(path == item or item in path.parents for item in protected):
        raise ValueError(f"输出目录位于只读范围内: {path}")
    path.mkdir(parents=True, exist_ok=True)
    lock = path / ".writer"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(f"{socket.gethostname()} {os.getpid()}\n")
    try:
        if any(item != lock for item in path.iterdir()):
            raise FileExistsError(f"请使用空输出目录: {path}")
        yield path
    finally:
        lock.unlink()


def init_device():
    """使用唯一显式绑定并验证 UUID 的可见 CUDA 卡，沿用 V2 的 FP32 设置。"""
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES") or v2.CONFIG["gpu"]["uuid"]
    binding = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if not uuid.startswith("GPU-") or binding != uuid:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES 需绑定单一 GPU UUID: {uuid}")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    if torch.cuda.device_count() != 1:
        raise RuntimeError("V3 需要一张可见的 CUDA GPU")
    torch.set_num_threads(1)
    seed = v2.CONFIG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(host=socket.gethostname(), gpu_uuid=uuid, gpu=torch.cuda.get_device_name(v2.DEVICE),
                torch=str(torch.__version__), cuda=torch.version.cuda, python=sys.version,
                numpy=np.__version__, scipy=v2.scipy.__version__, seed=seed, tf32=False)


def sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def provenance(data, runtime):
    """散射输入、四组终模及实际代码的 SHA256，路径以仓库为根。"""
    archived = v2.EFFECTIVE["runtime"]["code_sha256"]
    files = [REPO / name for name in archived]
    files.extend(data.files.values())
    files.extend([V2_DIR / "config.json", V2_DIR / "comparison_summary.json", V2_DIR / "launch.sh"])
    files.extend(V2_DIR / "results" / arm / "history.jsonl" for arm in v2.ARMS)
    files.extend(ROOT / name for name in ("config.json", "common.py", "run_v3.py", "diagnose_v3.py",
                                         "compare_v3.py", "launch.sh"))
    hashes = {str(path.relative_to(REPO)): sha256(path) for path in files}
    return dict(repo_head=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                                  text=True).strip(),
                source_v2=str(V2_DIR), runtime=runtime, sha256=hashes,
                v2_run_code_hash_differences={
                    name: dict(at_v2_run=digest, current=hashes[name])
                    for name, digest in archived.items() if hashes[name] != digest
                })


@dataclass
class FrozenInputs:
    manifest: dict
    model: dict
    geometry: dict
    pulse: np.ndarray
    offset_m: np.ndarray
    ntrain: int
    models: dict
    files: dict


def load_frozen():
    """仅加载原 V2 冻结数据、终模和炮检索引，坐标及偏移距单位为 m。"""
    manifest = read_json(v2.FROZEN / "manifest.json")
    files = {name: v2.FROZEN / manifest[name]
             for name in ("model_file", "wavelet_file", "observed_file", "direct_file", "step0_file")}
    files.update(manifest=v2.FROZEN / "manifest.json", step0_lag=v2.FROZEN / "step0_lag.npz")
    files.update({arm: V2_DIR / "results" / arm / "vp_final.npy" for arm in v2.ARMS})
    with np.load(files["model_file"]) as frozen:
        model = {key: frozen[key] for key in ("vp_true", "vp_init", "rho", "z_m", "x_m")}
        geom = {key: frozen[key] for key in ("source_x", "source_z", "receiver_x", "receiver_z",
                                             "source_x_train", "source_x_holdout")}
    with np.load(files["wavelet_file"]) as frozen:
        pulse, t_s = frozen["wavelet"], frozen["t_s"]
    ntrain = len(geom["source_x_train"])
    effective = v2.EFFECTIVE
    model_config = v2.CONFIG["model"]
    if ((ntrain, len(geom["source_x_holdout"]), len(geom["receiver_x"])) != (24, 4, 151)
            or ntrain != effective["batch_size"] or ntrain != v2_run.OPT["batch_size"]
            or not np.array_equal(geom["source_x"], np.r_[geom["source_x_train"], geom["source_x_holdout"]])
            or np.intersect1d(geom["source_x_train"], geom["source_x_holdout"]).size
            or any(not np.array_equal(geom[key], manifest["acquisition"][key]) for key in geom)
            or (V2_DIR / CONFIG["source_v2"]["start_model"]) != files[HYBRID]):
        raise ValueError("冻结炮检几何、训练留出顺序或接力起点不一致")
    if (tuple(manifest["shape_zx"]) != tuple(model_config["shape_zx"])
            or not np.array_equal(model["z_m"], np.arange(model_config["shape_zx"][0]) * model_config["dz_m"])
            or not np.array_equal(model["x_m"], np.arange(model_config["shape_zx"][1]) * model_config["dx_m"])
            or effective["pml_cells"] != 32 or effective["pml_cells"] != manifest["pml"]["selected_cells"]
            or not manifest["pml"]["passed"]
            or pulse.shape != (effective["nt"],) or not np.isfinite(pulse).all()
            or not np.array_equal(t_s, np.arange(effective["nt"]) * effective["dt_s"])):
        raise ValueError("冻结网格、子波或 Split-PML 配置不一致")
    models = {arm: np.load(files[arm]) for arm in v2.ARMS}
    models["initial"] = model["vp_init"]
    offset = np.abs(geom["source_x"][:, None] - geom["receiver_x"][None, :]) * model_config["dx_m"]
    return FrozenInputs(manifest, model, geom, pulse, offset, ntrain, models, files)


def load_pressure(data):
    """读取 V2 参考散射场、32 格直达场及已存初模散射场 [炮,时间,道]。"""
    with np.load(data.files["observed_file"]) as frozen:
        obs = frozen["obs_sub"]
    with np.load(data.files["step0_file"]) as frozen:
        initial = frozen["scattered"]
    direct = np.load(data.files["direct_file"])
    shape = (len(data.geometry["source_x"]), len(data.pulse), len(data.geometry["receiver_x"]))
    for field in (obs, initial, direct):
        if (field.shape != shape or list(shape) != data.manifest["pressure_shape"]
                or field.dtype != np.float32 or not np.isfinite(field).all()):
            raise ValueError("冻结压力形状、类型或有限性异常")
    return obs, direct, initial


def masks(data):
    """按 V2 坐标构造沉积层及 2000–2750 m 深层布尔掩码 [z,x]。"""
    z = np.broadcast_to(data.model["z_m"][:, None], data.model["vp_true"].shape)
    low, high = v2.CONFIG["model"]["deep_bounds_m"]
    sediment = np.ones(z.shape, dtype=bool)
    sediment[:v2.CONFIG["model"]["water_rows"]] = False
    return sediment, sediment & (z >= low) & (z <= high)


def make_operator(data, velocity, trainable=False):
    return v2.make_operator(velocity, data.model["rho"], data.geometry, data.pulse,
                            data.manifest["pml"]["selected_cells"], trainable=trainable)


def make_ws(data):
    return v2.make_ws(v2.ARMS[HYBRID]["rho"], training=True, ntrain=data.ntrain)


def hybrid_loss(op, data, ws, obs, direct, *, backward=False, split=False):
    n = data.ntrain
    return v2_run.losses(op, obs[:n], direct[:n], ws, "hybrid", WEIGHT, backward=backward, split=split)


def make_guard(sediment, deep, bounds):
    """与 V2 一样在局部实例上应用已冻结的 35 m/s 阈值。"""
    limits = dict(OPT["physical_step_guard"])
    max_rms = limits.pop("max_rms")
    guard = v2.PhysicalStepGuard(sediment, {"deep": deep}, bounds, max_rms=20.0, **limits)
    guard.max_rms = max_rms
    return guard
