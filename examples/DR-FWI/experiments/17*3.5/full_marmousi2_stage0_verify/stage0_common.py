"""Stage 0 验证实验的绝对路径、硬件锁定与共用物理配置。

严格边界：
- 仅绑定 mars GPU 1 (NVIDIA A100-SXM4-80GB, UUID GPU-7c07fa17-9c5f-fed3-2ecb-38e1991d3157)；
- 只读引用 full_marmousi2_17km_overnight 下的冻结归档与基线结果，绝不写入该目录。
"""

from datetime import datetime
from importlib.metadata import version
import os
from pathlib import Path
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
DR = HERE.parents[1]
ROOT = DR.parents[1]
for _p in (str(ROOT), str(DR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
(HERE / ".mpl").mkdir(parents=True, exist_ok=True)

GPU_UUID = "GPU-7c07fa17-9c5f-fed3-2ecb-38e1991d3157"
SEED = 1234
HOLD = list(range(3, 84, 7))
LEFT_HOLD = [3, 10, 17, 24]
ARMS = ["s0_ws_v2_strip", "s0_l2_strip"]

FROZEN_25M = HERE / "frozen_stage0_25m"
RESULTS = HERE / "results"
CONFIGS = HERE / "configs"
LOGS = HERE / "logs"
RUNS = HERE / "runs"

OVERNIGHT = EXPERIMENTS / "full_marmousi2_17km_overnight"
FROZEN_12P5M = OVERNIGHT / "frozen_full_12p5m"
OVERNIGHT_WS_DIR = OVERNIGHT / "runs/full_ws_v2_11hz"
OVERNIGHT_L2_DIR = OVERNIGHT / "runs/full_l2_peak"

BAND_HZ = [1.5, 4.5]
BAND_KEYS = ["band_4p5_off6km", "band_4p5_off11km"]
EVAL_BANDS_12P5M = {"band_8p5": [2.5, 8.5], "band_15": [2.5, 15.0]}
SAFE_WS_EVAL = dict(
    tolerance=1e-5,
    relative_tolerance=True,
    cache_observed=True,
    chunk_size=1024,
    symmetric_self=True,
)
WS_V2_4P5 = dict(
    tolerance=1e-5,
    relative_tolerance=True,
    cache_observed=True,
    chunk_size=1024,
    symmetric_self=True,
    frequencies=[1.8, 2.8, 4.2],
    per_band_matched=True,
    rho_ref=0.035,
)


def now():
    """返回包含时区的本地 ISO 时间字符串。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def bind_gpu1():
    """在导入 torch 前严格锁定 mars GPU 1 UUID，并关闭两种 TF32。"""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU_UUID
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dw_ver = version("deepwave")
    if dw_ver != "0.1.0":
        raise RuntimeError(f"期望 deepwave==0.1.0，实际 {dw_ver}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f"期望仅可见 1 张 GPU (GPU 1)，实际 count={torch.cuda.device_count()}")
    props = torch.cuda.get_device_properties(0)
    actual_uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
    dev_name = torch.cuda.get_device_name(0)
    if actual_uuid != GPU_UUID:
        raise RuntimeError(f"GPU UUID 不匹配：期望 {GPU_UUID}，实际 {actual_uuid}")
    if "A100" not in dev_name:
        raise RuntimeError(f"期望 NVIDIA A100，实际 {dev_name}")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("TF32 未彻底关闭")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    gpu_info = dict(
        hostname=socket.gethostname(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        pytorch_cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
        device_name=dev_name,
        device_uuid=actual_uuid,
        total_memory_bytes=int(props.total_memory),
        matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
    )
    return torch, gpu_info


def environment():
    """记录软件版本、物理 GPU 列表、随机种子与 Git 基线。"""
    import torch

    return dict(
        time=now(),
        hostname=socket.gethostname(),
        python=sys.version,
        executable=sys.executable,
        seed=SEED,
        tf32=False,
        packages={k: version(k) for k in ("torch", "deepwave", "numpy", "scipy", "matplotlib")},
        cuda=torch.version.cuda,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        gpus=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).splitlines(),
    )


def base_25m(max_vel=4800.0):
    """返回 Stage 0 (25 m, 1.5-4.5 Hz, 32 格 CPML) 共享物理底座配置。"""
    return dict(
        dataset="custom_acoustic",
        backend="deepwave",
        observations=str(FROZEN_25M.relative_to(ROOT)),
        pml=dict(
            type="deepwave_cpml",
            cells=32,
            max_vel_m_s=float(max_vel),
            pml_freq_hz=3.5,
            accuracy=4,
            strict_step_ratio_one=True,
            free_surface=False,
        ),
        preprocessing=dict(subtract_direct=True, record_taper_s=0.5),
    )


def base_12p5m_overnight(max_vel=4800.0):
    """返回与 frozen_full_12p5m 指纹严格一致的 12.5 m 物理配置（用于跨网留出硬检）。"""
    return dict(
        dataset="custom_acoustic",
        backend="deepwave",
        observations=str(FROZEN_12P5M.relative_to(ROOT)),
        pml=dict(
            type="deepwave_cpml",
            cells=20,
            max_vel_m_s=float(max_vel),
            pml_freq_hz=10.0,
            accuracy=4,
            strict_step_ratio_one=True,
            free_surface=False,
        ),
        preprocessing=dict(subtract_direct=True, record_taper_s=0.5),
    )
