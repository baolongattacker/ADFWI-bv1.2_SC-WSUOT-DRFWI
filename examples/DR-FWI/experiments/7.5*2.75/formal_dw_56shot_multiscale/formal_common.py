"""S2 统一物理参数及设备约束。"""
import os
import sys
import subprocess
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
DR = HERE.parents[1]
ROOT = DR.parents[1]
sys.path[:0] = [str(ROOT), str(DR)]
FROZEN = HERE/"frozen_56shot"
RESULTS = HERE/"results"
UUIDS = ["GPU-a73531db-f258-696a-7e8f-042e6a0da27f", "GPU-98dd48d0-b95d-0ccc-d1a7-f5ee5cbefecb"]
SEED = 1234
HOLD = [3,10,17,24,31,38,45,52]
BANDS = {"band_8p5":[2.5,8.5], "band_11":[2.5,11.], "band_15":[2.5,15.]}
BASE = dict(dataset="custom_acoustic", backend="deepwave", observations=str(FROZEN.relative_to(ROOT)),
            pml=dict(type="deepwave_cpml",cells=20,max_vel_m_s=4800.,pml_freq_hz=10.,
                     accuracy=4,strict_step_ratio_one=True,free_surface=False),
            preprocessing=dict(subtract_direct=True,record_taper_s=.25))


def now():
    """返回包含时区的本地时间字符串。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def bind(uuid):
    """按物理 UUID 限定 A10，返回关闭两种 TF32 的 torch。"""
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid,NVIDIA_TF32_OVERRIDE="0")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if (version("deepwave")!="0.1.0" or torch.cuda.device_count()!=1 or
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")!=uuid[4:] or
            torch.cuda.get_device_name(0)!="NVIDIA A10" or torch.backends.cuda.matmul.allow_tf32
            or torch.backends.cudnn.allow_tf32):
        raise RuntimeError("Deepwave 版本、A10 绑定或 TF32 错误")
    torch.manual_seed(SEED)
    return torch


def environment():
    """记录版本、物理设备、种子和工作树基线。"""
    import torch
    return dict(time=now(),python=sys.version,executable=sys.executable,seed=SEED,tf32=False,
                packages={k:version(k) for k in ("torch","deepwave","numpy","scipy","matplotlib")},
                cuda=torch.version.cuda,git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                gpus=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,uuid,driver_version,memory.total",
                                              "--format=csv,noheader"],text=True).splitlines())


def verify_bundle():
    """验证 56 炮清单、QC 与全部归档 SHA-256，返回文件指纹。"""
    from workflow.data_io import read_json,require,sha256
    qc = read_json(FROZEN/"qc_report.json")
    expected = dict(read_json(FROZEN/"manifest.json")["files"])
    expected["manifest.json"] = qc["manifest_sha256"]
    require(qc["passed"] and all(sha256(FROZEN/k)==v for k,v in expected.items()),"冻结归档失效")
    expected["qc_report.json"] = sha256(FROZEN/"qc_report.json")
    return expected
