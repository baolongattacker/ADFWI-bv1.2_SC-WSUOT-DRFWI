"""V4-DW 共享物理量和优化。优化、掩码及计量复用 V4 实现。"""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
FROZEN = ROOT / "frozen"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT.parent))

from workflow._step_guard import PhysicalStepGuard, StepRejected

CONFIG_PATH = ROOT / "config.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
ARMS = CONFIG["arm_sources"]
STAGES = CONFIG["stages"]
OPT = CONFIG["optimization"]
DX = CONFIG["spacing_m"]
DT = CONFIG["dt_s"]
NT = CONFIG["nt"]
BOUNDS = CONFIG["vp_bounds_m_s"]
PML = CONFIG["pml"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, write, mode="wb"):
    """同目录临时文件写完后替换，读者只看到完整的产物。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_json(path, values):
    payload = (json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(payload))


def write_manifest(path, manifest):
    """原子写入 UTF-8 清单，返回实际落盘字节的 SHA256。"""
    save_json(path, manifest)
    return sha(path)


def save_npz(path, **values):
    atomic_write(path, lambda f: np.savez(f, **values))


def read_npz(path):
    with np.load(path, allow_pickle=False) as values:
        return dict(values)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_path(path):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    return path


def file_hashes(paths):
    return {str(path.relative_to(REPO)): sha(path) for path in sorted(paths)}


def init_device():
    """初始化单卡 FP32，确认逻辑 CUDA 设备绑定到指定物理 UUID。"""
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid or torch.cuda.device_count() != 1:
        raise RuntimeError("请通过 CUDA_VISIBLE_DEVICES 指定单个物理 GPU UUID")
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    props = torch.cuda.get_device_properties(0)
    return torch.device("cuda:0"), dict(
        gpu_uuid=uuid, gpu=props.name, total_bytes=props.total_memory,
        python=sys.version, numpy=np.__version__, 
        torch=torch.__version__, cuda=torch.version.cuda, tf32=False,
        seed=CONFIG["seed"], host=os.uname().nodename,
    )


def time_axis():
    return np.arange(NT, dtype=np.float64) * DT


def start_taper(times, length):
    return 0.5 * (1 - np.cos(np.pi * np.clip(times / length, 0, 1)))


def record_taper():
    return start_taper(time_axis()[::-1], CONFIG["wavelet"]["record_taper_s"]).astype(np.float32)


def shot_batches(indices, batch_size):
    if batch_size < 1:
        raise ValueError("微批炮数必须为正")
    for first in range(0, len(indices), batch_size):
        yield indices[first:first + batch_size]


@torch.no_grad()
def pressure(operator, indices, batch_size):
    """分批返回有限的 CPU FP32 压力，按原始炮 ID 顺序拼接。"""
    parts = []
    for part in shot_batches(indices, batch_size):
        result = operator.forward(shot_index=part, checkpoint_segments=0)["p"]
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("正演压力存在 NaN/Inf")
        parts.append(result.cpu().numpy())
    return np.concatenate(parts)


def observation_peak(obs):
    peak = obs.abs().amax(dim=1, keepdim=True)
    return torch.where(peak > 0, peak, 1.0)


def peak_l2(syn, obs, peak, dt=DT):
    return 0.5 * dt * ((syn - obs) / peak).square().sum()


def training_loss(operator, obs, direct, peak, taper, indices, batch_size, checkpoint_segments, *, backward):
    """累加 V2 同定义的炮集平方和，训练时逐微批反传并释放各计算图。"""
    vp = operator.model.vp
    if backward:
        vp.grad = None
    total = 0.0
    with torch.set_grad_enabled(backward):
        for part in shot_batches(indices, batch_size):
            select = torch.as_tensor(part, device=vp.device)
            p = operator.forward(shot_index=part, checkpoint_segments=checkpoint_segments if backward else 0)["p"]
            syn = (p - direct.index_select(0, select)) * taper
            loss = peak_l2(syn, obs.index_select(0, select), peak.index_select(0, select))
            value = float(loss.detach())
            if not math.isfinite(value):
                if backward:
                    raise FloatingPointError("训练梯度的前向损失非有限")
                return value
            if backward:
                loss.backward()
            total += value
    return total


def smooth_gradient(grad, water_rows, sigma_zx):
    """对完整梯度的沉积矩形区反射平滑，格数为尺度，补回零水层梯度。"""
    field = grad[None, None, water_rows:, :]
    for axis, sigma in ((-1, sigma_zx[1]), (-2, sigma_zx[0])):
        radius = math.ceil(4 * sigma)
        offsets = torch.arange(-radius, radius + 1, device=grad.device, dtype=grad.dtype)
        weight = torch.exp(-0.5 * (offsets / sigma).square())
        weight = weight / weight.sum()
        if axis == -1:
            field = F.conv2d(F.pad(field, (radius, radius, 0, 0), mode="reflect"), weight.view(1, 1, 1, -1))
        else:
            field = F.conv2d(F.pad(field, (0, 0, radius, radius), mode="reflect"), weight.view(1, 1, -1, 1))
    return F.pad(field[0, 0], (0, 0, water_rows, 0))


def make_guard(masks, device):
    options = dict(OPT["guard"])
    max_rms = options.pop("max_rms")
    options.pop("max_loss_multiple")
    sediment = torch.as_tensor(masks["sediment"], device=device)
    regions = {key: torch.as_tensor(mask, device=device) for key, mask in masks.items() if key != "sediment"}
    guard = PhysicalStepGuard(sediment, regions, BOUNDS, max_rms=min(20, max_rms), **options)
    guard.max_rms = max_rms
    return guard


@torch.no_grad()
def project(vp, truth, water):
    """保留异常供护栏识别；正常时限制 m/s 范围并逐点冻结水层。"""
    if bool(torch.isfinite(vp).all()):
        vp.clamp_(*BOUNDS)
        vp[water] = truth[water]


def make_adam(vp, lr, eps):
    return torch.optim.Adam([vp], lr=lr, eps=eps, betas=tuple(OPT["betas"]))


def make_scheduler(adam, steps):
    floor = OPT["eta_min_fraction"]
    return torch.optim.lr_scheduler.LambdaLR(adam, lambda step: floor + (1 - floor) * (1 + math.cos(
        math.pi * min(step, steps) / steps)) / 2)


@torch.no_grad()
def calibrate(vp, truth, water, guard, target):
    """用真实 FP32 Adam 和投影搜首步速度更新 RMS，所有标定试探均恢复。"""
    gradient = vp.grad
    if gradient is None or not bool(torch.isfinite(gradient).all()):
        raise FloatingPointError("首步标定缺少有限梯度")
    grad_rms = float(gradient[guard.sediment].double().square().mean().sqrt())
    if not grad_rms > 0:
        raise ValueError("首步标定的沉积梯度 RMS 为零")
    epsilon = max(OPT["adam_eps"], OPT["eps_rms_factor"] * grad_rms)
    adam = make_adam(vp, 1, epsilon)
    old = vp.detach().clone()
    state = deepcopy(adam.state_dict())

    def trial(lr):
        vp.copy_(old)
        adam.load_state_dict(deepcopy(state))
        adam.param_groups[0]["lr"] = lr
        adam.step()
        project(vp, truth, water)
        return guard.inspect(old, vp)

    try:
        low, high = 0.0, float(target)
        for _ in range(32):
            row = trial(high)
            if row.get("rms_m_s", -1) >= target:
                break
            if "nonfinite_velocity" in row["reasons"]:
                raise FloatingPointError("首步标定产生非有限速度")
            low, high = high, 2 * high
        else:
            raise RuntimeError("首步标定找不到包含目标的区间")
        for _ in range(40):
            lr = (low + high) / 2
            row = trial(lr)
            error = row["rms_m_s"] - target
            if abs(error) <= min(1e-4, OPT["first_rms_rel_tol"] * target):
                if row["reasons"]:
                    raise RuntimeError(f"标定的首步违背速度护栏: {row}")
                return dict(lr=lr, eps=epsilon, gradient_rms=grad_rms, target_rms_m_s=target,
                            measured_rms_m_s=row["rms_m_s"])
            if error < 0:
                low = lr
            else:
                high = lr
        raise RuntimeError("首步标定未达到 RMS 容差")
    finally:
        vp.copy_(old)
        adam.load_state_dict(state)


@torch.no_grad()
def guarded_update(vp, truth, water, adam, scheduler, guard, previous_loss, evaluate, *, first_target=None, first_backoff=False):
    """从同一事务快照试探候选，接受后仅推进一次名义调度。"""
    if not math.isfinite(previous_loss) or previous_loss <= 0:
        raise ValueError("护栏需要正且有限的步前损失")
    if vp.grad is None or not bool(torch.isfinite(vp.grad).all()):
        raise FloatingPointError("更新梯度不存在或非有限")
    previous = vp.detach().clone()
    gradient = vp.grad.detach().clone()
    adam_state = deepcopy(adam.state_dict())
    schedule_state = deepcopy(scheduler.state_dict())
    nominal = adam.param_groups[0]["lr"]

    def restore():
        vp.copy_(previous)
        vp.grad = gradient.clone()
        adam.load_state_dict(deepcopy(adam_state))
        scheduler.load_state_dict(deepcopy(schedule_state))

    first_step = first_target is not None
    loss_limit = previous_loss if first_step else OPT["guard"]["max_loss_multiple"] * previous_loss
    attempts = []
    try:
        retries = 0 if first_step and not first_backoff else guard.max_retries
        for retry in range(retries + 1):
            if retry:
                restore()
            lr = nominal * guard.backoff ** retry
            adam.param_groups[0]["lr"] = lr
            adam.step()
            project(vp, truth, water)
            row = guard.inspect(previous, vp)
            row.update(retry=retry, lr=lr, nominal_lr=nominal, objective_candidate=None)
            if first_step and "rms_m_s" in row:
                actual = row["rms_m_s"]
                if actual <= 0 or (retry == 0 and abs(actual - first_target) > OPT["first_rms_rel_tol"] * first_target):
                    row["reasons"].append("first_update_rms")
            if not row["reasons"]:
                loss = float(evaluate())
                row["objective_candidate"] = loss if math.isfinite(loss) else None
                if not math.isfinite(loss) or loss >= loss_limit:
                    row["reasons"].append("objective")
            attempts.append(row)
            if not row["reasons"]:
                if first_step:
                    # 首步回退后，以实际接受学习率为本阶段余弦预算的起点。
                    adam.param_groups[0]["initial_lr"] = lr
                    scheduler.base_lrs[0] = lr
                    row["accepted_stage_base_lr"] = lr
                scheduler.step()
                return (vp - previous).detach().clone(), attempts
    except BaseException:
        restore()
        raise
    restore()
    raise StepRejected(attempts)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def regional_masks(models):
    z, x = models["z_m"][:, None], models["x_m"][None, :]
    sediment = ~models["water"]
    deep = sediment & (z >= 2000) & (z <= 2750)
    return dict(sediment=sediment, deep=deep,
                core=sediment & (z >= 475) & (z <= 2000) & (x >= 1500) & (x <= 6000),
                deep_left=deep & (x < 1500), deep_right=deep & (x > 6000),
                deep_corners=deep & ((x < 1500) | (x > 6000)))


def relative_l2(candidate, reference):
    reference = np.asarray(reference, dtype=np.float64)
    denominator = np.linalg.norm(reference)
    if not denominator > 0 or not np.isfinite(denominator):
        raise ValueError("参考场能量为零或非有限")
    result = np.linalg.norm(np.asarray(candidate, dtype=np.float64) - reference) / denominator
    if not np.isfinite(result):
        raise FloatingPointError("相对 L2 非有限")
    return float(result)


def offset_m(models):
    return DX * np.abs(models["source_x"][:, None] - models["receiver_x"][None, :])


def load_band(stage):
    return read_npz(FROZEN / "bands" / (stage["file"] + ".npz"))


def stage_cursor(completed, stages=STAGES):
    """从全局已接受步确定下一阶段号和阶段内已完成步；全部完成返回末端。"""
    for index, stage in enumerate(stages):
        if completed < stage["steps"]:
            return index, completed
        completed -= stage["steps"]
    if completed:
        raise ValueError("checkpoint 步数超过完整计划")
    return len(stages), 0


V4 = ROOT.parent / "a100_multiscale_v4"
BACKEND = ROOT.parent / "deepwave_backend"
AUX_PY = os.environ.get("AUX_PY", "/home1/jiangdx/.conda/envs/adfwi/bin/python")


def legacy_module(name):
    """只读载入已有 V4 离线方法，调用方在 AUX 环境中运行。"""
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(f"_v4_{name}", V4 / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aux_run(*args):
    """子进程仅接收文件路径，使用现有 SciPy 和 Matplotlib 环境。"""
    import subprocess
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / "logs" / "matplotlib"))
    subprocess.run([AUX_PY, "-B", str(ROOT / "aux_v4_dw.py"), *map(str, args)],
                   cwd=ROOT, env=env, check=True)


class PressureOperator:
    """ADFWI V4 压力接口到 Deepwave 的胶合，保留 Vp 叶张量供 Adam 使用。"""

    def __init__(self, models, vp, pulse, cells, device, *, trainable, spacing, dt):
        from types import SimpleNamespace
        if str(BACKEND) not in sys.path:
            sys.path.insert(0, str(BACKEND))
        from backend import DeepwaveAcousticBackend

        field = torch.as_tensor(vp, device=device).detach().clone().requires_grad_(trainable)
        self.model = SimpleNamespace(vp=field)
        self.rho = torch.as_tensor(models["rho"], device=device, dtype=field.dtype)
        self.sources = torch.as_tensor(np.stack((models["source_z"], models["source_x"]), axis=-1),
                                       device=device, dtype=torch.long)[:, None]
        receiver = torch.as_tensor(np.stack((models["receiver_z"], models["receiver_x"]), axis=-1),
                                   device=device, dtype=torch.long)
        self.receivers = receiver[None].expand(len(self.sources), -1, -1)
        self.source_rate = torch.as_tensor(pulse, device=device, dtype=field.dtype)[None, None]
        self.source_rate = self.source_rate.expand(len(self.sources), 1, -1)
        self.backend = DeepwaveAcousticBackend(spacing, dt, cells, pml_freq_hz=PML["frequency_hz"],
                                               max_vel_m_s=PML["reference_speed_m_s"])

    def forward(self, *, shot_index, checkpoint_segments):
        """输入原炮号，输出保留梯度的 [炮,时间,道] 压力 (Pa)。"""
        ids = torch.as_tensor(shot_index, device=self.model.vp.device, dtype=torch.long)
        return {"p": self.backend.pressure(
            self.model.vp, self.rho, self.source_rate.index_select(0, ids),
            self.sources.index_select(0, ids), self.receivers.index_select(0, ids),
            checkpoint_segments=checkpoint_segments or None,
        )}


def make_operator(models, vp, pulse, cells, device, *, trainable=False, spacing=DX, dt=DT):
    return PressureOperator(models, vp, pulse, cells, device, trainable=trainable, spacing=spacing, dt=dt)


def model_metrics(vp, models, spectrum=False, masks=None):
    """GPU 入口使用 NumPy 计算区域指标；波数谱沿用 AUX 环境的 V4 实现。"""
    if spectrum:
        return legacy_module("common").model_metrics(vp, models, spectrum=True, masks=masks)
    err = vp.astype(np.float64) - models["vp_true"]
    masks = regional_masks(models) if masks is None else masks
    return dict(regions={key: dict(rmse_m_s=rms(err[mask]), bias_m_s=float(err[mask].mean()),
                                   nodes=int(mask.sum()))
                         for key, mask in masks.items() if mask.any()})


def execution_files():
    return [CONFIG_PATH, *ROOT.glob("*.py"), *ROOT.glob("*.sh"), BACKEND / "backend.py",
            ROOT.parent / "workflow" / "_step_guard.py",
            *(V4 / name for name in ("common.py", "prepare_v4.py", "event_diagnostics.py", "compare_v4.py"))]


def validated_manifest(*, cuda_runtime=None):
    """逐字节确认同后端冻结文件、QC 和当前执行源码。"""
    path = FROZEN / "manifest.json"
    manifest, qc = read_json(path), read_json(FROZEN / "qc_report.json")
    fingerprint = sha(path)
    if (qc["passed"] is not True or qc["manifest_sha256"] != fingerprint
            or manifest["config"] != CONFIG or manifest["execution"] != file_hashes(execution_files())):
        raise ValueError("Deepwave 冻结数据、源码或 QC 清单不一致")
    for name, digest in manifest["artifacts"].items():
        if sha(FROZEN / name) != digest:
            raise ValueError(f"冻结输入字节 SHA256 不一致：{name}")
    if cuda_runtime is not None:
        for key in ("gpu", "total_bytes", "torch", "cuda", "deepwave", "tf32"):
            if manifest["runtime"][key] != cuda_runtime[key]:
                raise ValueError(f"当前 CUDA 环境的 {key} 与冻结验证不一致")
    return manifest, fingerprint, dict(CONFIG["backend"])


def init_dw_device():
    from importlib.metadata import version
    device, runtime = init_device()
    runtime["deepwave"] = version("deepwave")
    if runtime["deepwave"] != CONFIG["backend"]["deepwave_version"] or runtime["gpu"] != "NVIDIA A10":
        raise ValueError("本接入验证使用已验收的 Deepwave 0.1.0 和 NVIDIA A10")
    free, total = torch.cuda.mem_get_info()
    runtime["nonallocator_baseline_bytes"] = max(0, total - free - torch.cuda.memory_reserved())
    return device, runtime
