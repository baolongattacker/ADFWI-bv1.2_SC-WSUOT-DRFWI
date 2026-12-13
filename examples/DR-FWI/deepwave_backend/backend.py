"""V4 使用的二维变密度压力传播接口。"""

from pathlib import Path
from typing import Protocol

import deepwave
import torch
import torch.nn.functional as F


REPO = Path(__file__).resolve().parents[3]


class WavePropagatorBackend(Protocol):
    """输入 Vp (m/s)、rho (kg/m³) [z,x] 和逐炮压力率 (Pa/s) [shot,source,time]。

    炮检位置是模型内的整数 [z,x] 格索引，形状 [shot,point,2]。
    输出压力 (Pa) 为连续 [shot,time,receiver] 张量，保留 Vp 的梯度路径。
    """

    def pressure(self, vp, rho, source_rate, sources_zx, receivers_zx, *,
                 checkpoint_segments=None) -> torch.Tensor: ...


class DeepwaveAcousticBackend:
    """V4 无自由表面、固定密度的 Deepwave 声学传播。"""

    def __init__(self, spacing_m, dt_s, pml_width, *, pml_freq_hz,
                 max_vel_m_s=4800.0, storage_mode="device"):
        if pml_width < 1:
            raise ValueError("四面的 PML 均要求正厚度")
        if storage_mode not in ("device", "cpu"):
            raise ValueError("V4 校验仅支持 device 或 cpu 波场存储")
        self.spacing_m = spacing_m
        self.dt_s = dt_s
        self.pml_width = pml_width
        self.pml_freq_hz = pml_freq_hz
        self.max_vel_m_s = max_vel_m_s
        self.storage_mode = storage_mode
        self.run_info = None

    def pressure(self, vp, rho, source_rate, sources_zx, receivers_zx, *,
                 checkpoint_segments=None):
        """V4 压力率源转换为体积率源，返回 V4 采样时刻的压力 (Pa)。"""
        # 原生 Split-PML 每步注入 dt * source_rate。Deepwave 会再乘 dt*K。
        # K 取同一个当前模型的炮点值并保留计算图，确保压力率不随 Vp 改变。
        z, x = sources_zx.unbind(-1)
        bulk_at_source = rho[z, x] * vp[z, x].square()
        volume_rate = source_rate / bulk_at_source[..., None]
        # Deepwave 先采样后注入。额外推进一个零源步以取到同一末样点。
        out = self.propagate(
            vp, rho, F.pad(volume_rate, (0, 1)), sources_zx, receivers_zx,
            checkpoint_segments=checkpoint_segments,
        )
        return out.receiver_amplitudes_p[..., 1:].transpose(1, 2).contiguous()

    def propagate(self, vp, rho, volume_rate, sources_zx, receivers_zx, *,
                  checkpoint_segments=None):
        """以 Deepwave 原生的体积率 (1/s) 和压力采样时钟运行，返回具名结果。"""
        out = deepwave.acoustic(
            vp, rho, self.spacing_m, self.dt_s,
            sources={"volume_rate": (volume_rate, sources_zx)},
            receivers={"p": receivers_zx}, boundary=["pml"] * 4,
            pml_width=self.pml_width, pml_freq=self.pml_freq_hz,
            max_vel=self.max_vel_m_s, accuracy=4, backend="compiled",
            storage_mode=self.storage_mode, storage_compression=False,
            model_gradient_sampling_interval=1, location_interpolation="none",
            checkpoint_segments=checkpoint_segments,
        )
        self.run_info = out.info
        if out.info.step_ratio != 1:
            raise RuntimeError(f"内部子步为 {out.info.step_ratio}，超出本轮验证约定")
        if (torch.is_grad_enabled() and vp.requires_grad
                and out.info.model_gradient_stride != 1):
            raise RuntimeError(f"内部梯度步长为 {out.info.model_gradient_stride}")
        return out


class AdfwiSplitPmlBackend:
    """直接调用冻结的 Split-PML 核，复用 V4 的压力率、阻尼和公共接收线。"""

    def __init__(self, spacing_m, dt_s, pml_width, *, max_vel_m_s=4800.0):
        self.spacing_m = spacing_m
        self.dt_s = dt_s
        self.pml_width = pml_width
        self.max_vel_m_s = max_vel_m_s

    def pressure(self, vp, rho, source_rate, sources_zx, receivers_zx, *,
                 checkpoint_segments=None):
        """调用原生 Split-PML，返回压力 (Pa) [shot,time,receiver]。"""
        # 公共包入口会导入绘图库，核本身仅依赖 NumPy 和 PyTorch。
        from reference_sources import split_pml

        if sources_zx.shape[1] != 1 or not torch.equal(
                receivers_zx, receivers_zx[:1].expand_as(receivers_zx)):
            raise ValueError("V4 对照要求每炮一个源和共同的接收线")
        nz, nx = vp.shape
        src_z, src_x = sources_zx[:, 0].unbind(-1)
        rec_z, rec_x = receivers_zx[0].unbind(-1)
        spacing = self.spacing_m
        dz, dx = (spacing, spacing) if isinstance(spacing, (int, float)) else spacing
        cells = self.pml_width
        profiles = split_pml.split_pml_profiles(nx, nz, dx, dz, cells, self.max_vel_m_s)
        profiles = tuple(torch.as_tensor(p, device=vp.device, dtype=vp.dtype) for p in profiles)
        out = split_pml.forward_split_pml(
            nx, nz, dx, dz, self.dt_s, cells, src_x, src_z, source_rate[:, 0],
            rec_x, rec_z, profiles, vp, rho, checkpoint_segments=checkpoint_segments or 0,
            device=vp.device, dtype=vp.dtype, record_velocity=False,
        )
        return out["p"].contiguous()


def pressure_batches(backend, vp, rho, source_rate, sources_zx, receivers_zx, batch_size):
    """无梯度逐微批生成压力 (Pa)，最后一批保留实际炮数。"""
    if batch_size < 1:
        raise ValueError("微批炮数必须为正")
    parts = []
    with torch.no_grad():
        for start in range(0, len(sources_zx), batch_size):
            part = slice(start, start + batch_size)
            parts.append(backend.pressure(vp, rho, source_rate[part], sources_zx[part], receivers_zx[part]))
    return torch.cat(parts)


def observation_peak(observed):
    """按冻结 V4 规则返回逐道峰值 (Pa)，压力为 [shot,time,receiver]。"""
    peak = observed.abs().amax(dim=1, keepdim=True)
    return torch.where(peak > 0, peak, 1.0)


def peak_l2(predicted, observed, peak, dt_s):
    """复现 V4 峰值归一化平方和，未按每批炮数重新归一。"""
    return 0.5 * dt_s * ((predicted - observed) / peak).square().sum()


def training_loss(backend, vp, rho, source_rate, sources_zx, receivers_zx,
                  observed, direct, taper, batch_size, *, backward, checkpoint_segments=None):
    """归约完整炮集的 V4 L2。反传时 Vp 为叶张量，每批释放传播图。"""
    if batch_size < 1:
        raise ValueError("微批炮数必须为正")
    if backward:
        if not vp.is_leaf or not vp.requires_grad:
            raise ValueError("微批累积要求可求梯度的叶张量 Vp")
        vp.grad = None
    total = 0.0
    peak = observation_peak(observed)
    with torch.set_grad_enabled(backward):
        for start in range(0, len(sources_zx), batch_size):
            part = slice(start, start + batch_size)
            p = backend.pressure(
                vp, rho, source_rate[part], sources_zx[part], receivers_zx[part],
                checkpoint_segments=checkpoint_segments if backward else None,
            )
            loss = peak_l2((p - direct[part]) * taper, observed[part], peak[part], backend.dt_s)
            if backward:
                loss.backward()
            total += float(loss.detach())
    return total
