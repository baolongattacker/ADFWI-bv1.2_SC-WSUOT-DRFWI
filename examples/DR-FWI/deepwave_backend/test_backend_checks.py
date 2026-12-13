"""DW-S3 数值门禁，可用标准库 unittest 或 verify_and_bench.py 运行。"""

from dataclasses import dataclass
import math
import os
import unittest

import torch
import torch.nn.functional as F

from backend import (
    AdfwiSplitPmlBackend, DeepwaveAcousticBackend, observation_peak, peak_l2,
    training_loss,
)

DT = 0.001
DX = 12.5
F0 = 10.0
SEED = 1234


@dataclass
class SmallCase:
    """缩小的二维 [z,x] 模型、波形与 0.25 s 的末端余弦窗。"""

    vp: torch.Tensor
    true: torch.Tensor
    rho: torch.Tensor
    water: torch.Tensor
    source_rate: torch.Tensor
    sources: torch.Tensor
    receivers: torch.Tensor
    taper: torch.Tensor


def record_taper(nt, dt, duration, *, device, dtype):
    """按距记录末端的时间 (s) 实现冻结 V4 的余弦渐灭窗。"""
    remaining = torch.arange(nt - 1, -1, -1, device=device, dtype=torch.float64) * dt
    return (0.5 * (1 - torch.cos(torch.pi * (remaining / duration).clamp(0, 1)))).to(dtype)[None, :, None]


def small_case(device, dtype, *, shots=6, nt=400):
    """构造固定密度背景、两层沉积、六个单源炮和公共接收线。"""
    z = torch.arange(64, device=device)[:, None]
    x = torch.arange(96, device=device)[None, :]
    water = (z < 13).expand(64, 96)
    vp = torch.where(water, 1500.0, torch.where(z < 31, 2090.0, 2460.0))
    vp = vp.expand(64, 96).to(dtype).contiguous()
    rho = torch.where(water, 1000.0, torch.where(z < 31, 1810.0, 2190.0)).to(dtype)
    anomaly = 190.0 * torch.exp(-((z - 23.0) / 6.0).square() - ((x - 43.0) / 19.0).square())
    true = vp + anomaly.to(dtype).masked_fill(water, 0)
    sx = torch.arange(19, 79, 10, device=device)[:shots]
    rx = torch.arange(13, 84, 7, device=device)
    sources = torch.stack((torch.full_like(sx, 5), sx), dim=-1)[:, None]
    receivers = torch.stack((torch.full_like(rx, 5), rx), dim=-1)[None].expand(shots, -1, -1)
    t = torch.arange(nt, device=device, dtype=dtype) * DT
    phase = (torch.pi * 16.0 * (t - 0.078)).square()
    rate = (1 - 2 * phase) * torch.exp(-phase)
    rate = rate[None, None].expand(shots, 1, -1)
    return SmallCase(vp, true, rho, water, rate, sources, receivers,
                     record_taper(nt, DT, 0.25, device=device, dtype=dtype))


def relative_error(candidate, reference):
    """返回同形数组或标量的相对 L2，零参考显式报错。"""
    a, b = torch.as_tensor(candidate).double(), torch.as_tensor(reference).double()
    denom = float(torch.linalg.vector_norm(b))
    if not math.isfinite(denom) or denom == 0:
        raise ValueError("相对误差参考范数为零或非有限")
    return float(torch.linalg.vector_norm(a - b)) / denom


def derivative_check(objective, center, steps, *, mask=None):
    """比较伴随与中心差分。扰动 RMS 设为 1 m/s，steps 为无量纲倍数。"""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    noise = torch.randn(center.shape, generator=generator, dtype=torch.float64)
    noise = F.avg_pool2d(noise[None, None], 7, stride=1, padding=3)[0, 0]
    direction = noise.to(center)
    if mask is not None:
        direction = direction.masked_fill(mask, 0.0)
    direction = direction / direction.square().mean().sqrt()
    vp = center.detach().clone().requires_grad_()
    loss = objective(vp)
    grad, = torch.autograd.grad(loss, vp)
    adjoint = float((grad.double() * direction.double()).sum())
    if not math.isfinite(adjoint) or adjoint == 0 or not torch.isfinite(grad).all():
        raise ValueError("方向导数为零或存在非有限梯度")
    results = []
    with torch.no_grad():
        for step in steps:
            plus, minus = objective(center + step * direction), objective(center - step * direction)
            fd = (float(plus) - float(minus)) / (2 * step)
            results.append(dict(step=step, finite_difference=fd,
                                relative_error=abs(fd - adjoint) / abs(adjoint)))
    return dict(loss=float(loss.detach()), adjoint=adjoint, gradient_l2=float(grad.norm()),
                samples=results, best_relative_error=min(item["relative_error"] for item in results))


def impulse_alignment(device):
    """同点单位压力率脉冲核验 K、压力符号和时间索引。"""
    dtype = torch.float64
    vp = torch.full((32, 46), 1500., device=device, dtype=dtype)
    rho = torch.full_like(vp, 1000.)
    loc = torch.tensor([[[8, 12]]], device=device)
    rate = vp.new_zeros((1, 1, 12))
    rate[..., 0] = 1
    backend = DeepwaveAcousticBackend(DX, DT, 20, pml_freq_hz=F0)
    split = AdfwiSplitPmlBackend(DX, DT, 20)
    adfwi = split.pressure(vp, rho, rate, loc, loc)
    raw = backend.propagate(vp, rho, rate, loc, loc).receiver_amplitudes_p
    aligned = backend.pressure(vp, rho, rate, loc, loc)
    ratio = float(raw[0, 0, 1] / adfwi[0, 0, 0])
    expected = 1000. * 1500. ** 2
    result = dict(adfwi_first_pa=float(adfwi[0, 0, 0]), deepwave_raw_first_pa=float(raw[0, 0, 0]),
                  deepwave_raw_second_pa=float(raw[0, 0, 1]), raw_to_adfwi_ratio=ratio,
                  bulk_pa=expected, source_sample_lag_s=DT, aligned_relative_l2=relative_error(aligned, adfwi))
    result["passed"] = (result["deepwave_raw_first_pa"] == 0.0 and result["adfwi_first_pa"] > 0
                        and abs(ratio / expected - 1) < 1e-12 and result["aligned_relative_l2"] < 1e-12)
    return result


def run_checks(device):
    """在指定 CPU/CUDA 上执行压力、方向导数、checkpoint、微批和水层保护检查。"""
    backend = DeepwaveAcousticBackend(DX, DT, 20, pml_freq_hz=F0)
    derivatives = {}
    for dtype, steps, limit in (
            (torch.float64, (0.2, 0.05, 0.01, 0.002), 1e-5),
            (torch.float32, (2.0, 1.0, 0.5, 0.25), 1e-3)):
        case = small_case(device, dtype)
        args = case.rho, case.source_rate, case.sources, case.receivers
        water_vp = torch.full_like(case.vp, 1500.)
        direct = backend.pressure(water_vp, torch.full_like(case.rho, 1000.), *args[1:])
        observed = (backend.pressure(case.true, *args) - direct) * case.taper
        peak = observation_peak(observed)

        def objective(vp):
            return peak_l2((backend.pressure(vp, *args) - direct) * case.taper, observed, peak, DT)

        sanity = derivative_check(objective, case.vp, steps)
        sanity.update(limit=limit, passed=sanity["best_relative_error"] < limit)
        derivatives[str(dtype)] = sanity

    vp = case.vp.detach().clone().requires_grad_()
    p = backend.pressure(vp, *args)
    loss = peak_l2((p - direct) * case.taper, observed, peak, DT)
    gradient, = torch.autograd.grad(loss, vp)
    info = backend.run_info
    checked = backend.pressure(vp, *args, checkpoint_segments=4)
    checkpoint_loss = peak_l2((checked - direct) * case.taper, observed, peak, DT)
    # Deepwave 0.1.0 的 reentrant checkpoint 要求标准 backward()。
    checkpoint_loss.backward()
    checkpoint_grad = vp.grad.detach().clone()
    microbatch_loss = training_loss(backend, vp, *args, observed, direct, case.taper,
                                    4, backward=True)
    checkpoint = dict(pressure=relative_error(checked.detach(), p.detach()),
                      loss=relative_error(checkpoint_loss.detach(), loss.detach()),
                      gradient=relative_error(checkpoint_grad, gradient))
    microbatch = dict(loss=abs(microbatch_loss - float(loss.detach())) / abs(float(loss.detach())),
                      gradient=relative_error(vp.grad, gradient))
    # 用实际 Adam 更新检查水层；水层选择与冻结 V4 一致。
    raw_water_l2 = float(vp.grad[case.water].norm())
    vp.grad.masked_fill_(case.water, 0.0)
    adam = torch.optim.Adam([vp], lr=1.0, betas=(0.9, 0.95))
    adam.step()
    water_update = float((vp.detach() - case.vp)[case.water].abs().max())
    shape_ok = tuple(p.shape) == (6, 400, 11) and p.is_contiguous()
    impulse = impulse_alignment(device)
    result = dict(device=str(device), derivatives=derivatives,
                  checkpoint_segments_4=checkpoint, microbatch_6_vs_4_plus_2=microbatch,
                  pressure_shape=list(p.shape), contiguous=p.is_contiguous(),
                  raw_water_gradient_l2=raw_water_l2, masked_adam_water_update_m_s=water_update,
                  step_ratio=info.step_ratio, model_gradient_stride=info.model_gradient_stride,
                  internal_dt_s=info.internal_dt, backend=info.backend, impulse=impulse)
    result["passed"] = (all(row["passed"] for row in derivatives.values()) and impulse["passed"]
                        and max(checkpoint.values()) < 1e-5 and max(microbatch.values()) < 1e-5
                        and shape_ok and water_update == 0.0 and info.model_gradient_stride == 1)
    return result


class BackendChecks(unittest.TestCase):
    def test_acoustic_gradient_and_pressure(self):
        device = os.environ.get("DW_TEST_DEVICE", "cpu")
        result = run_checks(device)
        self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()
