"""一阶变密度声学 CPML，使用整格压力、半格速度及吸收条带内的卷积记忆。"""

import math
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def cpml_profiles(nx, nz, dx, dz, dt, nabc, vmax):
    """输入节点数、间距 m、步长 s 和参考速度 m/s，返回四组条带递推系数 (a,b)。"""
    if nabc < 3 or min(nx, nz) < 2 or not all(math.isfinite(v) and v > 0 for v in (dx, dz, dt, vmax)):
        raise ValueError("CPML 要求至少三格吸收层、两个物理节点和有限正值的网格及参考速度")

    def profile(nodes, spacing, stagger, guard):
        # 外侧差分保护点不更新；整格和半格各自按实际位置量到物理边缘的距离。
        count = nodes + 2 * nabc - int(stagger > 0.)
        x = np.arange(guard, count - guard, dtype=np.float64) - nabc + stagger
        distance = np.maximum(np.maximum(-x, x - (nodes - 1)), 0.)
        s = distance[distance > 0.] / nabc
        d = (-3. * vmax * math.log(1.e-6) / (2. * nabc * spacing)) * s**2
        alpha = math.pi * 6. * (1. - s)
        # 首版 κ=1。内部不分配记忆，也不通过零阻尼点计算系数。
        rate = d + alpha
        a = d / rate * np.expm1(-rate * dt)
        b = np.exp(-rate * dt)
        return np.stack((a, b))

    return (profile(nx, dx, 0., 2), profile(nz, dz, 0., 2),
            profile(nx, dx, .5, 1), profile(nz, dz, .5, 1))


@torch.jit.script
def _correct(derivative: torch.Tensor, memory: torch.Tensor, coeff: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """在导数最后一维的两个吸收条带更新记忆，返回修正导数和新的条带状态。"""
    width = memory.size(-1) // 2
    left, right = derivative[..., :width], derivative[..., -width:]
    memory = coeff[1] * memory + coeff[0] * torch.cat((left, right), dim=-1)
    corrected = torch.cat((left + memory[..., :width], derivative[..., width:-width],
                           right + memory[..., width:]), dim=-1)
    return corrected, memory


@torch.jit.script
def _step_cpml(
    nz: int, nx: int, nabc: int, dt: float,
    src_x: torch.Tensor, src_z: torch.Tensor, pulse: torch.Tensor,
    rcv_x: torch.Tensor, rcv_z: torch.Tensor,
    coeff_px: torch.Tensor, coeff_pz: torch.Tensor, coeff_u: torch.Tensor, coeff_w: torch.Tensor,
    scale_px: torch.Tensor, scale_pz: torch.Tensor, scale_u: torch.Tensor, scale_w: torch.Tensor,
    p: torch.Tensor, u: torch.Tensor, w: torch.Tensor,
    mem_px: torch.Tensor, mem_pz: torch.Tensor, mem_u: torch.Tensor, mem_w: torch.Tensor,
    record_velocity: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """推进一段离散子波，返回完整末态、[炮,时间,道] 记录和物理域累计波场平方。"""
    p, u, w = p.clone(), u.clone(), w.clone()
    ns, nt, nr = p.size(0), pulse.size(-1), rcv_x.numel()
    src_idx = torch.arange(ns, device=p.device)
    rcv_p = p.new_zeros((ns, nt, nr))
    rcv_u = p.new_zeros((ns, nt, nr)) if record_velocity else p.new_empty((0,))
    rcv_w = p.new_zeros((ns, nt, nr)) if record_velocity else p.new_empty((0,))
    ep, eu, ew = p.new_zeros((nz, nx)), p.new_zeros((nz, nx)), p.new_zeros((nz, nx))

    for it in range(nt):
        # 速度散度落在压力整格；z 条带沿转置后的最后一维存储。
        div_x = (1.125 * (u[:, 2:-2, 2:-1] - u[:, 2:-2, 1:-2])
                 - (u[:, 2:-2, 3:] - u[:, 2:-2, :-3]) / 24.)
        div_z = (1.125 * (w[:, 2:-1, 2:-2] - w[:, 1:-2, 2:-2])
                 - (w[:, 3:, 2:-2] - w[:, :-3, 2:-2]) / 24.)
        div_x, mem_px = _correct(div_x, mem_px, coeff_px)
        div_z_t, mem_pz = _correct(div_z.transpose(-1, -2), mem_pz, coeff_pz)
        p[:, 2:-2, 2:-2] = p[:, 2:-2, 2:-2] - scale_px * div_x - scale_pz * div_z_t.transpose(-1, -2)

        # 压力源的物理幅值和注入时刻保持与现有声学传播器一致。
        if src_z.dim() == 1:
            injection = dt * (pulse[it] if pulse.dim() == 1 else pulse[:, it])
            p[src_idx, src_z, src_x] = p[src_idx, src_z, src_x] + injection
        else:
            for shot in range(ns):
                injection = dt * (pulse[shot, it] if pulse.dim() == 2 else pulse[shot, :, it])
                p[shot, src_z[shot], src_x[shot]] = p[shot, src_z[shot], src_x[shot]] + injection

        # 压力梯度在速度半格；角点分别使用两个方向的修正系数。
        grad_x = (1.125 * (p[:, 1:-1, 2:-1] - p[:, 1:-1, 1:-2])
                  - (p[:, 1:-1, 3:] - p[:, 1:-1, :-3]) / 24.)
        grad_z = (1.125 * (p[:, 2:-1, 1:-1] - p[:, 1:-2, 1:-1])
                  - (p[:, 3:, 1:-1] - p[:, :-3, 1:-1]) / 24.)
        grad_x, mem_u = _correct(grad_x, mem_u, coeff_u)
        grad_z_t, mem_w = _correct(grad_z.transpose(-1, -2), mem_w, coeff_w)
        u[:, 1:-1, 1:-1] = u[:, 1:-1, 1:-1] - scale_u * grad_x
        w[:, 1:-1, 1:-1] = w[:, 1:-1, 1:-1] - scale_w * grad_z_t.transpose(-1, -2)

        rcv_p[:, it, :] = p[:, rcv_z, rcv_x]
        ep += p[:, nabc:nabc+nz, nabc:nabc+nx].detach().square().sum(dim=0)
        if record_velocity:
            rcv_u[:, it, :] = u[:, rcv_z, rcv_x]
            rcv_w[:, it, :] = w[:, rcv_z, rcv_x]
            eu += u[:, nabc:nabc+nz, nabc:nabc+nx].detach().square().sum(dim=0)
            ew += w[:, nabc:nabc+nz, nabc:nabc+nx].detach().square().sum(dim=0)
    return p, u, w, mem_px, mem_pz, mem_u, mem_w, rcv_p, rcv_u, rcv_w, ep, eu, ew


def forward_cpml(nx, nz, dx, dz, dt, nabc, src_x, src_z, pulse, rcv_x, rcv_z, profiles,
                 vp, rho, *, checkpoint_segments, device, dtype, record_velocity):
    """以 SI 模型和吸收系数生成炮集；分段时携带全部交错波场及卷积记忆。"""
    def pad(model):
        field = model.to(device=device, dtype=dtype)[None, None]
        return torch.nn.functional.pad(field, (nabc, nabc, nabc, nabc), mode="replicate")[0, 0]

    velocity, density = pad(vp), pad(rho)
    bulk = (density * velocity.square())[2:-2, 2:-2]
    scales = ((dt/dx)*bulk, (dt/dz)*bulk, (dt/dx)/density[1:-1, 1:-2], (dt/dz)/density[1:-2, 1:-1])
    ns = len(src_x)
    height, width = density.shape
    state = (density.new_zeros((ns, height, width)), density.new_zeros((ns, height, width-1)),
             density.new_zeros((ns, height-1, width)),
             density.new_zeros((ns, height-4, 2*(nabc-2))), density.new_zeros((ns, width-4, 2*(nabc-2))),
             density.new_zeros((ns, height-2, 2*(nabc-1))), density.new_zeros((ns, width-2, 2*(nabc-1))))
    source_receiver = (src_x+nabc, src_z+nabc, rcv_x+nabc, rcv_z+nabc)
    chunks = torch.chunk(pulse, checkpoint_segments, dim=-1) if checkpoint_segments > 0 else (pulse,)
    recompute = checkpoint_segments > 0 and torch.is_grad_enabled() and (
        vp.requires_grad or rho.requires_grad or pulse.requires_grad)
    records: List[torch.Tensor] = []
    records_u: List[torch.Tensor] = []
    records_w: List[torch.Tensor] = []
    ep, eu, ew = density.new_zeros((nz, nx)), density.new_zeros((nz, nx)), density.new_zeros((nz, nx))
    for chunk in chunks:
        args = (nz, nx, nabc, dt, *source_receiver[:2], chunk, *source_receiver[2:], *profiles, *scales,
                *state, record_velocity)
        out = checkpoint(_step_cpml, *args, use_reentrant=True) if recompute else _step_cpml(*args)
        state = out[:7]
        records.append(out[7])
        ep = ep + out[10].detach()
        if record_velocity:
            records_u.append(out[8])
            records_w.append(out[9])
            eu, ew = eu + out[11].detach(), ew + out[12].detach()
    return {"p": torch.cat(records, dim=1), "u": torch.cat(records_u, dim=1) if record_velocity else density.new_empty((0,)),
            "w": torch.cat(records_w, dim=1) if record_velocity else density.new_empty((0,)),
            "forward_wavefield_p": ep, "forward_wavefield_u": eu, "forward_wavefield_w": ew}
