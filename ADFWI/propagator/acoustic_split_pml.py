"""无自由表面的声学方向分裂 PML，复用原生四阶交错网格与压力源约定。"""

import math
from typing import Tuple

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def split_pml_profiles(nx, nz, dx, dz, nabc, vmax):
    """输入网格尺寸、间距 m 和参考速度 m/s，返回整格与半格方向阻尼 s⁻¹。"""
    if nabc < 2 or min(dx, dz, vmax) <= 0 or not all(map(math.isfinite, (dx, dz, vmax))):
        raise ValueError("split_pml 要求至少两层吸收格及有限正值的间距和参考速度")

    def profile(nodes, spacing, stagger):
        # 压力节点到两侧物理边缘的距离，速度采样在对应方向的半格。
        count = nodes + 2 * nabc - int(stagger > 0.)
        position = np.arange(count, dtype=np.float64) - nabc + stagger
        distance = np.maximum(np.maximum(-position, position - (nodes - 1)), 0.) * spacing
        length = nabc * spacing
        peak = -3. * vmax * math.log(1.e-6) / (2. * length)
        return peak * (distance / length) ** 2

    return profile(nx, dx, 0.), profile(nz, dz, 0.), profile(nx, dx, .5), profile(nz, dz, .5)


@torch.jit.script
def step_split_pml(
    nz: int, nx: int, nabc: int, dt: float,
    src_x: torch.Tensor, src_z: torch.Tensor, src_v: torch.Tensor,
    rcv_x: torch.Tensor, rcv_z: torch.Tensor,
    decay_px: torch.Tensor, decay_pz: torch.Tensor, decay_u: torch.Tensor, decay_w: torch.Tensor,
    scale_px: torch.Tensor, scale_pz: torch.Tensor, scale_u: torch.Tensor, scale_w: torch.Tensor,
    px: torch.Tensor, pz: torch.Tensor, u: torch.Tensor, w: torch.Tensor,
    record_velocity: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """推进一段子波，输入交错场和中心阻尼系数，输出末态、炮集及物理区能量。"""
    px, pz, u, w = px.clone(), pz.clone(), u.clone(), w.clone()
    ns, nt, nr = px.size(0), src_v.size(-1), rcv_x.numel()
    src_idx = torch.arange(ns, device=px.device)
    rcv_p = px.new_zeros((ns, nt, nr))
    rcv_u = px.new_zeros((ns, nt, nr)) if record_velocity else px.new_empty((0,))
    rcv_w = px.new_zeros((ns, nt, nr)) if record_velocity else px.new_empty((0,))
    energy_p, energy_u, energy_w = px.new_zeros((nz, nx)), px.new_zeros((nz, nx)), px.new_zeros((nz, nx))

    for it in range(nt):
        # x/z 方向的速度散度分别更新 px/pz。顶底阻尼不直接衰减水平速度 u。
        div_x = (1.125 * (u[:, 2:-2, 2:-1] - u[:, 2:-2, 1:-2])
                 - (u[:, 2:-2, 3:] - u[:, 2:-2, :-3]) / 24.)
        div_z = (1.125 * (w[:, 2:-1, 2:-2] - w[:, 1:-2, 2:-2])
                 - (w[:, 3:, 2:-2] - w[:, :-3, 2:-2]) / 24.)
        px[:, 2:-2, 2:-2] = decay_px * px[:, 2:-2, 2:-2] - scale_px * div_x
        pz[:, 2:-2, 2:-2] = decay_pz * pz[:, 2:-2, 2:-2] - scale_pz * div_z

        # 炮点处阻尼为零；两分量各注入一半，合压力源仍为 dt * src_v。
        if src_z.dim() == 1:
            injection = .5 * dt * (src_v[it] if src_v.dim() == 1 else src_v[:, it])
            px[src_idx, src_z, src_x] = px[src_idx, src_z, src_x] + injection
            pz[src_idx, src_z, src_x] = pz[src_idx, src_z, src_x] + injection
        else:
            for shot in range(ns):
                injection = .5 * dt * (src_v[shot, it] if src_v.dim() == 2 else src_v[shot, :, it])
                px[shot, src_z[shot], src_x[shot]] = px[shot, src_z[shot], src_x[shot]] + injection
                pz[shot, src_z[shot], src_x[shot]] = pz[shot, src_z[shot], src_x[shot]] + injection

        pressure = px + pz
        grad_x = (1.125 * (pressure[:, 1:-1, 2:-1] - pressure[:, 1:-1, 1:-2])
                  - (pressure[:, 1:-1, 3:] - pressure[:, 1:-1, :-3]) / 24.)
        grad_z = (1.125 * (pressure[:, 2:-1, 1:-1] - pressure[:, 1:-2, 1:-1])
                  - (pressure[:, 3:, 1:-1] - pressure[:, :-3, 1:-1]) / 24.)
        u[:, 1:-1, 1:-1] = decay_u * u[:, 1:-1, 1:-1] - scale_u * grad_x
        w[:, 1:-1, 1:-1] = decay_w * w[:, 1:-1, 1:-1] - scale_w * grad_z

        rcv_p[:, it, :] = pressure[:, rcv_z, rcv_x]
        energy_p += pressure[:, nabc:nabc+nz, nabc:nabc+nx].detach().square().sum(dim=0)
        if record_velocity:
            rcv_u[:, it, :] = u[:, rcv_z, rcv_x]
            rcv_w[:, it, :] = w[:, rcv_z, rcv_x]
            energy_u += u[:, nabc:nabc+nz, nabc:nabc+nx].detach().square().sum(dim=0)
            energy_w += w[:, nabc:nabc+nz, nabc:nabc+nx].detach().square().sum(dim=0)
    return px, pz, u, w, rcv_p, rcv_u, rcv_w, energy_p, energy_u, energy_w


def forward_split_pml(nx, nz, dx, dz, dt, nabc, src_x, src_z, src_v, rcv_x, rcv_z, profiles,
                      vp, rho, *, checkpoint_segments, device, dtype, record_velocity):
    """从 Vp m/s、密度 kg/m³、阻尼 s⁻¹ 生成与原生传播器同口径的炮集。"""
    def pad(model):
        tensor = model.to(device=device, dtype=dtype)[None, None]
        return torch.nn.functional.pad(tensor, (nabc, nabc, nabc, nabc), mode="replicate")[0, 0]

    velocity, density = pad(vp), pad(rho)
    bulk = (density * velocity.square())[2:-2, 2:-2]
    # 时间中心格式。方向阻尼在相应的压力整格和速度半格上独立计算。
    sigma_px, sigma_pz, sigma_u, sigma_w = profiles
    half_px = .5 * dt * sigma_px[None, 2:-2]
    half_pz = .5 * dt * sigma_pz[2:-2, None]
    half_u = .5 * dt * sigma_u[None, 1:-1]
    half_w = .5 * dt * sigma_w[1:-1, None]
    decay_px, decay_pz = (1.-half_px)/(1.+half_px), (1.-half_pz)/(1.+half_pz)
    decay_u, decay_w = (1.-half_u)/(1.+half_u), (1.-half_w)/(1.+half_w)
    scale_px, scale_pz = (dt/dx)*bulk/(1.+half_px), (dt/dz)*bulk/(1.+half_pz)
    scale_u = (dt/dx) / (density[1:-1, 1:-2] * (1.+half_u))
    scale_w = (dt/dz) / (density[1:-2, 1:-1] * (1.+half_w))
    offsets = (src_x+nabc, src_z+nabc, rcv_x+nabc, rcv_z+nabc)
    ns, nt, nr = len(src_x), src_v.shape[-1], len(rcv_x)
    height, width = density.shape
    px, pz = density.new_zeros((ns, height, width)), density.new_zeros((ns, height, width))
    u, w = density.new_zeros((ns, height, width-1)), density.new_zeros((ns, height-1, width))
    rcv_p = density.new_zeros((ns, nt, nr))
    rcv_u = density.new_zeros((ns, nt, nr)) if record_velocity else density.new_empty((0,))
    rcv_w = density.new_zeros((ns, nt, nr)) if record_velocity else density.new_empty((0,))
    energy_p, energy_u, energy_w = density.new_zeros((nz, nx)), density.new_zeros((nz, nx)), density.new_zeros((nz, nx))
    chunks = torch.chunk(src_v, checkpoint_segments, dim=-1) if checkpoint_segments > 0 else (src_v,)
    cursor = 0
    for chunk in chunks:
        args = (nz, nx, nabc, dt, offsets[0], offsets[1], chunk, offsets[2], offsets[3],
                decay_px, decay_pz, decay_u, decay_w, scale_px, scale_pz, scale_u, scale_w,
                px, pz, u, w, record_velocity)
        if checkpoint_segments > 0 and torch.is_grad_enabled() and (vp.requires_grad or rho.requires_grad or src_v.requires_grad):
            fields = checkpoint(step_split_pml, *args, use_reentrant=True)
        else:
            fields = step_split_pml(*args)
        px, pz, u, w, chunk_p, chunk_u, chunk_w, chunk_ep, chunk_eu, chunk_ew = fields
        end = cursor + chunk.shape[-1]
        rcv_p[:, cursor:end] = chunk_p
        if record_velocity:
            rcv_u[:, cursor:end] = chunk_u
            rcv_w[:, cursor:end] = chunk_w
        energy_p = energy_p + chunk_ep.detach()
        energy_u = energy_u + chunk_eu.detach()
        energy_w = energy_w + chunk_ew.detach()
        cursor = end
    return {"p": rcv_p, "u": rcv_u, "w": rcv_w, "forward_wavefield_p": energy_p,
            "forward_wavefield_u": energy_u, "forward_wavefield_w": energy_w}
