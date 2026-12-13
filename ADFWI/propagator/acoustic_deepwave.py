"""Deepwave 0.1.0 变密度声学交错网格后端与显存补丁。

严格对齐 ADFWI 原生变密度压力-速度交错网格约定：
1. 坐标与间距：模型张量 [nz, nx] 对应 Deepwave 2D (y, x)，网格间距传入 (dz, dx)。
2. 震源换算：ADFWI 为压力率源 a（每步注入 dt * a），Deepwave 为体积率源 s
   （每步注入 dt * K * s，K = rho * vp^2）；在自动微分计算图内执行 s = a / K，
   确保炮点位于非冻结介质时 vp 与 rho 的梯度严格不含伪体积模量项。
3. 时间采样对齐：Deepwave 在同索引先记录后注入、先更新速度后更新压力。
   - 仅记录压力（record_velocity=False）：末尾补 1 格零源（nt + 1 步），取 p[..., 1:nt+1]。
   - 同时记录质点速度（record_velocity=True）：末尾补 2 格零源（nt + 2 步），
     取 p[..., 1:nt+1]、u = vx[..., 2:nt+2]、w = vy[..., 2:nt+2]。
4. 自由表面：ADFWI free_surface=True 与 Deepwave boundary=["free","pml","pml","pml"]
   均将内点 z=0 置为零压自由面；强制校验源与接收器不得位于 z=0。
5. 显存补丁：自动安装 Deepwave 0.1.0 checkpointing.run_segments 冗余 CPML 元数据
   引用补丁（同时覆盖 checkpoint_segments=k 与显式 run_segments 两条路径），源码不匹配
   时显式报错，绝不静默泄漏。
"""

import gc
from hashlib import sha256
from importlib.metadata import version as package_version
import inspect
import math
import numbers
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

DEEPWAVE_010_CHECKPOINT_SOURCE_SHA256 = (
    "85abf1b3781ec752f4e1ff739927f234d73c90b789165f25d6b7f3f5238f175e"
)
DEEPWAVE_010_ENGINE_SOURCE_SHA256 = (
    "9b1d30fc1e7ab48c0d29f1e89b11d9debd476f683ae3e4cc4b61e7ba116fac52"
)
DEEPWAVE_010_ACOUSTIC_SOURCE_SHA256 = (
    "9972e67fb12d7a06a24aba4c59d8c1b1832e14d27ca71cdb9533c5fd8a46ccbc"
)

_PATCH_OLD_LINE = "seg_fingerprint[0] = out.auxiliary_state"
_PATCH_NEW_LINE = "seg_fingerprint[0] = dataclasses.replace(out.auxiliary_state, _tensors={})"
_PATCH_ATTR = "_adfwi_cpml_metadata_patched"
_PATCH_STATUS: Optional[Dict[str, Any]] = None
_FS_ADJ_PATCH_ATTR = "_adfwi_free_surface_final_fold_patched"
_FS_ADJ_PATCH_STATUS: Optional[Dict[str, Any]] = None


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _validate_positive_float(name: str, value: Any) -> float:
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} 必须为有限正数，当前为 {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} 必须为有限正数，当前为 {value!r}")
    return out


def _validate_positive_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} 必须为不小于 {minimum} 的整数，当前为 {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} 必须为不小于 {minimum} 的整数，当前为 {value!r}")
    return out


def resolve_deepwave_bounds(
    vp_bound: Optional[Sequence[Optional[float]]],
    source_f0: Optional[float],
    *,
    max_vel: Optional[float] = None,
    pml_freq: Optional[float] = None,
) -> Tuple[float, float]:
    """显式锁定 Deepwave 的 max_vel (m/s) 与 pml_freq (Hz)，禁止回退自动推断。"""
    resolved_max_vel = max_vel
    if resolved_max_vel is None and vp_bound is not None and len(vp_bound) >= 2:
        resolved_max_vel = vp_bound[1]
    if resolved_max_vel is None:
        raise ValueError(
            "Deepwave 后端要求显式锁定 max_vel：请提供 model.vp_bound 上界或显式传入 max_vel，"
            "禁止回退给 Deepwave 自动推断。"
        )
    max_vel_val = _validate_positive_float("max_vel", resolved_max_vel)

    resolved_pml_freq = pml_freq if pml_freq is not None else source_f0
    if resolved_pml_freq is None:
        raise ValueError(
            "Deepwave 后端要求显式锁定 pml_freq：请提供正的 survey.source.f0 或显式传入 pml_freq，"
            "禁止回退给 Deepwave 自动推断。"
        )
    pml_freq_val = _validate_positive_float("pml_freq", resolved_pml_freq)
    return max_vel_val, pml_freq_val


def install_deepwave_checkpoint_memory_patch(*, strict: bool = True) -> Dict[str, Any]:
    """幂等安装 Deepwave 0.1.0 checkpointing.run_segments 冗余 CPML 缓冲清理补丁。

    同时覆盖 `deepwave.acoustic(..., checkpoint_segments=k)`（通过
    `_engine.delegate_checkpoint_segments` 动态导入 `checkpointing.run_segments`）
    与直接调用 `deepwave.checkpointing.run_segments(...)` 两条路径。
    """
    global _PATCH_STATUS
    from deepwave import checkpointing

    current_fn = checkpointing.run_segments
    if getattr(current_fn, _PATCH_ATTR, False):
        if _PATCH_STATUS is None:
            _PATCH_STATUS = {
                "patched": True,
                "status": "already_patched",
                "deepwave_version": package_version("deepwave"),
            }
        # 同步修补可能随后才导入的 wavefields 内部别名
        wavefields_mod = sys.modules.get("deepwave.wavefields")
        if wavefields_mod is not None and hasattr(wavefields_mod, "_run_segments"):
            wavefields_mod._run_segments = current_fn
        return dict(_PATCH_STATUS)

    dw_ver = package_version("deepwave")
    source_file = inspect.getsourcefile(current_fn)
    if source_file is None:
        raise RuntimeError("无法定位 deepwave.checkpointing.run_segments 源文件，拒绝静默继续")
    source_path = Path(source_file)
    file_sha = sha256(source_path.read_bytes()).hexdigest()
    source = inspect.getsource(current_fn)
    count = source.count(_PATCH_OLD_LINE)

    if dw_ver == "0.1.0":
        if file_sha != DEEPWAVE_010_CHECKPOINT_SOURCE_SHA256:
            raise RuntimeError(
                f"Deepwave 0.1.0 checkpointing.py SHA256 不匹配（实测 {file_sha}，"
                f"预期 {DEEPWAVE_010_CHECKPOINT_SOURCE_SHA256}），需要重新核验显存补丁。"
            )
        if count != 1:
            raise RuntimeError(
                f"Deepwave 0.1.0 run_segments 补丁锚点数量异常（count={count}），拒绝静默泄漏。"
            )
    else:
        if count == 0:
            _PATCH_STATUS = {
                "patched": False,
                "status": "not_needed_upstream",
                "deepwave_version": dw_ver,
                "source_sha256": file_sha,
            }
            return dict(_PATCH_STATUS)
        if strict:
            raise RuntimeError(
                f"在未认证的 Deepwave {dw_ver} 中检测到疑似 CPML 分段元数据泄漏锚点，"
                "请先人工核验 checkpointing.py 后再启用。"
            )

    namespace = dict(vars(checkpointing))
    patched_code = "from __future__ import annotations\n" + source.replace(
        _PATCH_OLD_LINE, _PATCH_NEW_LINE, 1
    )
    exec(compile(patched_code, str(source_path), "exec"), namespace)
    patched_fn = namespace["run_segments"]
    setattr(patched_fn, _PATCH_ATTR, True)
    checkpointing.run_segments = patched_fn

    wavefields_mod = sys.modules.get("deepwave.wavefields")
    if wavefields_mod is not None and hasattr(wavefields_mod, "_run_segments"):
        wavefields_mod._run_segments = patched_fn

    _PATCH_STATUS = {
        "patched": True,
        "status": "patched_010",
        "deepwave_version": dw_ver,
        "source_sha256": file_sha,
    }
    return dict(_PATCH_STATUS)


def _fold_acoustic_frx_pressure_guards_(
    p: torch.Tensor,
    boundary: Sequence[int],
    accuracy: int,
) -> None:
    """补齐 Deepwave 0.1.0 acoustic.c/cu 反传末步遗漏的 ADJ_FOLD_P_BC_FRX。

    Deepwave 0.1.0 编译版反传在每步末尾执行 ADJ_GATHER_P_GUARDS_FRX，但只在下一步步首
    执行 ADJ_FOLD_P_BC_FRX，导致分段反传在每段末步 (t == end_t) 截断守卫环时丢弃
    p[0..P-1] 的伴随贡献（accuracy>=4 时产生 ~3.6e-4 梯度误差）。此处按 adj_line_bc.h
    中的 adj_fold_p_line_fr 精确转置补齐末步折叠。
    """
    pad = int(accuracy) // 2
    if pad <= 0:
        return
    ndim = len(boundary) // 2
    for axis in range(ndim):
        bc_lo = int(boundary[2 * axis])
        bc_hi = int(boundary[2 * axis + 1])
        # (free-low, rigid-high) 走 refill 路径，periodic 走周期路径，all-PML 为无操作
        if (bc_lo == 1 and bc_hi == 2) or bc_lo == 3 or bc_hi == 3:
            continue
        if bc_lo not in (1, 2) and bc_hi not in (1, 2):
            continue
        dim = 1 + axis
        nax = p.shape[dim]
        m = nax - 2 * pad + 1
        if bc_hi in (1, 2):
            for j in range(pad - 1):
                xh = nax - pad + 1 + j
                src = p.select(dim, xh)
                if bc_hi == 2:
                    p.select(dim, pad + m - 1 - j).add_(src)
                else:
                    p.select(dim, pad + m - 2 - j).sub_(src)
                src.zero_()
        if bc_lo in (1, 2):
            for g in range(pad):
                src = p.select(dim, g)
                if bc_lo == 2:
                    p.select(dim, 2 * pad - 1 - g).add_(src)
                else:
                    p.select(dim, 2 * pad - g).sub_(src)
                src.zero_()
        if bc_hi == 1:
            p.select(dim, nax - pad).zero_()
        if bc_lo == 1:
            p.select(dim, pad).zero_()


def install_deepwave_free_surface_adjoint_patch(*, strict: bool = True) -> Dict[str, Any]:
    """幂等安装 Deepwave 0.1.0 自由面分段反传末步守卫环折叠补丁。"""
    global _FS_ADJ_PATCH_STATUS
    from deepwave import _engine, acoustic as dw_acoustic

    current_fn = _engine.run_backward_core
    if getattr(current_fn, _FS_ADJ_PATCH_ATTR, False):
        if _FS_ADJ_PATCH_STATUS is None:
            _FS_ADJ_PATCH_STATUS = {
                "patched": True,
                "status": "already_patched",
                "deepwave_version": package_version("deepwave"),
            }
        return dict(_FS_ADJ_PATCH_STATUS)

    dw_ver = package_version("deepwave")
    engine_file = inspect.getsourcefile(_engine)
    acoustic_file = inspect.getsourcefile(dw_acoustic)
    if engine_file is None or acoustic_file is None:
        raise RuntimeError("无法定位 deepwave._engine 或 deepwave.acoustic 源文件")
    engine_sha = sha256(Path(engine_file).read_bytes()).hexdigest()
    acoustic_sha = sha256(Path(acoustic_file).read_bytes()).hexdigest()

    if dw_ver == "0.1.0":
        if engine_sha != DEEPWAVE_010_ENGINE_SOURCE_SHA256:
            raise RuntimeError(
                f"Deepwave 0.1.0 _engine.py SHA256 不匹配（实测 {engine_sha}，"
                f"预期 {DEEPWAVE_010_ENGINE_SOURCE_SHA256}），拒绝静默跳过自由面反传补丁。"
            )
        if acoustic_sha != DEEPWAVE_010_ACOUSTIC_SOURCE_SHA256:
            raise RuntimeError(
                f"Deepwave 0.1.0 acoustic.py SHA256 不匹配（实测 {acoustic_sha}，"
                f"预期 {DEEPWAVE_010_ACOUSTIC_SOURCE_SHA256}），拒绝静默跳过自由面反传补丁。"
            )
    elif strict:
        raise RuntimeError(
            f"在未认证的 Deepwave {dw_ver} 中请求自由面分段反传补丁，"
            "请先核验上游 acoustic.c/cu 是否已修复末步 ADJ_FOLD_P_BC_FRX。"
        )

    orig_run_backward_core = current_fn

    def _patched_run_backward_core(spec: Any, *args: Any, **kwargs: Any) -> Any:
        state = orig_run_backward_core(spec, *args, **kwargs)
        boundary = kwargs.get("boundary")
        accuracy = kwargs.get("accuracy")
        nt = kwargs.get("nt", 0)
        if (
            getattr(spec, "name", None) == "acoustic"
            and boundary is not None
            and accuracy is not None
            and int(nt) > 0
            and any(int(b) != 0 for b in boundary)
        ):
            _fold_acoustic_frx_pressure_guards_(state.wavefields[0], boundary, int(accuracy))
        return state

    setattr(_patched_run_backward_core, _FS_ADJ_PATCH_ATTR, True)
    _engine.run_backward_core = _patched_run_backward_core
    _FS_ADJ_PATCH_STATUS = {
        "patched": True,
        "status": "patched_010",
        "deepwave_version": dw_ver,
        "engine_sha256": engine_sha,
        "acoustic_sha256": acoustic_sha,
    }
    return dict(_FS_ADJ_PATCH_STATUS)


def release_cuda_cache() -> None:
    """回收无引用对象与空闲 CUDA 缓存，保留活动模型及优化器状态。"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cuda_memory_snapshot(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """采样当前与峰值 CUDA 显存（区分 allocated 与 reserved）。"""
    if not torch.cuda.is_available():
        return {"cuda": False}
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    allocated = int(torch.cuda.memory_allocated(dev))
    reserved = int(torch.cuda.memory_reserved(dev))
    peak_allocated = int(torch.cuda.max_memory_allocated(dev))
    peak_reserved = int(torch.cuda.max_memory_reserved(dev))
    nonallocator = max(0, int(total_bytes) - int(free_bytes) - reserved)
    return {
        "cuda": True,
        "device": str(dev),
        "allocated_bytes": allocated,
        "reserved_bytes": reserved,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "total_bytes": int(total_bytes),
        "nonallocator_bytes": nonallocator,
        "peak_reserved_fraction": (nonallocator + peak_reserved) / float(total_bytes),
    }


def _normalize_sources(
    src_x: torch.Tensor,
    src_z: torch.Tensor,
    src_v: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """规整单源或编码多源坐标为 [ns, n_src, 2] (z, x)，压力率源为 [ns, n_src, nt]。"""
    sx = torch.as_tensor(src_x, dtype=torch.long, device=device)
    sz = torch.as_tensor(src_z, dtype=torch.long, device=device)
    if sx.shape != sz.shape:
        raise ValueError(f"src_x 形状 {tuple(sx.shape)} 与 src_z 形状 {tuple(sz.shape)} 不一致")
    if sx.ndim == 0:
        sx = sx.reshape(1, 1)
        sz = sz.reshape(1, 1)
    elif sx.ndim == 1:
        sx = sx[:, None]
        sz = sz[:, None]
    elif sx.ndim != 2:
        raise ValueError(f"src_x/src_z 仅支持 1D 或 2D 索引张量，当前为 {sx.ndim}D")

    ns, n_src = sx.shape
    sources_zx = torch.stack((sz, sx), dim=-1).contiguous()

    rate = torch.as_tensor(src_v, dtype=dtype, device=device)
    if rate.ndim == 1:
        rate = rate[None, None, :].expand(ns, n_src, -1)
    elif rate.ndim == 2:
        if rate.shape[0] != ns:
            raise ValueError(f"src_v 第一维 {rate.shape[0]} 与炮数 {ns} 不符")
        rate = rate[:, None, :].expand(ns, n_src, -1)
    elif rate.ndim == 3:
        if rate.shape[0] != ns or rate.shape[1] != n_src:
            raise ValueError(
                f"编码源 src_v 前两维 {tuple(rate.shape[:2])} 与源坐标 {(ns, n_src)} 不符"
            )
    else:
        raise ValueError(f"src_v 仅支持 1D/2D/3D 张量，当前为 {rate.ndim}D")

    if rate.shape[-1] < 1:
        raise ValueError("震源子波时间长度 nt 必须为正")
    return sources_zx, rate


def _normalize_receivers(
    rcv_x: torch.Tensor,
    rcv_z: torch.Tensor,
    ns: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """规整接收器坐标为 [ns, nr, 2] (z, x)。"""
    rx = torch.as_tensor(rcv_x, dtype=torch.long, device=device)
    rz = torch.as_tensor(rcv_z, dtype=torch.long, device=device)
    if rx.shape != rz.shape:
        raise ValueError(f"rcv_x 形状 {tuple(rx.shape)} 与 rcv_z 形状 {tuple(rz.shape)} 不一致")
    if rx.ndim == 1:
        locs = torch.stack((rz, rx), dim=-1)[None].expand(ns, -1, -1).contiguous()
    elif rx.ndim == 2:
        if rx.shape[0] != ns:
            raise ValueError(f"2D 接收器坐标第一维 {rx.shape[0]} 与炮数 {ns} 不符")
        locs = torch.stack((rz, rx), dim=-1).contiguous()
    else:
        raise ValueError(f"rcv_x/rcv_z 仅支持 1D 或 2D 索引张量，当前为 {rx.ndim}D")
    return locs


def validate_geometry_and_free_surface(
    free_surface: bool,
    sources_zx: torch.Tensor,
    receivers_zx: torch.Tensor,
    *,
    nz: int,
    nx: int,
) -> None:
    """校验炮检索引边界；free_surface=True 时禁止炮/检落于 z=0 零压自由面节点。"""
    src_z, src_x = sources_zx[..., 0], sources_zx[..., 1]
    rcv_z, rcv_x = receivers_zx[..., 0], receivers_zx[..., 1]

    if bool((src_z < 0).any() or (src_z >= nz).any() or (src_x < 0).any() or (src_x >= nx).any()):
        raise ValueError(f"震源索引超出模型范围 [0,{nz-1}] x [0,{nx-1}]")
    if bool((rcv_z < 0).any() or (rcv_z >= nz).any() or (rcv_x < 0).any() or (rcv_x >= nx).any()):
        raise ValueError(f"接收器索引超出模型范围 [0,{nz-1}] x [0,{nx-1}]")

    if free_surface:
        if bool((src_z == 0).any()):
            raise ValueError(
                "free_surface=True 时，Deepwave boundary='free' 将内点 z=0 置为零压自由面"
                "（与 ADFWI free_surface_start=nabc 同行）；位于 z=0 的压力率源会被零压边界"
                "直接清零，请确保所有震源满足 src_z >= 1。"
            )
        if bool((rcv_z == 0).any()):
            raise ValueError(
                "free_surface=True 时，Deepwave boundary='free' 在内点 z=0 强制 p=0 且 vx=0；"
                "请确保声学接收器满足 rcv_z >= 1。"
            )


def _balanced_segment_lengths(total_steps: int, n_segments: int) -> list:
    if n_segments < 1 or n_segments > total_steps:
        raise ValueError(
            f"checkpoint_segments ({n_segments}) 必须位于 [1, {total_steps}] 范围内"
        )
    base, rem = divmod(total_steps, n_segments)
    return [base + (1 if idx < rem else 0) for idx in range(n_segments)]


def forward_deepwave_acoustic(
    nx: int,
    nz: int,
    dx: float,
    dz: float,
    dt: float,
    nabc: int,
    free_surface: bool,
    src_x: torch.Tensor,
    src_z: torch.Tensor,
    src_v: torch.Tensor,
    rcv_x: torch.Tensor,
    rcv_z: torch.Tensor,
    vp: torch.Tensor,
    rho: torch.Tensor,
    *,
    pml_freq: float,
    max_vel: float,
    checkpoint_segments: int = 1,
    device: Any = "cpu",
    dtype: torch.dtype = torch.float32,
    record_velocity: bool = True,
    record_illumination: bool = False,
    illumination_callback_frequency: int = 1,
    accuracy: int = 4,
    storage_mode: str = "device",
    strict_step_ratio_one: bool = True,
) -> Dict[str, Any]:
    """通过 Deepwave 0.1.0 变密度声学核执行正演/伴随传播，返回与 ADFWI 同构字典。"""
    import deepwave
    from deepwave import checkpointing

    dev = torch.device(device)
    nabc_int = _validate_positive_int("nabc", nabc, minimum=1)
    dx_val = _validate_positive_float("dx", dx)
    dz_val = _validate_positive_float("dz", dz)
    dt_val = _validate_positive_float("dt", dt)
    max_vel_val = _validate_positive_float("max_vel", max_vel)
    pml_freq_val = _validate_positive_float("pml_freq", pml_freq)
    cb_freq = _validate_positive_int(
        "illumination_callback_frequency", illumination_callback_frequency, minimum=1
    )
    if accuracy not in (2, 4, 6, 8):
        raise ValueError(f"accuracy 仅支持 2/4/6/8，当前为 {accuracy!r}")
    if storage_mode not in ("device", "cpu"):
        raise ValueError(f"storage_mode 仅支持 'device' 或 'cpu'，当前为 {storage_mode!r}")

    if vp.shape != (nz, nx) or rho.shape != (nz, nx):
        raise ValueError(
            f"vp {tuple(vp.shape)} 与 rho {tuple(rho.shape)} 必须匹配模型网格 ({nz}, {nx})"
        )
    vp_t = vp if (vp.device == dev and vp.dtype == dtype) else vp.to(device=dev, dtype=dtype)
    rho_t = rho if (rho.device == dev and rho.dtype == dtype) else rho.to(device=dev, dtype=dtype)

    sources_zx, source_rate = _normalize_sources(src_x, src_z, src_v, device=dev, dtype=dtype)
    ns, _, nt = source_rate.shape
    receivers_zx = _normalize_receivers(rcv_x, rcv_z, ns, device=dev)
    validate_geometry_and_free_surface(free_surface, sources_zx, receivers_zx, nz=nz, nx=nx)

    # 在计算图内换算压力率源 a -> 体积率源 s = a / (rho * vp^2)，
    # 使炮点处于非冻结介质时 Deepwave 内部的 dt * K * s 对 vp/rho 的偏导严格抵消。
    sz, sx = sources_zx.unbind(-1)
    bulk_at_source = rho_t[sz, sx] * vp_t[sz, sx].square()
    if bool((bulk_at_source <= 0).any()) or not bool(torch.isfinite(bulk_at_source).all()):
        raise ValueError("炮点处体积模量 K = rho * vp^2 必须为有限正值")
    volume_rate = source_rate / bulk_at_source[..., None]

    # Deepwave 在步首记录、先更新 v 再更新 p：
    # p 对齐 ADFWI 需末尾补 1 格零源，u/w (vx/vy) 晚 1 步需末尾补 2 格零源。
    pad_steps = 2 if record_velocity else 1
    nt_engine = nt + pad_steps
    volume_rate_padded = F.pad(volume_rate, (0, pad_steps))

    if free_surface:
        boundary, pml_width = deepwave.boundaries(2, top="free", width=nabc_int)
    else:
        # 必须保持 boundary=None 以启用 Deepwave checkpointing 的无损 CPML slab 压缩；
        # 传入非 None 的 boundary 列表会触发 _build_slab_plan 回退全尺寸辅助状态。
        boundary = None
        pml_width = nabc_int

    grid_spacing = (dz_val, dx_val)
    needs_grad = torch.is_grad_enabled() and (
        vp_t.requires_grad or rho_t.requires_grad or volume_rate_padded.requires_grad
    )
    ckpt_segs = 0 if checkpoint_segments is None else int(checkpoint_segments)
    if ckpt_segs < 0:
        raise ValueError(f"checkpoint_segments 必须为非负整数，当前为 {checkpoint_segments!r}")
    use_checkpoint = needs_grad and ckpt_segs > 1
    if use_checkpoint:
        install_deepwave_checkpoint_memory_patch(strict=True)
        if free_surface:
            install_deepwave_free_surface_adjoint_patch(strict=True)

    common_kwargs: Dict[str, Any] = dict(
        pml_width=pml_width,
        pml_freq=pml_freq_val,
        max_vel=max_vel_val,
        accuracy=accuracy,
        backend="compiled",
        storage_mode=storage_mode,
        storage_compression=False,
        model_gradient_sampling_interval=1,
        location_interpolation="none",
    )
    if boundary is not None:
        common_kwargs["boundary"] = boundary

    if not record_illumination:
        receivers: Dict[str, torch.Tensor] = {"p": receivers_zx}
        if record_velocity:
            receivers["x"] = receivers_zx
            receivers["y"] = receivers_zx
        out = deepwave.acoustic(
            vp_t,
            rho_t,
            grid_spacing,
            dt_val,
            sources={"volume_rate": (volume_rate_padded, sources_zx)},
            receivers=receivers,
            checkpoint_segments=ckpt_segs if use_checkpoint else None,
            **common_kwargs,
        )
        energy_p = vp_t.new_empty((0,))
        energy_u = vp_t.new_empty((0,))
        energy_w = vp_t.new_empty((0,))
    else:
        energy_p = vp_t.new_zeros((nz, nx))
        energy_u = vp_t.new_zeros((nz, nx)) if record_velocity else vp_t.new_empty((0,))
        energy_w = vp_t.new_zeros((nz, nx)) if record_velocity else vp_t.new_empty((0,))
        # 单向门控：仅允许首次前向累加，try...finally 确保 backward() 重计算期间严禁重复累加。
        active = [True]

        if use_checkpoint:
            seg_lengths = _balanced_segment_lengths(nt_engine, ckpt_segs)
            seg_starts = [0]
            for seg_len in seg_lengths[:-1]:
                seg_starts.append(seg_starts[-1] + seg_len)
            seg_idx = [-1]

            def _callback(state: Any) -> None:
                if not active[0]:
                    return
                if state.step == 0:
                    seg_idx[0] += 1
                gstep = seg_starts[seg_idx[0]] + state.step
                # gstep == 0 为注入前零场；gstep == nt + 1（record_velocity=True 时）为补零步，须排除。
                if 1 <= gstep <= nt:
                    p_inner = state.get_wavefield("pressure_0", "inner").detach()
                    energy_p.add_(p_inner.square().sum(dim=0))
                if record_velocity and 2 <= gstep <= nt + 1:
                    vx_inner = state.get_wavefield("vx_0", "inner").detach()
                    vy_inner = state.get_wavefield("vy_0", "inner").detach()
                    energy_u.add_(vx_inner.square().sum(dim=0))
                    energy_w.add_(vy_inner.square().sum(dim=0))

            run_kwargs: Dict[str, Any] = dict(
                source_locations_volume_rate=sources_zx,
                receiver_locations_p=receivers_zx,
                forward_callback=_callback,
                callback_frequency=cb_freq,
                **common_kwargs,
            )
            if record_velocity:
                run_kwargs["receiver_locations_x"] = receivers_zx
                run_kwargs["receiver_locations_y"] = receivers_zx
            try:
                out = checkpointing.run_segments(
                    deepwave.acoustic,
                    (vp_t, rho_t),
                    grid_spacing,
                    dt_val,
                    {"source_amplitudes_volume_rate": volume_rate_padded},
                    seg_lengths=seg_lengths,
                    checkpoint=True,
                    **run_kwargs,
                )
            finally:
                active[0] = False
        else:
            def _callback(state: Any) -> None:
                if not active[0]:
                    return
                gstep = state.step
                if 1 <= gstep <= nt:
                    p_inner = state.get_wavefield("pressure_0", "inner").detach()
                    energy_p.add_(p_inner.square().sum(dim=0))
                if record_velocity and 2 <= gstep <= nt + 1:
                    vx_inner = state.get_wavefield("vx_0", "inner").detach()
                    vy_inner = state.get_wavefield("vy_0", "inner").detach()
                    energy_u.add_(vx_inner.square().sum(dim=0))
                    energy_w.add_(vy_inner.square().sum(dim=0))

            receivers = {"p": receivers_zx}
            if record_velocity:
                receivers["x"] = receivers_zx
                receivers["y"] = receivers_zx
            try:
                out = deepwave.acoustic(
                    vp_t,
                    rho_t,
                    grid_spacing,
                    dt_val,
                    sources={"volume_rate": (volume_rate_padded, sources_zx)},
                    receivers=receivers,
                    forward_callback=_callback,
                    callback_frequency=cb_freq,
                    **common_kwargs,
                )
            finally:
                active[0] = False

    run_info = out.info
    if strict_step_ratio_one and run_info.step_ratio != 1:
        raise RuntimeError(
            f"Deepwave 触发内部子步 step_ratio={run_info.step_ratio}（internal_dt={run_info.internal_dt}s），"
            "已由 strict_step_ratio_one=True 拦截；请检查 dt、dx/dz 与 max_vel 是否满足 CFL 条件。"
        )
    if needs_grad and run_info.model_gradient_stride != 1:
        raise RuntimeError(
            f"Deepwave 内部梯度采样步长 model_gradient_stride={run_info.model_gradient_stride} != 1"
        )

    rcv_p = out.receiver_amplitudes_p[..., 1 : nt + 1].transpose(1, 2).contiguous()
    if record_velocity:
        rcv_u = out.receiver_amplitudes_x[..., 2 : nt + 2].transpose(1, 2).contiguous()
        rcv_w = out.receiver_amplitudes_y[..., 2 : nt + 2].transpose(1, 2).contiguous()
    else:
        rcv_u = vp_t.new_empty((0,))
        rcv_w = vp_t.new_empty((0,))

    return {
        "p": rcv_p,
        "u": rcv_u,
        "w": rcv_w,
        "forward_wavefield_p": energy_p,
        "forward_wavefield_u": energy_u,
        "forward_wavefield_w": energy_w,
        "run_info": run_info,
    }
