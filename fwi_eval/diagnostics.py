"""按需诊断。纯数值函数只依赖 NumPy，DCT-II 按需导入 SciPy，绘图时才加载 Matplotlib。"""

import numpy as np

from .data import _velocity, validate_results
from .figures import _canvas
from .plotting import pixel_extent_km


def depth_error(reference, vp):
    """逐深度返回有效节点数、RMSE 与 Bias（m/s），无有效节点时保留空值。"""
    vp = _velocity("vp", vp, reference.vp_true.shape)
    error = vp.astype(np.float64) - reference.vp_true
    mask = reference.eval_mask
    n = mask.sum(axis=1)
    valid = n > 0
    diff = np.where(mask, error, 0.)
    rmse = np.full(n.shape, np.nan)
    bias = np.full(n.shape, np.nan)
    rmse[valid] = np.sqrt(np.sum(diff[valid] ** 2, axis=1) / n[valid])
    bias[valid] = diff[valid].sum(axis=1) / n[valid]
    return dict(z_m=reference.z_m.tolist(), nodes=n.tolist(),
                rmse_m_s=[float(r) if v else None for v, r in zip(valid, rmse)],
                bias_m_s=[float(b) if v else None for v, b in zip(valid, bias)])


def wavenumber_error(reference, vp):
    """返回 DCT-II 分波长 RMSE 元数据和二维均方贡献（m²/s²）。仅适用于全宽连续矩形。"""
    from scipy.fft import dctn

    vp = _velocity("vp", vp, reference.vp_true.shape)
    mask = reference.eval_mask
    rows = np.flatnonzero(mask.all(axis=1))
    if not rows.size or mask.sum() != rows.size * mask.shape[1] or np.any(np.diff(rows) != 1):
        raise ValueError("DCT-II requires a full-width contiguous rectangular evaluation mask")
    # 对齐 workflow.paper_model_metrics，直接裁取沉积矩形；水层和其他冻结行不填零。
    rectangle = vp[rows].astype(np.float64) - reference.vp_true[rows]
    nz, nx = rectangle.shape
    dz = float(reference.z_m[1] - reference.z_m[0])
    dx = float(reference.x_m[1] - reference.x_m[0])
    power = dctn(rectangle, type=2, norm="ortho") ** 2
    radial = np.hypot(np.arange(nz)[:, None] / (2*nz*dz), np.arange(nx)[None, :] / (2*nx*dx))
    edges = [0, 1/800, 1/400, 1/200, 1/100, 1/50, np.inf]
    labels = [">800", "400–800", "200–400", "100–200", "50–100", "<50"]
    bands = [float(power[(radial >= lo) & (radial < hi)].sum() / rectangle.size)
             for lo, hi in zip(edges, edges[1:])]
    difference = float(sum(bands) - np.sqrt(np.mean(rectangle ** 2)) ** 2)
    if not abs(difference) < 1e-8:
        raise ArithmeticError(f"DCT Parseval difference {difference:g} m²/s²")
    meta = dict(basis="orthonormal 2-D DCT-II", domain="contiguous full-width rows of eval_mask",
                water_zero_filled=False, row_range_inclusive=[int(rows[0]), int(rows[-1])],
                depth_m=[float(reference.z_m[i]) for i in (rows[0], rows[-1])],
                shape_zx=[nz, nx], spacing_zx_m=[dz, dx], dc_band=">800",
                radial_lower_edges_cycles_per_m=edges[:-1], interval="[lower, upper)",
                wavelength_rmse_m_s=dict(zip(labels, map(float, np.sqrt(bands)))),
                parseval_difference_m2_s2=difference)
    return meta, power / rectangle.size


def gradient_update(snapshot):
    """返回给定步的物理梯度和实际速度变化（m/s），不根据优化器或梯度估算更新。"""
    return snapshot.gradient_vp.astype(float), snapshot.vp_after.astype(float) - snapshot.vp_before


def _models(reference, results):
    """列出公共初模和各方法终模，诊断共用同一参考网格。"""
    return [("initial", "Initial", reference.vp_initial)] + [
        (r.method_id, r.label, r.vp_final) for r in validate_results(reference, results)]


def plot_depth_error(reference, results, config, style):
    """D01，深度向下（km），横轴分别为逐深度 RMSE 和有符号 Bias。"""
    with _canvas(1, 2, style.double_width_in, 4, style) as (fig, axes):
        fig.fwi_metadata = {}
        for key, label, model in _models(reference, results):
            values = depth_error(reference, model)
            fig.fwi_metadata[key] = values
            for ax, metric in zip(axes[0], ("rmse_m_s", "bias_m_s")):
                ax.plot(values[metric], reference.z_m / 1000, label=label, **style.methods[key])
        for ax, title in zip(axes[0], ("(a) RMSE (m/s)", "(b) Bias (m/s)")):
            ax.set(xlabel=title, ylabel="Depth (km)", ylim=tuple(reference.z_m[[-1, 0]] / 1000))
            ax.grid(alpha=.2)
        axes[0, 1].axvline(0, color=".5", linewidth=.7)
        axes[0, 0].legend(frameon=False)
    return fig


def plot_wavenumber_error(reference, results, config, style):
    """D02，共享二维谱显示范围（cycles/km）和分波长误差图。"""
    from matplotlib.colors import LogNorm, Normalize

    models = _models(reference, results)
    spectra = [wavenumber_error(reference, vp) for _, _, vp in models]
    peak = max(float(power.max()) for _, power in spectra)
    # 仅显示时使用共同对数范围，分组和能量核验始终使用未截断功率。
    norm = LogNorm(peak * 1e-8, peak) if peak else Normalize(0, 1)
    rows = (len(models) + 1) // 2
    with _canvas(0, 0, style.double_width_in, 2.35 * rows + 2.6, style) as (fig, _):
        grid = fig.add_gridspec(rows+1, 2)
        bottom = fig.add_subplot(grid[-1, :])
        axes = []
        fig.fwi_metadata = dict(power_limits_m2_s2=[norm.vmin, norm.vmax], models={})
        for i, ((key, label, _), (meta, power)) in enumerate(zip(models, spectra)):
            fig.fwi_metadata["models"][key] = meta
            ax = fig.add_subplot(grid[i//2, i%2])
            axes.append(ax)
            nz, nx = power.shape
            dz, dx = meta["spacing_zx_m"]
            dkx, dkz = 1000/(2*nx*dx), 1000/(2*nz*dz)
            image = ax.imshow(np.maximum(power, norm.vmin), origin="lower", norm=norm,
                              interpolation="nearest", cmap="viridis", aspect="auto", rasterized=True,
                              extent=(-dkx/2, (nx-.5)*dkx, -dkz/2, (nz-.5)*dkz))
            ax.set(title=label, xlabel="kx (cycles/km)", ylabel="kz (cycles/km)")
            bands = meta["wavelength_rmse_m_s"]
            bottom.plot(list(bands), list(bands.values()), marker="o", markersize=3,
                        label=label, **style.methods[key])
        fig.colorbar(image, ax=axes, label="Mean-square contribution (m²/s²)", extend="both")
        bottom.set(xlabel="Wavelength (m)", ylabel="Band RMSE (m/s)")
        bottom.grid(alpha=.2)
        bottom.legend(frameon=False, ncol=2)
    return fig


def plot_gradient_update(reference, results, config, style):
    """D03，同一步梯度与真实更新分列显示。原幅值各列统一，归一化按面板单独标注。"""
    results = validate_results(reference, results)
    snaps = [r.gradient_snapshot for r in results]
    if any(s is None for s in snaps) or len({s.step for s in snaps}) != 1:
        raise ValueError("provide paired snapshots at the same accepted update")
    normalized = style.normalize_gradient_panels
    if not normalized and len({s.gradient_unit for s in snaps}) != 1:
        raise ValueError("raw gradient comparison requires common physical units")
    arrays = [gradient_update(s) for s in snaps]
    peaks = np.array([[np.max(np.abs(a)) for a in pair] for pair in arrays])
    limits = np.ones(2) if normalized else peaks.max(axis=0)
    labels = ["dJ/dVp", "Actual ΔVp"]
    units = ["per-panel max |·|"] * 2 if normalized else [snaps[0].gradient_unit, "m/s"]
    with _canvas(len(results), 2, style.double_width_in, 2.3*len(results)+.6, style) as (fig, axes):
        fig.fwi_metadata = dict(step=int(snaps[0].step), normalized=normalized, units=units, models={})
        for j in range(2):
            limit = float(limits[j]) or 1.
            for i, r in enumerate(results):
                ax = axes[i, j]
                a = arrays[i][j]
                if normalized and peaks[i, j] > 0:
                    a = a / peaks[i, j]
                image = ax.imshow(a, origin="upper", extent=pixel_extent_km(reference), aspect="equal",
                                  interpolation="nearest", cmap=style.error_cmap, rasterized=True,
                                  vmin=-limit, vmax=limit)
                ax.set(title=f"{r.label} · {labels[j]} · step {snaps[i].step}",
                       xlabel="Distance (km)", ylabel="Depth (km)")
                fig.fwi_metadata["models"][r.method_id] = dict(
                    original_abs_max=peaks[i].tolist(), gradient_unit=snaps[i].gradient_unit)
            fig.colorbar(image, ax=axes[:, j].tolist(), orientation="horizontal", label=units[j])
    return fig
