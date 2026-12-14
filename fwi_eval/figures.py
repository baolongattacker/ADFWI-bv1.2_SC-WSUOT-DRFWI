"""F01–F03 排版。所有入口返回 Figure，附带 fwi_metadata，不读写实验目录。"""

from contextlib import contextmanager
from string import ascii_lowercase

import numpy as np

from .data import validate_results, validate_waveforms
from .metrics import model_metrics
from .plotting import draw_error, draw_gather, draw_history, draw_profile, draw_trace, draw_velocity


@contextmanager
def _canvas(rows, cols, width, height, style):
    """按英寸创建画布，局部应用字体配置，退出后恢复调用者的显示设置。"""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    with rc_context({"font.family": "sans-serif", "font.sans-serif": list(style.fonts),
                     "font.size": style.font_size_pt, "axes.titlesize": style.font_size_pt,
                     "axes.labelsize": style.font_size_pt}):
        fig = Figure(figsize=(width, height), dpi=style.dpi, layout="constrained")
        yield fig, fig.subplots(rows, cols, squeeze=False) if rows else None


def _fields(reference, results, style, include_truth):
    """按公共真值、公共初模、各方法起点及终点排列，返回标识、状态、标题和场。"""
    if include_truth:
        yield "true", "true", "True", reference.vp_true
    yield "initial", "initial", "Initial", reference.vp_initial
    for result in results:
        if (style.show_method_starts and result.vp_start is not None
                and not np.array_equal(result.vp_start, reference.vp_initial)):
            yield result.method_id, "start", result.label + " (start)", result.vp_start
        yield result.method_id, "final", result.label, result.vp_final


def _profiles(reference, config):
    """将剖面位置（m）映射到最近节点，拒绝越界或重复列，等距时取左侧。"""
    x = reference.x_m
    indices = []
    for position in config.profiles_x_m:
        if not x[0] <= position <= x[-1]:
            raise ValueError(f"profile {position} m is outside the grid")
        index = int(np.argmin(np.abs(x - position)))
        if index in indices:
            raise ValueError("profiles coincide on the same grid node")
        indices.append(index)
    return indices


def _metadata(reference, results, config, indices):
    """记录实际剖面和接力初模与公共初模的关系，缺失起点记为 None。"""
    return dict(
        requested_profiles_x_m=list(map(float, config.profiles_x_m)),
        profiles_x_m=reference.x_m[indices].tolist(), profile_indices=indices,
        start_differs_from_initial={
            r.method_id: None if r.vp_start is None else not np.array_equal(
                r.vp_start, reference.vp_initial) for r in results},
        panels=[],
    )


def _letter(i):
    """返回面板编号，超出 26 个子图时使用数字。"""
    return f"({ascii_lowercase[i] if i < 26 else i + 1})"


def _maps(reference, results, config, style, *, error, zoom=False):
    """组合速度或有符号误差面板，统一显示范围和色标，记录可见像素超限比例。"""
    results = validate_results(reference, results)
    indices = [] if zoom else _profiles(reference, config)
    if zoom:
        for axis, bounds in ((reference.x_m, config.roi_x_m), (reference.z_m, config.roi_z_m)):
            if bounds is None or bounds[0] < axis[0] or bounds[1] > axis[-1]:
                raise ValueError("ROI must be defined inside the physical grid")
        x0, x1 = np.array(config.roi_x_m) / 1000
        z0, z1 = np.array(config.roi_z_m) / 1000
    fields = list(_fields(reference, results, style, include_truth=not error))
    limits = style.error_limits_m_s if error else style.vp_limits_m_s
    cols = min(2, len(fields))
    rows = (len(fields) + cols - 1) // cols
    width = style.double_width_in if cols == 2 else style.single_width_in
    with _canvas(rows, cols, width, 2.05 * rows + 0.45, style) as (fig, axes):
        metadata = _metadata(reference, results, config, indices)
        metadata["limits_m_s"] = list(map(float, limits))
        for i, (method, state, label, vp) in enumerate(fields):
            ax = axes.flat[i]
            if error:
                field = vp.astype(np.float64) - reference.vp_true
                image = draw_error(ax, field, reference, style)
                values = field[reference.eval_mask]
            else:
                image = draw_velocity(ax, vp, reference, style)
                values = vp
                if zoom:
                    ax.set(xlim=(x0, x1), ylim=(z1, z0))
                    x, z = reference.x_m / 1000, reference.z_m / 1000
                    values = vp[np.ix_((z >= z0) & (z <= z1), (x >= x0) & (x <= x1))]
                    if not values.size:
                        raise ValueError("ROI contains no grid nodes")
                    metadata.update(roi_x_m=config.roi_x_m, roi_z_m=config.roi_z_m)
                for j in indices:
                    ax.axvline(reference.x_m[j] / 1000, color="white", lw=0.65, ls="--")
            clipped = np.mean((values < limits[0]) | (values > limits[1]))
            metadata["panels"].append(dict(method_id=method, state=state,
                                           clipped_fraction=float(clipped)))
            ax.set_title(f"{_letter(i)} {label}")
        for ax in list(axes.flat)[len(fields):]:
            ax.set_axis_off()
        extend = "both" if error or any(p["clipped_fraction"] for p in metadata["panels"]) else "neither"
        fig.colorbar(image, ax=axes.ravel().tolist(), orientation="horizontal", extend=extend,
                     label="Vp error (m/s)" if error else "Vp (m/s)", aspect=40, pad=0.06)
        fig.fwi_metadata = metadata
    return fig


def plot_velocity_comparison(reference, results, config, style):
    """F01，返回真值、公共初模及各方法速度图，共用 m/s 色标。"""
    return _maps(reference, results, config, style, error=False)


def plot_velocity_error(reference, results, config, style):
    """F02，返回以公共初模为首图的估计减真值误差图（m/s）。"""
    return _maps(reference, results, config, style, error=True)


def plot_velocity_profiles(reference, results, config, style):
    """F03，返回 2–4 条物理位置的垂向速度对比图，深度向下（km）。"""
    results = validate_results(reference, results)
    indices = _profiles(reference, config)
    if not indices:
        raise ValueError("F03 requires profiles_x_m")
    fields = list(_fields(reference, results, style, include_truth=True))
    with _canvas(1, len(indices), style.double_width_in, 4.0, style) as (fig, axes):
        metadata = _metadata(reference, results, config, indices)
        for i, j in enumerate(indices):
            ax = axes[0, i]
            for method, state, label, vp in fields:
                if method not in style.methods:
                    raise ValueError(f"missing fixed style for method {method}")
                line = dict(style.methods[method])
                if state == "start":
                    line.update(linestyle="--", alpha=0.7)
                draw_profile(ax, vp[:, j], reference.z_m, line, label=label)
            ax.set(xlim=style.vp_limits_m_s,
                   title=f"{_letter(i)} x = {reference.x_m[j] / 1000:.6g} km")
            ax.grid(alpha=0.2)
            if i:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            metadata["panels"].append(dict(column=j, x_m=float(reference.x_m[j])))
        axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False,
                           fontsize=style.font_size_pt)
        fig.fwi_metadata = metadata
    return fig


def plot_waveform_comparison(reference, results, config, style):
    """F04，展示同炮观测、预测、预测减观测及近中远偏移距的单道记录。"""
    results = validate_results(reference, results)
    data = validate_waveforms(results)
    if config.shot_id is None:
        center = (reference.x_m[0] + reference.x_m[-1]) / 2
        shot = int(np.argmin(abs(data.source_x_m - center)))
    else:
        shot = list(data.shot_ids).index(config.shot_id)
    x = data.receiver_x_m if data.receiver_x_m.ndim == 1 else data.receiver_x_m[shot]
    offsets = np.abs(x.astype(float) - data.source_x_m[shot])
    channels = [int(np.argmin(abs(offsets - q))) for q in np.percentile(offsets, [10, 50, 90])]
    obs = data.observed[shot].astype(float)
    syn = [r.waveforms.predicted[shot].astype(float) for r in results]
    # 仅以共同观测定标。方法的数量、顺序及误差不能改变 A、B。
    a = float(np.percentile(np.abs(data.observed.astype(float)), 99))
    if not a > 0:
        raise ValueError("observed p99 is zero")
    b = style.residual_limit if style.residual_limit is not None else a / style.residual_gain
    t = data.time_s
    t0, t1 = config.trace_window_s or (t[0], t[-1])
    window = (t >= t0) & (t <= t1)
    if window.sum() < 2 or t0 < t[0] or t1 > t[-1]:
        raise ValueError("invalid trace window for this time axis")
    metadata = dict(shot_id=data.shot_ids[shot], source_x_m=float(data.source_x_m[shot]),
                    observed_limit=a, residual_limit=b, residual_gain=a / b,
                    trace_window_s=[float(t[window][0]), float(t[window][-1])],
                    traces=[], panels=[])
    n = len(results) + 1
    with _canvas(0, 0, style.double_width_in, 8.5, style) as (fig, _):
        grid = fig.add_gridspec(5, n, height_ratios=[2, 2, 1, 1, 1])
        info = fig.add_subplot(grid[1, 0])
        info.set_axis_off()
        info.text(.02, .93, f"Shot {data.shot_ids[shot]}\nSource {data.source_x_m[shot]/1000:g} km"
                  f"\n\nResidual ×{a/b:.3g}\nPred. − obs.", va="top", transform=info.transAxes)
        for row, fields, limit in ((0, [obs] + syn, a), (1, [v - obs for v in syn], b)):
            axes = []
            for col, field in enumerate(fields, start=row):
                ax = fig.add_subplot(grid[row, col])
                axes.append(ax)
                image = draw_gather(ax, field, t, x, limit, style.gather_cmap)
                name = results[col-1].label if col else "Observed"
                if not row:
                    ax.set_title(name)
                else:
                    ax.set_xlabel("Receiver (km)")
                if col == row:
                    ax.set_ylabel("Time (s)")
                else:
                    ax.tick_params(labelleft=False)
                metadata["panels"].append(dict(label=name, residual=bool(row),
                    clipped_fraction=float(np.mean(np.abs(field) > limit))))
            fig.colorbar(image, ax=axes, extend="both", pad=.02, aspect=22)
        for i, j in enumerate(channels):
            ax = fig.add_subplot(grid[i+2, :])
            peak = float(np.max(np.abs(obs[window, j])))
            # 零振幅参考道无法独立定标，明确标记回退到共同观测幅值。
            bound = 1.05 * peak if peak else a
            plots = [(obs, "true", "Observed")] + [
                (v, r.method_id, r.label) for v, r in zip(syn, results)]
            for v, method, label in plots:
                draw_trace(ax, v[window, j], t[window], style.methods[method], label=label)
            ax.set(xlim=(t0, t1), ylim=(-bound, bound), ylabel=f"{offsets[j]/1000:g} km")
            ax.grid(alpha=.2)
            if i == 0:
                ax.legend(ncol=min(n, 4), loc="lower center", bbox_to_anchor=(.5, 1), frameon=False)
            if i == 2:
                ax.set_xlabel("Time (s)")
            metadata["traces"].append(dict(receiver_index=j, offset_m=float(offsets[j]),
                limit=bound, zero_reference=not peak,
                clipped_fraction={key: float(np.mean(abs(v[window, j]) > bound))
                                  for v, key, _ in plots}))
        fig.fwi_metadata = metadata
    return fig


def plot_convergence(reference, results, config, style):
    """F05，公共初模为参考线，实际起点为第 0 步。不同阶段的窄带记录分段绘制。"""
    results = validate_results(reference, results)
    stage_mode = config.history_band == "stage"
    series = {}
    with _canvas(3, 1, style.double_width_in, 6.6, style) as (fig, axes):
        top, deep, residual = axes[:, 0]
        for ax, mask, title in ((top, reference.eval_mask, "(a) Effective region"),
                                (deep, reference.regions.get("deep"), "(b) Deep region")):
            ax.set(title=title, ylabel="RMSE (m/s)")
            if mask is not None:
                base = model_metrics(reference.vp_initial, reference.vp_true, mask)["rmse_m_s"]
                ax.axhline(base, label="Initial", **style.methods["initial"])
        cuts = set()
        for r in results:
            line = style.methods[r.method_id]
            points = dict(effective={}, deep={}, broadband={}, stage={})
            series[r.method_id] = points
            if r.vp_start is not None:
                for key, mask in (("effective", reference.eval_mask), ("deep", reference.regions.get("deep"))):
                    if mask is not None:
                        points[key][0] = model_metrics(r.vp_start, reference.vp_true, mask)["rmse_m_s"]
            previous = None
            for p in r.history:
                if previous is not None and p.stage != previous:
                    cuts.add(p.step)
                previous = p.stage
                for key, value in (("effective", p.effective_rmse_m_s), ("deep", p.deep_rmse_m_s),
                                   ("broadband", p.broadband_holdout_rel_l2)):
                    if value is None:
                        continue
                    group = points[key]
                    if p.step in group and not np.isclose(group[p.step], value, rtol=1e-6, atol=1e-10):
                        raise ValueError(f"conflicting {key} at step {p.step}")
                    group[p.step] = value
                if p.stage_band_rel_l2 is not None:
                    points["stage"].setdefault(p.stage, {})[p.step] = p.stage_band_rel_l2
            for key, ax in (("effective", top), ("deep", deep), ("broadband", residual)):
                groups = points["stage"].values() if ax is residual and stage_mode else [points[key]]
                for i, group in enumerate(groups):
                    if group:
                        draw_history(ax, list(group), list(group.values()), line,
                                     label=r.label if not i else "_nolegend_",
                                     markers=ax is residual or len(group) < 8)
        band = "Current stage" if stage_mode else "Fixed broadband"
        if not stage_mode and config.broadband_hz:
            band += " (%g–%g Hz)" % tuple(config.broadband_hz)
        residual.set(title="(c) " + band + " · holdout", xlabel="Accepted updates", ylabel="Relative L2")
        for ax in (top, deep, residual):
            handles, labels = ax.get_legend_handles_labels()
            if not any(label != "Initial" for label in labels):
                ax.text(.5, .5, "No recorded samples", ha="center", transform=ax.transAxes)
            for step in sorted(cuts):
                ax.axvline(step, color=".65", lw=.7, ls="--")
            ax.grid(alpha=.2)
            if handles:
                ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        fig.fwi_metadata = dict(history_band=config.history_band, stage_changes=sorted(cuts),
                                series=series)
    return fig


def plot_regional_zoom(reference, results, config, style):
    """F06，固定物理 ROI（m），保持原速度范围及像素中心。"""
    return _maps(reference, results, config, style, error=False, zoom=True)
