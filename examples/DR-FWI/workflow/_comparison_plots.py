"""V4-DW 标准图件的动态布局。由评估入口按需加载 Matplotlib。"""

import numpy as np


def make_figures(out, summary, runs, truth, x, z):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scales = summary["scales"]
    vp_limits = scales["vp_limits_m_s"]
    error_limits = scales["error_limits_m_s"]
    update_limits = scales["update_limits_m_s"]
    colors = plt.get_cmap("tab10")
    color = {name: colors(i % 10) for i, name in enumerate(runs)}
    partial = "Partial run" if summary["partial"] else ""

    def save(fig, name):
        if partial:
            fig.suptitle(partial)
        fig.savefig(out / (name + ".png"), dpi=170)
        plt.close(fig)

    def panel(ax, field, limits, title, cmap, *, zoom=False):
        view_x = scales["deep_x_km"] if zoom else [x[0], x[-1]]
        view_z = scales["deep_z_km"] if zoom else [z[0], z[-1]]
        ax.set(xlabel="Distance (km)", ylabel="Depth (km)", aspect="equal",
               xlim=view_x, ylim=view_z[::-1])
        if field is None:
            ax.set_title(title)
            ax.text(.5, .5, "Unavailable", ha="center", va="center", transform=ax.transAxes)
            return
        visible = field[np.ix_((z >= view_z[0]) & (z <= view_z[1]), (x >= view_x[0]) & (x <= view_x[1]))]
        outside = np.mean((visible < limits[0]) | (visible > limits[1])) if visible.size else 0.
        ax.set_title(f"{title} · outside scale {outside:.2%}", fontsize=9)
        return ax.pcolormesh(x, z, field, shading="nearest", cmap=cmap, vmin=limits[0], vmax=limits[1])

    labels = list(dict.fromkeys(label for run in runs.values() for label in run["planned_labels"]))
    for residual in (False, True):
        cols = len(labels) + 1
        fig, axs = plt.subplots(len(runs), cols, figsize=(3.8 * cols, 2.7 * len(runs)),
                                layout="constrained", squeeze=False)
        limits, cmap = (error_limits, "RdBu_r") if residual else (vp_limits, "viridis")
        for (name, run), axes in zip(runs.items(), axs):
            fields = [run["start"], *(run["models"].get(label) for label in labels)]
            for ax, field, label in zip(axes, fields, ["Start", *labels]):
                image = panel(ax, field - truth if residual and field is not None else field,
                              limits, f"{name} · {label}", cmap)
                if image is not None:
                    mappable = image
        fig.colorbar(mappable, ax=axs, label="Vp error (m/s)" if residual else "Vp (m/s)", extend="both")
        save(fig, "multiscale_residual_comparison" if residual else "multiscale_velocity_comparison")

    final_fields = {"True": truth, **{name: run["terminal"] for name, run in runs.items()}}
    updates = {name: run["terminal"] - run["start"] for name, run in runs.items()}
    for filename, fields, zoom, limits, cmap in (
            ("final_velocity_comparison", final_fields, False, vp_limits, "viridis"),
            ("deep_zoom_comparison", final_fields, True, vp_limits, "viridis"),
            ("velocity_update_delta", updates, False, update_limits, "RdBu_r")):
        ncols = min(3, len(fields))
        nrows = (len(fields) + ncols - 1) // ncols
        fig, axs = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3. * nrows),
                                squeeze=False, layout="constrained")
        for ax, (name, field) in zip(axs.flat, fields.items()):
            mappable = panel(ax, field, limits, name, cmap, zoom=zoom)
        for ax in list(axs.flat)[len(fields):]:
            ax.set_axis_off()
        fig.colorbar(mappable, ax=axs, label="Final − start Vp (m/s)" if fields is updates else "Vp (m/s)",
                     extend="both")
        save(fig, filename)

    fig, axs = plt.subplots(1, 3, figsize=(12., 4.8), layout="constrained")
    for ax, position in zip(axs, scales["profiles_x_km"]):
        index = np.abs(x - position).argmin()
        ax.plot(truth[:, index], z, color="k", label="True")
        for name, run in runs.items():
            ax.plot(run["terminal"][:, index], z, color=color[name], label=name)
            ax.plot(run["start"][:, index], z, "--", color=color[name], alpha=.55)
        ax.set(xlabel="Vp (m/s)", ylabel="Depth (km)", xlim=vp_limits, ylim=(z[-1], z[0]),
               title=f"x = {x[index]:.3f} km · dashed starts")
    axs[-1].legend(fontsize=8)
    save(fig, "velocity_profiles")

    for key, filename in (("regions", "regional_rmse_history"), ("wavelength_rmse_m_s", "wavenumber_error_history")):
        fig, axs = plt.subplots(2, 3, figsize=(14., 7.), layout="constrained")
        keys = summary["start_metrics"]["init_linear_fine"][key]
        for ax, quantity in zip(axs.flat, keys):
            for name, run in runs.items():
                arm = summary["arms"][name]
                points = [summary["start_metrics"][name], *(arm["completed_model_metrics"].get(k) for k in labels),
                          arm["terminal_model"]]
                values = [p[key][quantity]["rmse_m_s"] if key == "regions" else p[key][quantity]
                          for p in points if p is not None]
                ax.plot(np.flatnonzero([p is not None for p in points]), values, "o-", color=color[name], label=name)
            ax.set(title=quantity.replace("_", " "), ylabel="RMSE (m/s)",
                   xticks=np.arange(len(labels) + 2), xticklabels=["Start", *labels, "Final"])
            ax.tick_params(axis="x", labelrotation=20)
            ax.grid(alpha=.2)
        for ax in list(axs.flat)[len(keys):]:
            ax.set_axis_off()
        axs.flat[0].legend(fontsize=8)
        save(fig, filename)

    cuts = {row["step"] for run in runs.values() for row in run["boundaries"] if row["edge"] == "start" and row["step"]}

    def time_axes(axes):
        for ax in np.ravel(axes):
            ax.set(xlabel="Accepted updates")
            ax.grid(alpha=.2)
            for step in cuts:
                ax.axvline(step, color=".8", lw=.8)

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.5), layout="constrained")
    for name, run in runs.items():
        stages = dict.fromkeys(row["stage"] for row in run["boundaries"])
        for i, stage in enumerate(stages):
            points = {row["step"]: row["holdout_relative_l2"] for row in run["history"] + run["boundaries"]
                      if row["stage"] == stage and "holdout_relative_l2" in row}
            if points:
                axs[0].plot(*zip(*sorted(points.items())), "o-", color=color[name], label=name if i == 0 else None)
        points = {row["step"]: row["broadband_holdout_relative_l2"] for row in run["boundaries"]}
        if points:
            axs[1].plot(*zip(*sorted(points.items())), "o-", color=color[name])
    band = summary["broadband_hz"]
    label = f"{band[0]:g}–{band[1]:g} Hz" if isinstance(band, list) else f"{band:g} Hz"
    axs[0].set(title="Current stage band", ylabel="Relative L2")
    axs[1].set(title=f"Fixed band · {label}", ylabel="Relative L2")
    axs[0].legend(fontsize=8)
    time_axes(axs)
    save(fig, "holdout_residual_history")

    fig, axs = plt.subplots(2, 3, figsize=(14., 7.), layout="constrained")
    event_fields = (("matched_fraction", "Reliable matches / catalog"),
                    ("reliable_skip_fraction", "Reliable skips / catalog"),
                    ("reliable_skip_fraction_of_matched", "Reliable skips / matched"),
                    ("unmatched_fraction", "Unmatched / catalog"),
                    ("p50_abs_lag_ms", "Matched |lag| P50 (ms)"),
                    ("p90_abs_lag_ms", "Matched |lag| P90 (ms)"))
    for ax, (key, title) in zip(axs.flat, event_fields):
        for name, run in runs.items():
            points = {row["step"]: row["event_matching"][key] for row in run["boundaries"] if "event_matching" in row}
            if points:
                ax.plot(list(points), np.asarray(list(points.values()), dtype=float), "o-", color=color[name], label=name)
        ax.set(title=title)
        if key.endswith("fraction") or key == "reliable_skip_fraction_of_matched":
            ax.set(ylim=(-.02, 1.02))
    if axs.flat[0].lines:
        axs.flat[0].legend(fontsize=8)
    time_axes(axs)
    save(fig, "cycle_skip_history")

    fig, axs = plt.subplots(2, 3, figsize=(14., 7.), layout="constrained")
    quantities = (("step_rms_m_s", "Update RMS (m/s)"),
                  ("cumulative_update_rms_m_s", "Sum of update RMS (m/s)"),
                  ("net_displacement_rms_m_s", "Net displacement RMS (m/s)"),
                  ("effective_lr", "Adam LR"), ("direction_cosine", "Update / truth direction cosine"),
                  ("retries", "Retries"))
    for ax, (key, title) in zip(axs.flat, quantities):
        for name, run in runs.items():
            values = [row.get(key) for row in run["history"]]
            if key == "direction_cosine":
                values = [value.get("sediment") if isinstance(value, dict) else value for value in values]
            steps = [row["step"] for row in run["history"]]
            ax.plot(steps, np.asarray(values, dtype=float), color=color[name], label=name)
            if key == "effective_lr":
                ax.plot(steps, np.asarray([row.get("nominal_lr") for row in run["history"]], dtype=float),
                        "--", color=color[name], alpha=.5)
        ax.set(ylabel=title)
    axs.flat[0].legend(fontsize=8)
    time_axes(axs)
    save(fig, "optimization_diagnostics")
