"""由冻结网格与已接受结果生成跨臂、跨频带的比较 JSON 和标准图件。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as c


TITLES = dict(zip(c.ARMS, ("L2 → L2", "WS → L2", "Hybrid → L2")))
COLORS = dict(zip(c.ARMS, ("#215485", "#b35724", "#277960")))
MODEL_COLS = ["V2@12.5 m", "8.5 Hz", "11 Hz", "15 Hz"]
PLOT = c.CONFIG["plot"]


def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=170)
    plt.close(fig)


def panel(ax, field, grid, limits, title, cmap, view=None):
    x, z = grid
    ax.set(xlabel="Distance (km)", ylabel="Depth (km)", aspect="equal")
    if view:
        ax.set(xlim=view[0], ylim=view[1][::-1])
    else:
        ax.set(xlim=(x[0], x[-1]), ylim=(z[-1], z[0]))
    if field is None:
        ax.set_title(title)
        ax.text(.5, .5, "—", transform=ax.transAxes, ha="center", va="center", color=".5")
        return None
    if view:
        mask = ((z[:, None] >= view[1][0]) & (z[:, None] <= view[1][1])
                & (x[None, :] >= view[0][0]) & (x[None, :] <= view[0][1]))
        fraction_field = field[mask]
    else:
        fraction_field = field
    outside = 100 * np.mean((fraction_field < limits[0]) | (fraction_field > limits[1]))
    ax.set_title(f"{title}   ·   outside scale {outside:.2f}%", fontsize=9)
    return ax.pcolormesh(x, z, field, shading="nearest", vmin=limits[0], vmax=limits[1], cmap=cmap)


def multiscale_maps(out, models, states, grid, partial):
    for residual in (False, True):
        fig, axs = plt.subplots(len(c.ARMS), 4, figsize=(16, 8), layout="constrained", squeeze=False)
        if partial:
            fig.suptitle("Partial run · available completed stages")
        limits = PLOT["error_limits_m_s"] if residual else PLOT["vp_limits_m_s"]
        for row, arm in enumerate(c.ARMS):
            for col, label in enumerate(MODEL_COLS):
                field = states.get(arm, {}).get(label)
                if field is None and col == 0:
                    field = models[arm]
                if residual and field is not None:
                    field = field - models["vp_true"]
                image = panel(axs[row, col], field, grid, limits,
                              f"{TITLES[arm]} · {label}", "RdBu_r" if residual else "viridis")
                if image is not None:
                    mappable = image
        fig.colorbar(mappable, ax=axs, label="Vp error (m/s)" if residual else "Vp (m/s)",
                     shrink=.8, extend="both")
        save(fig, out, "multiscale_residual_comparison" if residual else "multiscale_velocity_comparison")


def terminal_maps(out, fields, grid, partial):
    for deep in (False, True):
        fig, axs = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
        if partial:
            fig.suptitle("Partial run · latest available models")
        view = (PLOT["deep_x_km"], PLOT["deep_z_km"]) if deep else None
        for ax, (name, field) in zip(axs.flat, fields.items()):
            image = panel(ax, field, grid, PLOT["vp_limits_m_s"], name, "viridis", view)
            if image is not None:
                mappable = image
        for ax in list(axs.flat)[len(fields):]:
            ax.set_axis_off()
        fig.colorbar(mappable, ax=axs, label="Vp (m/s)", shrink=.8, extend="both")
        save(fig, out, "deep_zoom_comparison" if deep else "final_velocity_comparison")


def profiles(out, fields, grid):
    x, z = grid
    locations = PLOT["profiles_x_km"]
    fig, axs = plt.subplots(1, len(locations), figsize=(12, 5), layout="constrained")
    for ax, position in zip(axs, locations):
        i = np.abs(x-position).argmin()
        for label, field in fields.items():
            if field is not None:
                ax.plot(field[:, i], z, label=label)
        ax.set(xlabel="Vp (m/s)", ylabel="Depth (km)", ylim=(z[-1], z[0]), title=f"x = {x[i]:.3f} km",
               xlim=PLOT["vp_limits_m_s"])
    axs[-1].legend(fontsize=7)
    save(fig, out, "velocity_profiles")


def model_history(out, summary):
    for spectral, name in ((False, "regional_rmse_history"), (True, "wavenumber_error_history")):
        points = summary["start_metrics"]
        init = points["init_linear_fine"]
        base = init["wavelength_rmse_m_s"] if spectral else init["regions"]
        fig, axs = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
        labels = ["Initial", *MODEL_COLS]
        for ax, quantity in zip(axs.flat, base):
            for arm in c.ARMS:
                arm_data = {MODEL_COLS[0]: points[arm]}
                arm_data.update(summary["arms"].get(arm, {}).get("completed_model_metrics", {}))
                values = []
                for row in [init, *(arm_data.get(label) for label in MODEL_COLS)]:
                    if row is None:
                        values.append(np.nan)
                    elif spectral:
                        values.append(row["wavelength_rmse_m_s"][quantity])
                    else:
                        values.append(row["regions"][quantity]["rmse_m_s"])
                ax.plot(np.arange(5), values, "o-", color=COLORS[arm], label=TITLES[arm])
            ax.set(xticks=np.arange(5), xticklabels=labels, ylabel="RMSE (m/s)",
                   title=f"{quantity} m" if spectral else quantity.replace("_", " "))
            ax.tick_params(axis="x", labelrotation=20)
            ax.grid(alpha=.2)
        axs.flat[0].legend(fontsize=8)
        save(fig, out, name)


def time_axes(axs):
    boundaries = np.cumsum([stage["steps"] for stage in c.STAGES])
    for ax in np.ravel(axs):
        ax.set(xlabel="Accepted V4 updates")
        for step in boundaries[:-1]:
            ax.axvline(step, color=".8", lw=.8)
        ax.grid(alpha=.2)


def add_legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize=8)


def residual_history(out, runs):
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.5), layout="constrained")
    for arm, run in runs.items():
        for stage in c.STAGES:
            name = stage["name"]
            rows = [(row["step"], row["holdout_relative_l2"]) for row in run["boundaries"]
                    if row["stage"] == name and row["edge"] == "start"]
            rows += [(row["step"], row["holdout_relative_l2"]) for row in run["history"]
                     if row["stage"] == name and "holdout_relative_l2" in row]
            if rows:
                axs[0].plot(*zip(*rows), "o-", color=COLORS[arm], label=TITLES[arm])
        broad = {row["step"]: row["broadband_holdout_relative_l2"] for row in run["boundaries"]}
        if broad:
            axs[1].plot(list(broad), list(broad.values()), "o-", color=COLORS[arm], label=TITLES[arm])
    axs[0].set(ylabel="Relative L2", title="Current stage band")
    axs[1].set(ylabel="Relative L2", title="Fixed 2.5–15 Hz band")
    time_axes(axs)
    add_legend(axs[0])
    save(fig, out, "holdout_residual_history")


def event_history(out, runs):
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.5), layout="constrained")
    for arm, run in runs.items():
        events = {row["step"]: row["event_matching"] for row in run["boundaries"]}
        if not events:
            continue
        steps = list(events)
        low, high = ([row[key] for row in events.values()] for key in ("R_low", "R_upper"))
        axs[0].plot(steps, low, "o-", color=COLORS[arm], label=TITLES[arm])
        axs[0].plot(steps, high, "o--", color=COLORS[arm])
        axs[0].fill_between(steps, np.array(low, dtype=float), np.array(high, dtype=float), color=COLORS[arm], alpha=.14)
        for key, line in (("p50_abs_lag_s", "o-"), ("p90_abs_lag_s", "o--")):
            series = np.array([row[key] for row in events.values()], dtype=float) * 1000
            axs[1].plot(steps, series, line, color=COLORS[arm], label=TITLES[arm] if line == "o-" else None)
    axs[0].set(ylabel="Fraction of catalog", title="Fixed-band cycle-skip risk interval")
    axs[1].set(ylabel="Absolute lag (ms)", title="Reliable-event P50 (solid) and P90 (dashed)")
    time_axes(axs)
    add_legend(axs[0])
    save(fig, out, "cycle_skip_history")


def optim_history(out, runs):
    fields = (("step_rms_m_s", "Update RMS (m/s)"), ("cumulative_update_rms_m_s", "Sum of update RMS (m/s)"),
              ("net_displacement_rms_m_s", "Net displacement RMS (m/s)"), ("effective_lr", "Adam LR"),
              ("cosine", "Update / truth direction cosine"), ("retries", "Retries"))
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for ax, (key, quantity) in zip(axs.flat, fields):
        for arm, run in runs.items():
            steps = [row["step"] for row in run["history"]]
            values = [row["direction_cosine"]["sediment"] if key == "cosine" else row[key]
                      for row in run["history"]]
            ax.plot(steps, values, color=COLORS[arm], label=TITLES[arm])
            if key == "effective_lr":
                ax.plot(steps, [row["nominal_lr"] for row in run["history"]], "--", color=COLORS[arm], alpha=.5)
        ax.set(ylabel=quantity)
    time_axes(axs)
    add_legend(axs.flat[0])
    save(fig, out, "optimization_diagnostics")


def differences(a, b):
    def delta(left, right):
        return {key: left[key] - right[key] for key in left}
    return dict(
        region_rmse_delta_m_s=delta({key: row["rmse_m_s"] for key, row in a["regions"].items()},
                                   {key: row["rmse_m_s"] for key, row in b["regions"].items()}),
        wavelength_rmse_delta_m_s=delta(a["wavelength_rmse_m_s"], b["wavelength_rmse_m_s"]),
    )


def comparison(inputs, out, summary_path, partial):
    manifest_path = c.FROZEN / "manifest.json"
    fingerprint = c.sha(manifest_path)
    manifest = c.read_json(manifest_path)
    models_path = c.FROZEN / "models_and_geometry.npz"
    if c.sha(models_path) != manifest["artifacts"][models_path.name]:
        raise ValueError("冻结模型与清单不吻合")
    models = c.read_npz(models_path)

    def load_field(path):
        field = np.load(path, allow_pickle=False)
        if (field.shape != models["vp_true"].shape or not np.isfinite(field).all()
                or field.min() < c.BOUNDS[0] or field.max() > c.BOUNDS[1]
                or not np.array_equal(field[models["water"]], models["vp_true"][models["water"]])):
            raise ValueError(f"模型网格、水层或速度范围无效: {path}")
        return field

    masks = c.regional_masks(models)
    start_metrics = {name: c.model_metrics(models[name], models, spectrum=True, masks=masks)
                     for name in ("init_linear_fine", *c.ARMS)}
    runs, metrics, states = {}, {}, {}
    fields = {"True": models["vp_true"], "Initial": models["init_linear_fine"]}
    for directory in inputs:
        run = c.read_json(directory / "summary.json")
        arm = run["arm"]
        if arm not in c.ARMS or arm in runs or run["manifest_sha256"] != fingerprint:
            raise ValueError("实验臂列表重复、未知或冻结版本不一致")
        if not partial and run["state"] != "completed":
            raise ValueError(f"{arm} 尚未完成，使用 --partial 才能生成部分结果")
        stages = {label: load_field(directory / "stage_models" / (stage["name"] + ".npy"))
                  for label, stage in zip(MODEL_COLS[1:], c.STAGES)
                  if (directory / "stage_models" / (stage["name"] + ".npy")).exists()}
        if not partial and len(stages) != len(c.STAGES):
            raise ValueError(f"{arm} 缺少完整阶段模型")
        terminal = load_field(directory / run["terminal_file"])
        label = TITLES[arm] if run["state"] == "completed" else f"{TITLES[arm]} · step {run['completed_steps']}"
        fields[label] = terminal
        terminal_metrics = c.model_metrics(terminal, models, spectrum=True, masks=masks)
        metrics[arm] = dict(state=run["state"], completed_steps=run["completed_steps"],
                            terminal_model=terminal_metrics, terminal_minus_start=differences(terminal_metrics, start_metrics[arm]),
                            completed_model_metrics={name: c.model_metrics(field, models, spectrum=True, masks=masks)
                                                     for name, field in stages.items()},
                            missing_stages=[name for name in MODEL_COLS[1:] if name not in stages],
                            boundaries=run["boundaries"], last_step=run["history"][-1],
                            runtime=run["runtime"], elapsed_s=run["elapsed_s"])
        runs[arm] = run
        states[arm] = stages
    if not partial and set(runs) != set(c.ARMS):
        raise ValueError("正式比较需要三臂完整结果")
    baseline = next(iter(c.ARMS))
    if baseline in metrics and metrics[baseline]["state"] == "completed":
        for row in metrics.values():
            if row["state"] == "completed":
                row["terminal_minus_l2_arm"] = differences(row["terminal_model"], metrics[baseline]["terminal_model"])
    summary = dict(partial=partial, manifest_sha256=fingerprint, start_metrics=start_metrics, arms=metrics,
                   missing_arms=[name for name in c.ARMS if name not in metrics],
                   scope="Synthetic 12.5 m grid, fixed true density, fixed train/holdout split.",
                   spectral_basis="orthonormal 2-D DCT-II, radial cycles/m, DC in longest wavelength band",
                   scales=PLOT)

    out.mkdir(parents=True, exist_ok=False)
    grid = models["x_m"]/1000, models["z_m"]/1000
    multiscale_maps(out, models, states, grid, partial)
    terminal_maps(out, fields, grid, partial)
    profiles(out, fields, grid)
    model_history(out, summary)
    residual_history(out, runs)
    event_history(out, runs)
    optim_history(out, runs)
    c.save_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--input-dirs", type=c.checked_path, nargs="+")
    parser.add_argument("--output-dir", type=c.checked_path)
    args = parser.parse_args()
    if args.partial and (not args.input_dirs or args.output_dir is None):
        parser.error("partial 需要明确指定输入和隔离图件目录")
    inputs = args.input_dirs or [c.ROOT / "results" / arm for arm in c.ARMS]
    out = args.output_dir or (c.ROOT / "figures" / "formal")
    summary = (out / "comparison_summary.json") if args.partial else (c.ROOT / "results/comparison_summary.json")
    if summary.exists():
        raise FileExistsError(summary)
    comparison(inputs, out, summary, args.partial)


if __name__ == "__main__":
    main()
