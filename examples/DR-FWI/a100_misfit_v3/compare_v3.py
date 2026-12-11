"""统一色标汇总 V2 四组与可用的 V3 接力结果。"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as c
from diagnose_v3 import regional_model_metrics, split_model_error

FIXED = "fixed_hybrid"
TITLES = dict(l2="V2 L2", ws_rho040="V2 WS", ws_to_l2="V2 WS → L2", ws_hybrid_2d="V2 Hybrid",
              fixed_hybrid="V3 fixed Hybrid", initial="Initial", true="True")
BASE_STEP = c.CONFIG["source_v2"]["start_step"]


def save_figure(fig, output, filename):
    fig.savefig(output / filename, dpi=200)
    plt.close(fig)


def spatial_panels(output, filename, fields, x, z, cmap, limits, label):
    fig, axes = plt.subplots((len(fields) + 1) // 2, 2, figsize=(12, 2.8 * ((len(fields) + 1) // 2)),
                             squeeze=False, layout="constrained")
    for ax, (name, field) in zip(axes.flat, fields.items()):
        image = ax.pcolormesh(x, z, field, shading="nearest", cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set(title=TITLES[name], xlabel="Distance (km)", ylabel="Depth (km)",
               ylim=(z[-1], z[0]), aspect="equal")
    for ax in list(axes.flat)[len(fields):]:
        ax.set_axis_off()
    fig.colorbar(image, ax=axes, label=label, extend="both", shrink=.82)
    save_figure(fig, output, filename)


def comparison(output, fixed_dir, diagnostics):
    data = c.load_frozen()
    archive = c.read_json(c.V2_DIR / "comparison_summary.json")
    groups = dict(archive["arms"])
    models = {name: data.models[name] for name in groups}
    fixed_summary = fixed_dir / "summary.json"
    if fixed_summary.is_file():
        groups[FIXED] = c.read_json(fixed_summary)
        models[FIXED] = np.load(fixed_dir / "vp_final.npy")
    if not all(field.shape == data.model["vp_true"].shape and np.isfinite(field).all() for field in models.values()):
        raise ValueError("比较终模的形状或有限性异常")
    geo = data.model
    truth, initial = geo["vp_true"], geo["vp_init"]
    x, z = geo["x_m"] / 1000, geo["z_m"] / 1000
    sediment, _ = c.masks(data)
    rows, regional = [], {}
    mcfg = c.v2.CONFIG["model"]
    for name, velocity in models.items():
        regional[name] = regional_model_metrics(velocity, truth, initial, geo["x_m"], geo["z_m"], sediment)
        _, _, spectral = split_model_error(velocity, truth, mcfg["water_rows"], mcfg["dz_m"], mcfg["dx_m"],
                                           c.DIAG["spectral_separation_sigma_m"])
        local = regional[name]["regions"]
        final = groups[name]
        rows.append(dict(arm=name, step=final["history"][-1]["step"] + (BASE_STEP if name == FIXED else 0),
                         sediment_rmse_m_s=final["final_metrics"]["sediment_rmse_m_s"],
                         deep_rmse_m_s=final["final_metrics"]["deep_rmse_m_s"],
                         holdout_scattered_relative_l2=final["final_metrics"]["holdout_raw_relative_l2"],
                         sediment_bias_m_s=local["all_sediment"]["bias_m_s"],
                         final_j_ws=final["final_objective"]["j_ws"],
                         final_j_l2=final["final_objective"]["j_l2"],
                         **spectral))
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    event_file = diagnostics / "event_matching" / "summary.json"
    c.v2.save_json(output / "summary.json", dict(arms=rows, regional=regional,
                                                p0_event_results=c.read_json(event_file) if event_file.is_file() else None))

    spatial_panels(output, "velocity_comparison.png", {"true": truth, "initial": initial, **models},
                   x, z, "viridis", (1500, 4700), "Vp (m/s)")
    spatial_panels(output, "residual_comparison.png", {name: velocity - truth for name, velocity in models.items()},
                   x, z, "RdBu_r", (-800, 800), "Vp error (m/s)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, (key, title) in zip(axes, (("sediment_rmse_m_s", "Sediment RMSE (m/s)"),
                                     ("deep_rmse_m_s", "Deep RMSE (m/s)"),
                                     ("holdout_raw_relative_l2", "Holdout scattered relative L2"))):
        for name, group in groups.items():
            shift = BASE_STEP if name == FIXED else 0
            history = [(row["step"] + shift, row[key]) for row in group["history"] if key in row]
            ax.plot(*zip(*history), label=TITLES[name])
        if FIXED in groups:
            ax.axvline(BASE_STEP, linestyle="--", color=".45", label="Adam restart")
        ax.set(xlabel="Update step", ylabel=title)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    save_figure(fig, output, "convergence.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 5), layout="constrained")
    for ax, location in zip(axes, (1.5, 3.75, 6.0)):
        ix = np.argmin(np.abs(x - location))
        for name, field in {"true": truth, "initial": initial, **models}.items():
            ax.plot(field[:, ix], z, label=TITLES[name])
        ax.set(title=f"x = {x[ix]:g} km", xlabel="Vp (m/s)", ylabel="Depth (km)", ylim=(z[-1], z[0]))
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    save_figure(fig, output, "velocity_profiles.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    blocks = list(regional[next(iter(regional))]["regions"])[1:13]
    positions = np.arange(len(blocks))
    for name, field in regional.items():
        axes[0].plot(positions, [field["regions"][region]["rmse_m_s"] for region in blocks], ".-", label=TITLES[name])
        axes[1].plot(field["rmse_by_depth_m_s"], np.array(field["depth_m"]) / 1000, label=TITLES[name])
    axes[0].set_xticks(positions, [label.replace("/", "\n") for label in blocks], rotation=45)
    axes[0].set(xlabel="Depth band / lateral band (m)", ylabel="RMSE (m/s)")
    axes[1].set(xlabel="RMSE (m/s)", ylabel="Depth (km)", ylim=(z[-1], geo["z_m"][mcfg["water_rows"]] / 1000))
    axes[1].legend(fontsize=8)
    save_figure(fig, output, "regional_model_error.png")

    fig, (ax_rms, ax_cross) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    positions = np.arange(len(rows))
    ax_rms.bar(positions - .17, [row["low_rmse_m_s"] for row in rows], .34, label="Low")
    ax_rms.bar(positions + .17, [row["high_rmse_m_s"] for row in rows], .34, label="High")
    ax_cross.bar(positions, [row["cross_energy_fraction"] for row in rows])
    for ax in (ax_rms, ax_cross):
        ax.set_xticks(positions, [TITLES[row["arm"]] for row in rows], rotation=25)
    ax_rms.set_ylabel("Sediment RMSE (m/s)")
    ax_cross.set_ylabel("Cross term / total squared error")
    ax_rms.legend()
    save_figure(fig, output, "wavenumber_error.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    hybrid = groups[c.HYBRID]
    for key, label in (("j_ws", "WS"), ("j_l2", "L2")):
        history = [(row["objective_model_step"], row[key]) for row in hybrid["history"] if key in row]
        history.append((BASE_STEP, hybrid["final_objective"][key]))
        axes[0].plot(*zip(*history), label=f"{label} V2")
        if FIXED in groups:
            updates = [row for row in groups[FIXED]["history"] if "post" in row]
            axes[0].plot([BASE_STEP] + [row["step"] + BASE_STEP for row in updates],
                         [updates[0]["pre"][key]] + [row["post"][key] for row in updates],
                         "--", label=f"{label} V3")
    for name in (c.HYBRID, FIXED):
        if name in groups:
            shift = BASE_STEP if name == FIXED else 0
            updates = groups[name]["history"][1:]
            axes[1].plot([row["step"] + shift for row in updates],
                         [row["delta_v_rms"] if name == FIXED else row["step_guard"]["rms_m_s"] for row in updates],
                         label=TITLES[name])
    for ax in axes:
        if FIXED in groups:
            ax.axvline(BASE_STEP, linestyle="--", color=".45", label="Adam restart")
        ax.set_xlabel("Update step")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Objective component")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("Actual update RMS (m/s)")
    save_figure(fig, output, "optimization_diagnostics.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-dir", type=Path, default=c.ROOT / "results" / FIXED)
    parser.add_argument("--diagnostics-dir", type=Path, default=c.ROOT / "diagnostics")
    parser.add_argument("--output-dir", type=Path, default=c.ROOT / "figures")
    args = parser.parse_args()
    with c.new_output(args.output_dir) as output:
        comparison(output, args.fixed_dir, args.diagnostics_dir)


if __name__ == "__main__":
    main()
