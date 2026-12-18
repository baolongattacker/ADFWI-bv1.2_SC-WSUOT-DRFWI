"""汇总 Stage 0 两组受控实验与初模 / 昨晚 full_ws_v2_11hz @ step 90 & 160 的对比结果。

输出：
- results/stage0_summary.csv
- results/stage0_summary.json（含 3 条验证门禁明细）
- results/01_stage0_trajectories.png
- results/02_stage0_velocity_and_residual.png
- results/03_stage0_profiles_and_holdout.png
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stage0_common import (  # noqa: E402
    HOLD,
    LEFT_HOLD,
    OVERNIGHT_WS_DIR,
    RESULTS,
    RUNS,
    now,
)
from stage0_metrics import DEPTH, inputs_12p5m, measure, measure_left_depth, refine  # noqa: E402
from workflow.data_io import read_json, require, save_json, sha256  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GATE_DEEP_LEFT_MAX = 647.1
GATE_SEDIMENT_MAX = 450.0
GATE_CORE_MAX = 340.0

COLORS = {
    "truth": "#111111",
    "initial": "#7f7f7f",
    "overnight_90": "#9467bd",
    "overnight_160": "#2b2b2b",
    "s0_l2_strip": "#c55224",
    "s0_ws_v2_strip": "#14699d",
}


def finish(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def flatten_row(label, source, stage, entry, left_depth):
    row = dict(
        label=label,
        source=source,
        stage=stage,
        update=int(entry["update"]),
        path_rms=float(entry.get("path_rms", 0.0)),
        net_rms=float(entry["net_rms"]),
        long_rmse=float(entry["long_rmse"]),
        parseval_m2_s2=float(entry["parseval_m2_s2"]),
    )
    for k in ("sediment", "core", "deep", "deep_left", "deep_center", "deep_right", "high", "low"):
        st = entry["regions"][k]
        row[f"regions_{k}_rmse"] = float(st["rmse"])
        row[f"regions_{k}_bias"] = float(st["bias"])
    for k in DEPTH:
        st = entry["depth"][k]
        row[f"depth_{k}_rmse"] = float(st["rmse"])
        row[f"depth_{k}_bias"] = float(st["bias"])
    for k in ("all", "overburden_0p45_2p0", "mid_2p0_2p5", "deep_2p5_3p5"):
        st = left_depth[k]
        row[f"left_{k}_rmse"] = float(st["rmse"])
        row[f"left_{k}_bias"] = float(st["bias"])
    for k in DEPTH:
        st = left_depth["layers"][k]
        row[f"left_depth_{k}_rmse"] = float(st["rmse"])
        row[f"left_depth_{k}_bias"] = float(st["bias"])
    for k, v in entry["dct"].items():
        row[f"dct_{k}"] = float(v)

    holdout = entry.get("holdout", {})
    for band in ("band_8p5", "band_15"):
        bv = holdout.get(band)
        if bv is None:
            row[f"{band}_relative_l2"] = ""
            row[f"{band}_ws_duot"] = ""
            row[f"{band}_left4_mean_relative_l2"] = ""
            for s in HOLD:
                row[f"{band}_relative_l2_{s}"] = ""
                row[f"{band}_ws_duot_{s}"] = ""
        else:
            row[f"{band}_relative_l2"] = float(bv["relative_l2"])
            row[f"{band}_ws_duot"] = float(bv["ws_duot"])
            by_idx = {int(x["index_0based"]): x for x in bv["per_shot"]}
            row[f"{band}_left4_mean_relative_l2"] = float(np.mean([by_idx[s]["relative_l2"] for s in LEFT_HOLD]))
            for s in HOLD:
                row[f"{band}_relative_l2_{s}"] = float(by_idx[s]["relative_l2"])
                row[f"{band}_ws_duot_{s}"] = float(by_idx[s]["ws_duot"])
    return row


def evaluate_gates(entry, ref_90, ref_160):
    dl = float(entry["regions"]["deep_left"]["rmse"])
    sed = float(entry["regions"]["sediment"]["rmse"])
    core = float(entry["regions"]["core"]["rmse"])

    g1 = dict(
        name="deep_left_no_explosion",
        criterion=f"deep_left RMSE < {GATE_DEEP_LEFT_MAX} m/s",
        value=dl,
        threshold=GATE_DEEP_LEFT_MAX,
        passed=bool(dl < GATE_DEEP_LEFT_MAX),
    )
    g2 = dict(
        name="sediment_and_core",
        criterion=f"sediment < {GATE_SEDIMENT_MAX} m/s and core < {GATE_CORE_MAX} m/s",
        sediment=sed,
        core=core,
        sediment_threshold=GATE_SEDIMENT_MAX,
        core_threshold=GATE_CORE_MAX,
        passed=bool(sed < GATE_SEDIMENT_MAX and core < GATE_CORE_MAX),
    )

    cur_by = {int(x["index_0based"]): float(x["relative_l2"]) for x in entry["holdout"]["band_8p5"]["per_shot"]}
    r90_by = {int(x["index_0based"]): float(x["relative_l2"]) for x in ref_90["holdout"]["band_8p5"]["per_shot"]}
    r160_by = {int(x["index_0based"]): float(x["relative_l2"]) for x in ref_160["holdout"]["band_8p5"]["per_shot"]}
    per_shot = {}
    for s in LEFT_HOLD:
        per_shot[str(s)] = dict(
            value=cur_by[s],
            overnight_90=r90_by[s],
            overnight_160=r160_by[s],
            delta_vs_90=cur_by[s] - r90_by[s],
            delta_vs_160=cur_by[s] - r160_by[s],
            better_than_90=bool(cur_by[s] < r90_by[s]),
            better_than_160=bool(cur_by[s] < r160_by[s]),
        )
    mean_cur = float(np.mean([cur_by[s] for s in LEFT_HOLD]))
    mean_90 = float(np.mean([r90_by[s] for s in LEFT_HOLD]))
    mean_160 = float(np.mean([r160_by[s] for s in LEFT_HOLD]))
    all_better_90 = all(per_shot[str(s)]["better_than_90"] for s in LEFT_HOLD)
    all_better_160 = all(per_shot[str(s)]["better_than_160"] for s in LEFT_HOLD)
    g3 = dict(
        name="left_holdout_8p5_improved",
        criterion="idx 3/10/17/24 band_8p5 relative L2 improved vs overnight step 90 & 160",
        left4_mean=mean_cur,
        overnight_90_left4_mean=mean_90,
        overnight_160_left4_mean=mean_160,
        mean_delta_vs_90=mean_cur - mean_90,
        mean_delta_vs_160=mean_cur - mean_160,
        all_4_better_than_90=all_better_90,
        all_4_better_than_160=all_better_160,
        per_shot=per_shot,
        passed=bool(all_better_90 and all_better_160),
    )
    return dict(
        gate_1_deep_left=g1,
        gate_2_sediment_core=g2,
        gate_3_left_holdout_8p5=g3,
        all_passed=bool(g1["passed"] and g2["passed"] and g3["passed"]),
    )


def make_plots(out_dir, truth, start, ov_160, vp_l2, vp_ws, tr_ov, tr_l2, tr_ws, init_eval, ov_90, ov_160_eval, ev_l2, ev_ws):
    # 1. 01_stage0_trajectories.png
    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True, layout="constrained")
    specs = [
        ("sediment", "Sediment\nRMSE (m/s)", GATE_SEDIMENT_MAX),
        ("core", "Core\nRMSE (m/s)", GATE_CORE_MAX),
        ("deep", "Deep\nRMSE (m/s)", None),
        ("deep_left", "Deep-left\nRMSE (m/s)", GATE_DEEP_LEFT_MAX),
        ("long_rmse", ">400 m DCT\nRMSE (m/s)", None),
    ]
    tr_ov_120 = [r for r in tr_ov if int(r["update"]) <= 120]
    for ax, (key, ylabel, gate_val) in zip(axes, specs, strict=True):
        def extract(rows):
            return [r["long_rmse"] if key == "long_rmse" else r["regions"][key]["rmse"] for r in rows]

        ax.plot([r["update"] for r in tr_ov_120], extract(tr_ov_120), ls="--", lw=1.6,
                color=COLORS["overnight_160"], alpha=0.8, label="Overnight full_ws_v2_11hz (steps 0–120)")
        ax.plot([r["update"] for r in tr_l2], extract(tr_l2), lw=1.8,
                color=COLORS["s0_l2_strip"], label="s0_l2_strip (1.5–4.5 Hz L2 peak)")
        ax.plot([r["update"] for r in tr_ws], extract(tr_ws), lw=2.0,
                color=COLORS["s0_ws_v2_strip"], label="s0_ws_v2_strip (1.5–4.5 Hz WS-dUOT v2 + Hybrid)")
        ax.axvline(60, ls=":", color=".35", lw=1.1)
        if gate_val is not None:
            ax.axhline(gate_val, ls="-.", color="#2ca02c", lw=1.1, alpha=0.8)
            ax.text(119.2, gate_val, f" Gate {gate_val:g} m/s", ha="right", va="bottom",
                    fontsize=8, color="#2ca02c", weight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.18)
    y0_top = axes[0].get_ylim()[1]
    axes[0].text(30, y0_top, "Stage 0a (≤6 km)", ha="center", va="bottom", fontsize=9, color=".3")
    axes[0].text(90, y0_top, "Stage 0b (≤11 km)", ha="center", va="bottom", fontsize=9, color=".3")
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="outside lower center", ncol=3, fontsize=8.8, frameon=True)
    fig.suptitle("Stage 0 Verification: 120-step Model RMSE Evolution on 12.5 m Grid", fontsize=13)
    axes[-1].set_xlabel("Accepted updates")
    axes[-1].set_xlim(0, 120)
    finish(fig, out_dir, "01_stage0_trajectories.png")

    # 2. 02_stage0_velocity_and_residual.png (双色标严格分离无重叠)
    models = [truth, start, ov_160, vp_l2, vp_ws]
    labels = [
        "Truth",
        "Linear initial",
        "Overnight full_ws_v2_11hz @ 160",
        "s0_l2_strip @ 120",
        "s0_ws_v2_strip @ 120",
    ]
    residuals = [m - truth for m in models[1:]]
    eval_list = [init_eval, ov_160_eval, ev_l2["stages"][-1], ev_ws["stages"][-1]]
    vmin = min(float(m.min()) for m in models)
    vmax = max(float(m.max()) for m in models)
    rlim = max(float(np.abs(r).max()) for r in residuals)
    extent = (-0.00625, 17.00625, 3.50625, -0.00625)

    fig = plt.figure(figsize=(19, 12.5), layout="constrained")
    gs = fig.add_gridspec(6, 2, height_ratios=[1, 1, 1, 1, 1, 0.14], wspace=0.06, hspace=0.18)
    im_vel = im_res = None
    for row_idx, (m, lbl) in enumerate(zip(models, labels, strict=True)):
        ax = fig.add_subplot(gs[row_idx, 0])
        im_vel = ax.imshow(m, extent=extent, interpolation="nearest", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(lbl, loc="left", fontsize=11)
        ax.set_ylabel("Depth (km)")
        if row_idx == 4:
            ax.set_xlabel("Distance (km)")
        else:
            ax.tick_params(labelbottom=False)

    header = fig.add_subplot(gs[0, 1])
    header.axis("off")
    header.text(0.02, 0.66, "Full-Marmousi2 Stage 0  /  1.5–4.5 Hz", fontsize=20, weight="bold")
    header.text(0.02, 0.36, "25 m (32-cell CPML) → 12.5 m bilinear handoff   •   72 train / 12 holdout", fontsize=12.5)
    header.text(0.02, 0.12, "Stage 0a: ≤6 km, 75×150 m smooth (60 steps)  →  Stage 0b: ≤11 km, 50×100 m smooth (60 steps)", fontsize=11, color=".3")

    for k, (res, lbl, ev) in enumerate(zip(residuals, labels[1:], eval_list, strict=True)):
        row_idx = k + 1
        ax = fig.add_subplot(gs[row_idx, 1])
        im_res = ax.imshow(res, extent=extent, interpolation="nearest", cmap="RdBu_r", vmin=-rlim, vmax=rlim)
        reg = ev["regions"]
        ax.set_title(
            f"{lbl} − truth   (sed={reg['sediment']['rmse']:.1f}, core={reg['core']['rmse']:.1f}, "
            f"deep_left={reg['deep_left']['rmse']:.1f} m/s)",
            loc="left",
            fontsize=10.5,
        )
        ax.tick_params(labelleft=False)
        if row_idx == 4:
            ax.set_xlabel("Distance (km)")
        else:
            ax.tick_params(labelbottom=False)

    cax_vel = fig.add_subplot(gs[5, 0])
    cax_res = fig.add_subplot(gs[5, 1])
    fig.colorbar(im_vel, cax=cax_vel, orientation="horizontal", label="Vp (m/s)")
    fig.colorbar(im_res, cax=cax_res, orientation="horizontal", label="Signed residual Vp − truth (m/s)")
    finish(fig, out_dir, "02_stage0_velocity_and_residual.png")

    # 3. 03_stage0_profiles_and_holdout.png
    fig = plt.figure(figsize=(16, 10.5), layout="constrained")
    sub_top, sub_bot = fig.subfigures(2, 1, height_ratios=[1.15, 0.95], hspace=0.06)

    axes_p = sub_top.subplots(1, 4, sharey=True, sharex=True)
    z_km = np.arange(281) * 0.0125
    prof_items = [
        (truth, "Truth", COLORS["truth"], "-", 1.5),
        (start, "Initial", COLORS["initial"], "-", 1.1),
        (ov_160, "Overnight @ 160", COLORS["overnight_160"], "--", 1.3),
        (vp_l2, "s0_l2_strip @ 120", COLORS["s0_l2_strip"], "-", 1.5),
        (vp_ws, "s0_ws_v2_strip @ 120", COLORS["s0_ws_v2_strip"], "-", 1.6),
    ]
    for ax, x_km in zip(axes_p, [3.0, 6.5, 10.5, 14.0], strict=True):
        ix = round(x_km * 80)
        for m, lbl, col, ls, lw in prof_items:
            ax.plot(m[:, ix], z_km, label=lbl, color=col, ls=ls, lw=lw)
        ax.set_title(f"x = {x_km:g} km", fontsize=11)
        ax.set_xlabel("Vp (m/s)")
        ax.grid(alpha=0.2)
    axes_p[0].set_ylim(3.5, 0.0)
    axes_p[0].set_ylabel("Depth (km)")
    axes_p[0].legend(fontsize=8, loc="lower left")
    sub_top.suptitle("Vertical Vp Profiles (12.5 m grid)", fontsize=12.5)

    axes_h = sub_bot.subplots(1, 2)
    hold_items = [
        (init_eval, "Initial", COLORS["initial"], ":", "s"),
        (ov_90, "Overnight @ 90", COLORS["overnight_90"], "--", "^"),
        (ov_160_eval, "Overnight @ 160", COLORS["overnight_160"], "--", "v"),
        (ev_l2["stages"][-1], "s0_l2_strip @ 120", COLORS["s0_l2_strip"], "-", "o"),
        (ev_ws["stages"][-1], "s0_ws_v2_strip @ 120", COLORS["s0_ws_v2_strip"], "-", "o"),
    ]
    for ax, metric, title in zip(
        axes_h,
        ["relative_l2", "ws_duot"],
        ["band_8p5 (2.5–8.5 Hz) 12-shot Holdout Relative L2", "band_8p5 (2.5–8.5 Hz) 12-shot Holdout WS-dUOT (s²)"],
        strict=True,
    ):
        ax.axvspan(HOLD[0] - 2.0, HOLD[3] + 2.0, color="#ffe8cc", alpha=0.5, label="Left zone (idx 3/10/17/24)")
        for ev, lbl, col, ls, mk in hold_items:
            hv = ev.get("holdout", {}).get("band_8p5")
            if hv is None:
                continue
            vals = [s[metric] for s in hv["per_shot"]]
            ax.plot(HOLD, vals, linestyle=ls, marker=mk, ms=5, lw=1.6, color=col,
                    label=f"{lbl} ({hv[metric]:.4g})")
        ax.set_xticks(HOLD)
        ax.set_xlabel("Holdout shot index (0-based)")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="best")
    axes_h[0].set_ylabel("Relative L2")
    axes_h[1].set_ylabel("WS-dUOT (s²)")
    finish(fig, out_dir, "03_stage0_profiles_and_holdout.png")


def summarize(runs_dir=RUNS, out_dir=RESULTS, overnight_dir=OVERNIGHT_WS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    truth, start, bounds = inputs_12p5m()

    ev_ws = read_json(runs_dir / "s0_ws_v2_strip/stage0_eval.json")
    ev_l2 = read_json(runs_dir / "s0_l2_strip/stage0_eval.json")
    for arm, ev in (("s0_ws_v2_strip", ev_ws), ("s0_l2_strip", ev_l2)):
        tp = runs_dir / arm / "trajectory.jsonl"
        require(ev["arm"] == arm and sha256(tp) == ev["trajectory_sha256"], f"{arm} 轨迹指纹不符")
        require(len(ev["stages"]) == 2, f"{arm} 阶段数异常")

    tr_ws = [json.loads(line) for line in (runs_dir / "s0_ws_v2_strip/trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tr_l2 = [json.loads(line) for line in (runs_dir / "s0_l2_strip/trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(tr_ws) == 121 and len(tr_l2) == 121, f"轨迹长度异常: ws={len(tr_ws)}, l2={len(tr_l2)}")

    vp_ws_120 = np.load(runs_dir / "s0_ws_v2_strip/handoff_stage0_to_12p5m.npy", allow_pickle=False)
    vp_l2_120 = np.load(runs_dir / "s0_l2_strip/handoff_stage0_to_12p5m.npy", allow_pickle=False)
    vp_ws_60 = np.load(runs_dir / "s0_ws_v2_strip/handoff_stage0a_to_12p5m.npy", allow_pickle=False)
    vp_l2_60 = np.load(runs_dir / "s0_l2_strip/handoff_stage0a_to_12p5m.npy", allow_pickle=False)
    require(measure(vp_ws_120, truth, start)["regions"] == tr_ws[-1]["regions"], "ws 终模与轨迹不符")
    require(measure(vp_l2_120, truth, start)["regions"] == tr_l2[-1]["regions"], "l2 终模与轨迹不符")

    # 读取昨晚 full_ws_v2_11hz 对照（只读）
    ov_eval = read_json(overnight_dir / "full_eval.json")
    ov_90 = ov_eval["stages"][0]
    ov_160_eval = ov_eval["stages"][1]
    require(int(ov_90["update"]) == 90 and int(ov_160_eval["update"]) == 160, "昨晚基线阶段步数异常")
    tr_ov = [json.loads(line) for line in (overnight_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    with np.load(overnight_dir / "part1_25m/artifacts/stage_models/stage_1a_low.npz", allow_pickle=False) as d90:
        ov_90_vp = refine(d90["vp"], truth, bounds)
    ov_160_vp = np.load(overnight_dir / "handoff_25m_to_12p5m.npy", allow_pickle=False)

    init_eval = ev_ws["initial"]
    ld_init = measure_left_depth(start, truth)
    ld_ov90 = measure_left_depth(ov_90_vp, truth)
    ld_ov160 = measure_left_depth(ov_160_vp, truth)
    ld_l2_60 = measure_left_depth(vp_l2_60, truth)
    ld_l2_120 = measure_left_depth(vp_l2_120, truth)
    ld_ws_60 = measure_left_depth(vp_ws_60, truth)
    ld_ws_120 = measure_left_depth(vp_ws_120, truth)

    rows = [
        flatten_row("initial", "shared", "initial", init_eval, ld_init),
        flatten_row("overnight_ws_90", "full_ws_v2_11hz", ov_90["stage"], ov_90, ld_ov90),
        flatten_row("overnight_ws_160", "full_ws_v2_11hz", ov_160_eval["stage"], ov_160_eval, ld_ov160),
        flatten_row("s0_l2_strip_60", "s0_l2_strip", ev_l2["stages"][0]["stage"], ev_l2["stages"][0], ld_l2_60),
        flatten_row("s0_l2_strip_120", "s0_l2_strip", ev_l2["stages"][1]["stage"], ev_l2["stages"][1], ld_l2_120),
        flatten_row("s0_ws_v2_strip_60", "s0_ws_v2_strip", ev_ws["stages"][0]["stage"], ev_ws["stages"][0], ld_ws_60),
        flatten_row("s0_ws_v2_strip_120", "s0_ws_v2_strip", ev_ws["stages"][1]["stage"], ev_ws["stages"][1], ld_ws_120),
    ]

    csv_path = out_dir / "stage0_summary.csv"
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    with csv_tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    csv_tmp.replace(csv_path)

    gates_ws = evaluate_gates(ev_ws["stages"][1], ov_90, ov_160_eval)
    gates_l2 = evaluate_gates(ev_l2["stages"][1], ov_90, ov_160_eval)

    summary = dict(
        completed=now(),
        gates_primary_s0_ws_v2_strip=gates_ws,
        gates_baseline_s0_l2_strip=gates_l2,
        table=rows,
        arms=dict(s0_ws_v2_strip=ev_ws, s0_l2_strip=ev_l2),
        overnight_reference=dict(
            source=str(overnight_dir),
            step_90=dict(ov_90, left_depth=ld_ov90),
            step_160=dict(ov_160_eval, left_depth=ld_ov160),
        ),
    )
    save_json(out_dir / "stage0_summary.json", summary)

    make_plots(
        out_dir,
        truth,
        start,
        ov_160_vp,
        vp_l2_120,
        vp_ws_120,
        tr_ov,
        tr_l2,
        tr_ws,
        init_eval,
        ov_90,
        ov_160_eval,
        ev_l2,
        ev_ws,
    )
    print(f"{now()} Summary generated in {out_dir}", flush=True)
    print("  Primary gates (s0_ws_v2_strip):", json.dumps(gates_ws, indent=2), flush=True)
    print("  Baseline gates (s0_l2_strip):", json.dumps(gates_l2, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    parser.add_argument("--out-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    summarize(runs_dir=args.runs_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
