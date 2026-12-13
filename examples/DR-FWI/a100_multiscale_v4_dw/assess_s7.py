"""以已保存的接受步与统一验证指标验收 DW-S7，并生成可核对的轨迹。"""

import argparse
import statistics

import common as c


def assess(root, figures):
    expected = {"hybrid_to_multiscale_l2": 10, "l2_to_multiscale_l2": 3}
    _, fingerprint, settings = c.validated_manifest()
    plots = sorted(figures.glob("*.png"))
    compare = c.read_json(figures / "comparison_summary.json")
    expected_plots = {
        "multiscale_residual_comparison", "multiscale_velocity_comparison", "deep_zoom_comparison",
        "final_velocity_comparison", "velocity_profiles", "holdout_residual_history",
        "cycle_skip_history", "optimization_diagnostics",
    }
    files_passed = (len(plots) == 10 and expected_plots <= {p.stem for p in plots}
                    and all(p.stat().st_size > 8 and p.open("rb").read(8) == b"\x89PNG\r\n\x1a\n"
                            for p in plots))
    arms = {}
    for arm, cap in expected.items():
        summary = c.read_json(root / arm / "summary.json")
        if (summary["manifest_sha256"] != fingerprint or summary["completed_steps"] != cap
                or summary["arm"] != arm or compare["manifest_sha256"] != fingerprint):
            raise ValueError(f"{arm} 的冻结版本或接受步数不一致")
        history = summary["history"]
        snapshots = {item["step"]: item for item in summary["boundaries"]}
        indexed = {row["step"]: row for row in history}
        trajectory = []
        for step in (0, 1, cap):
            values = snapshots[step]
            regions = values["model_metrics"]["regions"]
            trajectory.append(dict(
                step=step, train_loss=history[0]["pre_loss"] if step == 0 else indexed[step]["post_loss"],
                band_holdout_relative_l2=values["holdout_relative_l2"],
                broadband_holdout_relative_l2=values["broadband_holdout_relative_l2"],
                sediment_rmse_m_s=regions["sediment"]["rmse_m_s"], core_rmse_m_s=regions["core"]["rmse_m_s"],
                deep_rmse_m_s=regions["deep"]["rmse_m_s"],
            ))
        note = summary["calibrations"]["stage_2a"]
        first = history[0]
        trajectory_metrics = [key for key in trajectory[0] if key != "step"]
        trends = {key: dict(net_change=trajectory[-1][key] - trajectory[0][key],
                            sampled_monotonic=all(a[key] >= b[key] for a, b in zip(trajectory, trajectory[1:])))
                  for key in trajectory_metrics}
        scientific_passed = (all(trends[key]["net_change"] < 0 and trends[key]["sampled_monotonic"]
                                 for key in trajectory_metrics if key != "deep_rmse_m_s")
                             and all(row["post_loss"] < row["pre_loss"] for row in history))
        numerical_passed = (
            summary["peak_memory_fraction"] < settings["memory_fraction_limit"]
            and max(row["water_update_max_abs_m_s"] for row in history) == 0
            and first["retries"] == 0 and first["post_loss"] < first["pre_loss"]
            and abs(first["step_rms_m_s"] - 2.0) <= c.OPT["first_rms_rel_tol"] * 2.0
            and bool(summary["model_metrics"]["wavelength_rmse_m_s"])
        )
        arms[arm] = dict(trajectory=trajectory, accepted_steps=cap, trends=trends,
                         first_step=note, retries=sum(row["retries"] for row in history),
                         peak_memory_fraction=summary["peak_memory_fraction"],
                         water_max_abs_update_m_s=max(row["water_update_max_abs_m_s"] for row in history),
                         mean_seconds_per_step=statistics.mean(row["seconds"] for row in history),
                         numerical_passed=numerical_passed, scientific_passed=scientific_passed)
    # L2 三步是入口和零回退验证，恢复趋势门禁针对 Hybrid 十步。
    engineering_passed = files_passed and all(row["numerical_passed"] for row in arms.values())
    passed = engineering_passed and arms["hybrid_to_multiscale_l2"]["scientific_passed"]
    c.save_json(root / "assessment.json", dict(passed=passed, engineering_passed=engineering_passed,
                figures_passed=files_passed, figures=[p.name for p in plots],
                manifest_sha256=fingerprint, arms=arms))
    return 0 if passed else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=c.checked_path)
    parser.add_argument("figures", type=c.checked_path)
    args = parser.parse_args()
    raise SystemExit(assess(args.root, args.figures))
