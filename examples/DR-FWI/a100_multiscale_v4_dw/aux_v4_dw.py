"""AUX 环境中的 V4 滤波、DCT 和 V3/V4 事件诊断。输入输出均为文件。"""

import argparse
from pathlib import Path
import sys

import numpy as np
import scipy

import common as c


def freeze_bands(work):
    legacy = c.legacy_module("common")
    prepare = c.legacy_module("prepare_v4")
    models = c.read_npz(c.FROZEN / "models_and_geometry.npz")
    reference = c.read_npz(c.FROZEN / "observed_master.npz")["scattered"]
    candidate = c.read_npz(work / "candidate_master.npz")["scattered"]
    taper = c.record_taper()[None, :, None]
    pml_limit, replay_limit = c.CONFIG["qc"]["pml_limit"], c.CONFIG["qc"]["replay_limit"]
    results = {}
    for stage in c.STAGES:
        band = stage["file"]
        freq = stage["band_hz"]
        observed, filtered_candidate = np.empty_like(reference), np.empty_like(candidate)
        for start in range(0, len(reference), 4):
            sl = slice(start, start + 4)
            observed[sl] = taper * legacy.bandpass(reference[sl], freq, axis=1)
            filtered_candidate[sl] = taper * legacy.bandpass(candidate[sl], freq, axis=1)
        data = c.read_npz(work / f"{band}.npz")
        metrics = prepare.shot_energy_metrics(filtered_candidate, observed, models)
        replay = prepare.shot_energy_metrics(taper * data["replay"], filtered_candidate, models)
        total = c.relative_l2(taper * data["replay"], observed)
        pml = [metrics["overall"][name]["relative_l2"] for name in ("global_domain", "far_offset", "late")]
        replay_global = replay["overall"]["global_domain"]["relative_l2"]
        passed = max(pml) < pml_limit and replay_global < replay_limit
        results[band] = dict(passed=passed, pml_max_relative_l2=max(pml), pml_target_passed=max(pml) < .005,
                             replay_global_relative_l2=replay_global, total_replay_vs_obs_relative_l2=total,
                             pml=metrics, replay=replay)
        c.save_npz(c.FROZEN / "bands" / f"{band}.npz", wavelet=data["wavelet"],
                   obs=observed, direct=data["direct"])
    c.save_json(work / "band_qc.json", dict(bands=results, pml_limit=pml_limit,
                replay_limit=replay_limit, nshots=len(reference),
                auxiliary=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__)))


def diagnostics(job_dir, output):
    events = c.legacy_module("event_diagnostics")
    models = c.read_npz(c.FROZEN / "models_and_geometry.npz")
    manifest = c.read_json(c.FROZEN / "manifest.json")
    holdout = np.arange(len(models["source_x_train"]), len(models["source_x"]))
    broad = c.load_band(c.STAGES[-1])["obs"][holdout]
    catalog, envelope, peak = events.catalog_for_holdout(broad, manifest)
    c.save_npz(output / "holdout_catalog.npz", catalog=catalog, f_peak_hz=peak,
               holdout_shot_indices=holdout, holdout_source_x_m=models["source_x"][holdout] * c.DX,
               status_labels=np.array(list(events.EVENT_CODES)))
    requests = c.read_json(job_dir / "requests.json")
    answers = []
    for row in requests["boundaries"]:
        pending = row.get("pending")
        if pending:
            data = c.read_npz(c.checked_path(c.ROOT / pending))
            event_report, arrays = events.matched_holdout(catalog, envelope, data["prediction"], peak)
            path = c.checked_path(c.ROOT / row["event_file"])
            c.save_npz(path, **arrays)
            row = {key: val for key, val in row.items() if key != "pending"}
            row.update(event_matching=event_report, model_metrics=c.model_metrics(data["vp"], models, spectrum=True))
        answers.append(row)
    terminal = np.load(output / requests["terminal_file"], allow_pickle=False)
    c.save_json(job_dir / "reply.json", dict(boundaries=answers,
               model_metrics=c.model_metrics(terminal, models, spectrum=True)))


def smooth_reference(job):
    from scipy.ndimage import gaussian_filter
    request = c.read_npz(job / "request.npz")
    gradient, water = request["gradient"], int(request["water_rows"])
    results = {}
    for stage in c.STAGES:
        sigma = stage["sigma_zx"]
        # V4 截断半径使用 ceil(4*sigma)，边界是整样点反射。
        radius = tuple(int(np.ceil(4 * width)) for width in sigma)
        field = np.zeros_like(gradient)
        field[water:] = gaussian_filter(gradient[water:].astype(np.float64), sigma, radius=radius,
                                        mode="mirror").astype(gradient.dtype)
        results[stage["name"]] = field
    c.save_npz(job / "result.npz", **results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    bands = sub.add_parser("freeze-bands")
    bands.add_argument("work", type=c.checked_path)
    diags = sub.add_parser("diagnostics")
    diags.add_argument("job_dir", type=c.checked_path)
    diags.add_argument("output", type=c.checked_path)
    smooth = sub.add_parser("smooth-reference")
    smooth.add_argument("job", type=c.checked_path)
    args = parser.parse_args()
    if args.action == "freeze-bands":
        freeze_bands(args.work)
    elif args.action == "diagnostics":
        diagnostics(args.job_dir, args.output)
    else:
        smooth_reference(args.job)


if __name__ == "__main__":
    main()
