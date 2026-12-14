"""独立报告调度。仅读取调用方提供的已保存数据，在隔离目录内发布图表。"""

import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from . import figures as plots
from . import diagnostics as diag
from .data import validate_results, validate_waveforms
from .metrics import evaluate_models, waveform_metrics


FIGURES = {
    "velocity": ("velocity_comparison", plots.plot_velocity_comparison),
    "error": ("velocity_error", plots.plot_velocity_error),
    "profiles": ("velocity_profiles", plots.plot_velocity_profiles),
    "waveform": ("waveform_comparison", plots.plot_waveform_comparison),
    "convergence": ("convergence", plots.plot_convergence),
    "zoom": ("regional_zoom", plots.plot_regional_zoom),
    "depth_error": ("depth_error", diag.plot_depth_error),
    "wavenumber": ("wavenumber_error", diag.plot_wavenumber_error),
    "gradient": ("gradient_update", diag.plot_gradient_update),
}
DEFAULT = ("velocity", "error", "profiles", "waveform", "convergence")
COLUMNS = ("experiment_id", "method_id", "state", "domain", "region", "shot_set",
           "band_hz", "step", "metric", "value", "unit", "n_valid")


def sha256(path):
    """分块返回输入文件 SHA256，不解析数组。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(a):
    """返回 C 顺序数组的形状、类型和字节指纹。"""
    return dict(shape=list(a.shape), dtype=str(a.dtype),
                sha256=hashlib.sha256(np.ascontiguousarray(a)).hexdigest())


def _json_value(value):
    """将 NumPy 数值和路径转换为 JSON 基本类型。"""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)}")


def check_output(output_dir, protected, overwrite):
    """解析真实路径，拒绝输入目录及其子目录，拒绝覆盖未由本模块生成的文件。"""
    out = Path(output_dir).resolve()
    for source in protected:
        path = Path(source).resolve()
        if out == path or path in out.parents:
            raise ValueError(f"output inside protected input: {path}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        if not overwrite or not out.is_dir():
            raise FileExistsError(f"nonempty output: {out}")
        marker = out / "metrics.json"
        if marker.is_symlink() or not marker.is_file():
            raise FileExistsError("overwrite requires an existing fwi_eval report")
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("generator") != "fwi_eval":
            raise FileExistsError("not an fwi_eval report")
        for file in out.iterdir():
            if (file.is_symlink() or not file.is_file() or
                    (file != marker and previous["outputs"].get(file.name) != sha256(file))):
                raise FileExistsError(f"unmanaged or modified output: {file.name}")
    return out


def _rows(report):
    """按冻结长表列生成模型、波形及计算代价指标，空字段表示不适用。"""
    units = dict(rmse_m_s="m/s", bias_m_s="m/s", relative_l2_pct="%", relative_l2="ratio",
                 mean_cc="1", elapsed_s="s", completed_steps="updates", peak_allocated_bytes="bytes")
    for values in report["models"]:
        for key in ("rmse_m_s", "bias_m_s", "relative_l2_pct"):
            yield dict(method_id=values["method_id"], state=values["state"], domain="model",
                       region=values["region"], metric=key, value=values[key],
                       unit=units[key], n_valid=values["nodes"])
    for name, run in report["methods"].items():
        base = dict(method_id=name, state="final", step=run["metadata"].get("completed_steps"))
        if "waveform" in run:
            w = run["waveform"]
            for key in ("relative_l2", "mean_cc"):
                yield dict(base, domain="data", shot_set=w["shot_set"], metric=key,
                           band_hz=json.dumps(w["band_hz"]) if w["band_hz"] is not None else "",
                           value=w[key], unit=units[key],
                           n_valid=w["n_valid"] if key == "mean_cc" else w["n_samples"])
        for key in ("elapsed_s", "completed_steps", "peak_allocated_bytes"):
            if run["metadata"].get(key) is not None:
                yield dict(base, domain="cost", metric=key, value=run["metadata"][key], unit=units[key])


def evaluate(reference, results, config, style, output_dir, *, figures=None, experiment_id="fwi",
             protected=(), overwrite=False, sources=None):
    """评价共同网格实验，返回报告字典。protected 为禁止写入的源目录或文件列表。"""
    out = check_output(output_dir, protected, overwrite)
    results = validate_results(reference, results)
    selected = list(DEFAULT if figures is None else figures)
    if len(set(selected)) != len(selected) or not set(selected) <= FIGURES.keys():
        raise ValueError("invalid or repeated figures")
    masks = {"effective": reference.eval_mask, **reference.regions}
    report = dict(generator="fwi_eval", experiment_id=experiment_id, sources=sources or {},
                  config=asdict(config), style=asdict(style), figures={}, skipped={}, methods={},
                  code_sha256={p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                  versions=dict(python=platform.python_version(), numpy=np.__version__),
                  reference={k: _fingerprint(getattr(reference, k))
                             for k in ("x_m", "z_m", "vp_true", "vp_initial")},
                  masks={k: dict(_fingerprint(v), nodes=int(v.sum())) for k, v in masks.items()},
                  definitions=dict(error="estimate - true (m/s)", relative_l2_pct="100 * ||error|| / ||true||",
                                   relative_l2="||pred - obs|| / ||obs||, full record",
                                   mean_cc="mean of valid per-trace Pearson correlations"),
                  models=evaluate_models(reference, results))
    available = [r for r in results if r.waveforms is not None]
    if available:
        validate_waveforms(available)
    for r in results:
        entry = dict(label=r.label, metadata=dict(r.metadata), final=_fingerprint(r.vp_final),
                     start=None if r.vp_start is None else _fingerprint(r.vp_start),
                     start_differs_from_initial=None if r.vp_start is None else not np.array_equal(
                         r.vp_start, reference.vp_initial),
                     history=[asdict(p) for p in r.history])
        report["methods"][r.method_id] = entry
        w = r.waveforms
        if w is not None:
            if config.broadband_hz and not np.array_equal(config.broadband_hz, w.band_hz):
                raise ValueError("waveform band does not match evaluation band")
            entry["waveform"] = dict(waveform_metrics(w, relative_threshold=config.cc_relative_threshold),
                shot_set=w.shot_set, shot_ids=list(w.shot_ids), band_hz=w.band_hz,
                preprocessing_state=list(w.preprocessing_state), n_samples=w.observed.size)
            # 仅在适配器明确提供同口径终模基准时做数值回归。
            expected = r.metadata.get("expected_waveform_relative_l2")
            if expected is not None:
                np.testing.assert_allclose(entry["waveform"]["relative_l2"], expected, atol=1e-10, rtol=0)
    missing = {}
    if not len(config.profiles_x_m):
        missing["profiles"] = "no profile coordinates"
    if len(available) != len(results):
        missing["waveform"] = "missing paired waveforms: " + ", ".join(
            r.method_id for r in results if r.waveforms is None)
    if not all(r.history for r in results):
        missing["convergence"] = "incomplete history coverage"
    if config.roi_x_m is None:
        missing["zoom"] = "no ROI configured"
    if any(r.gradient_snapshot is None for r in results):
        missing["gradient"] = "missing physical dJ/dVp and paired before/after models: " + ", ".join(
            r.method_id for r in results if r.gradient_snapshot is None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".fwi_eval-") as tmp:
        work = Path(tmp)
        for name in selected:
            if name in missing:
                report["skipped"][name] = missing[name]
                continue
            filename, render = FIGURES[name]
            fig = render(reference, results, config, style)
            import matplotlib
            report["versions"]["matplotlib"] = matplotlib.__version__
            if name == "wavenumber":
                import scipy
                report["versions"]["scipy"] = scipy.__version__
            report["figures"][name] = fig.fwi_metadata
            for fmt in style.formats:
                fig.savefig(work / f"{filename}.{fmt}", dpi=style.dpi)
            fig.clear()
        with (work / "summary_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            for row in _rows(report):
                writer.writerow(dict(row, experiment_id=experiment_id))
        report["outputs"] = {p.name: sha256(p) for p in sorted(work.iterdir())}
        (work / "metrics.json").write_text(json.dumps(report, default=_json_value, indent=2,
            ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        # 先完整生成，再检查目标。只允许原文件集合原位更新，避免残留旧图。
        check_output(out, protected, overwrite)
        if out.exists() and any(out.iterdir()) and {p.name for p in out.iterdir()} != {
                p.name for p in work.iterdir()}:
            raise FileExistsError("different report file set; choose an empty directory")
        if not out.exists():
            work.rename(out)
        else:
            for name in [*report["outputs"], "metrics.json"]:
                (work / name).replace(out / name)
    return report
