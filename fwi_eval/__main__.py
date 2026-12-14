"""通用 NumPy 归档命令行，不依赖项目目录或训练框架。"""

import argparse
import json
from pathlib import Path

import numpy as np

from .config import EvaluationConfig, PlotStyle
from .data import GradientSnapshot, HistoryPoint, InversionResult, ModelReference, WaveformData
from .report import FIGURES, check_output, evaluate, sha256


def add_output_arguments(parser):
    """为通用与项目入口共享图件选择和写入保护选项。"""
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figures", nargs="+", choices=sorted(FIGURES))
    parser.add_argument("--overwrite", action="store_true")


def read_config(path):
    """读取 JSON 中独立的评价、显示配置，返回原文档和两个配置对象。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw, EvaluationConfig(**raw["evaluation"]), PlotStyle(**raw["style"])


def _read(path):
    """只读无 pickle 的 NumPy 数组，标量转回 Python 值。"""
    with np.load(path, allow_pickle=False) as archive:
        fields = {k: archive[k] for k in archive.files}
    return {k: v.item() if v.ndim == 0 else v for k, v in fields.items()}


def main():
    """从公共参考及各方法 NPZ 生成同一评价报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--config", type=Path, required=True)
    add_output_arguments(parser)
    args = parser.parse_args()
    files = [args.config, args.reference, *args.results]
    check_output(args.output_dir, files, args.overwrite)
    raw, config, style = read_config(args.config)
    fields = _read(args.reference)
    regions = {k[7:]: fields.pop(k) for k in list(fields) if k.startswith("region_")}
    reference = ModelReference(**fields, regions=regions)
    results = []
    for path in args.results:
        fields = _read(path)
        method = fields.pop("method_id", path.stem)
        label = fields.pop("label", method)
        wave = {k[5:]: fields.pop(k) for k in list(fields) if k.startswith("wave_")}
        snap = {k[5:]: fields.pop(k) for k in list(fields) if k.startswith("snap_")}
        history = [HistoryPoint(**row) for row in json.loads(fields.pop("history_json", "[]"))]
        results.append(InversionResult(method, label, **fields, history=history,
                                       gradient_snapshot=GradientSnapshot(**snap) if snap else None,
                                       waveforms=WaveformData(**wave) if wave else None))
    report = evaluate(reference, results, config, style, args.output_dir,
                      experiment_id=raw.get("model_id", "fwi"), figures=args.figures,
                      protected=files, overwrite=args.overwrite,
                      sources={str(p.resolve()): sha256(p) for p in files})
    print(args.output_dir, "skipped", report["skipped"])


if __name__ == "__main__":
    main()
