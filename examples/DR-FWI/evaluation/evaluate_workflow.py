"""从统一引擎结果离线生成 fwi_eval 报告，不重新传播。"""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from workflow.config import load_config, resolve
from evaluation.workflow_adapter import load_workflow
from fwi_eval import evaluate
from fwi_eval.__main__ import add_output_arguments, read_config
from fwi_eval.report import check_output, sha256


def main():
    """读取多个结果目录和统一评价配置，输出带来源指纹的独立报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    add_output_arguments(parser)
    args = parser.parse_args()
    protected = [*args.input_dir, args.config]
    for folder in args.input_dir:
        protected.append(resolve(load_config(folder / "config.yaml", training=True)["observations"]))
    check_output(args.output_dir, protected, args.overwrite)
    settings, config, style = read_config(args.config)
    reference, results, sources = load_workflow(args.input_dir, settings, partial=args.partial)
    sources["files"][str(args.config.resolve())] = sha256(args.config)
    lines = dict(style.methods)
    for i, name in enumerate(sorted(r.method_id for r in results)):
        lines.setdefault(name, dict(color=f"C{i % 10}", linewidth=1.1, linestyle="-"))
    report = evaluate(reference, results, config, replace(style, methods=lines), args.output_dir,
                      figures=args.figures, experiment_id=settings.get("model_id", "workflow"),
                      protected=protected, overwrite=args.overwrite, sources=sources)
    print(args.output_dir, "skipped", report["skipped"])


if __name__ == "__main__":
    main()
