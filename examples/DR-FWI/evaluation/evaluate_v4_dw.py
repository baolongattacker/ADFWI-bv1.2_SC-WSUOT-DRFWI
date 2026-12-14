"""只读 V4-DW 结果入口，可从任意工作目录运行。"""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parents[2]))
    from v4_dw_adapter import load_v4_dw
else:
    from .v4_dw_adapter import load_v4_dw

from fwi_eval import evaluate
from fwi_eval.__main__ import add_output_arguments, read_config
from fwi_eval.report import check_output, sha256


def main():
    """从冻结目录和结果目录生成统一报告，写入独立目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--frozen-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "marmousi_v4.json")
    add_output_arguments(parser)
    args = parser.parse_args()
    protected = [args.input_dir, args.frozen_dir, args.config]
    check_output(args.output_dir, protected, args.overwrite)
    settings, config, style = read_config(args.config)
    ref, runs, sources = load_v4_dw(args.input_dir, args.frozen_dir, settings)
    sources["files"][str(args.config.resolve())] = sha256(args.config)
    sources["adapter_sha256"] = {p.name: sha256(p) for p in sorted(HERE.glob("*.py"))}
    report = evaluate(ref, runs, config, style, args.output_dir, figures=args.figures,
                      experiment_id=settings["model_id"], protected=protected,
                      overwrite=args.overwrite, sources=sources)
    print(args.output_dir, "skipped", report["skipped"])


if __name__ == "__main__":
    main()
