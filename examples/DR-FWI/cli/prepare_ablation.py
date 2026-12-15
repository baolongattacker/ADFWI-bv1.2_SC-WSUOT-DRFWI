"""只生成独立消融配置和检查报告，不分配 GPU 或启动计算。"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workflow.experiment_checks import build_matrix


def main():
    """读取消融表，向新目录发布配置，可指定供以后派发的 GPU UUID。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-uuids", nargs="+")
    args = parser.parse_args()
    report = build_matrix(args.config, args.out, args.gpu_uuids)
    print(args.out / "controls.json", list(report["differences"]))


if __name__ == "__main__":
    main()
